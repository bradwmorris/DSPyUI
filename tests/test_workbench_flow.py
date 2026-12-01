import os
import re
import socket
import threading
import time
from csv import DictWriter
from io import StringIO

import dspy
import pytest
import uvicorn
from dspy.clients.engines.dummy_engine import DummyEngine
from dspy.lm15 import Message, Response, TextPart, Usage
from dspy.utils import DummyLM
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from workbench import codex_model, engine
from workbench.access import create_site
from workbench.schema import CompileRequest, default_model, model_choices


REVISED = "QA revised instructions: read the type of support request and return its category."
ACCESS_CODE = "only-for-local-flow-tests"
SIGNING_KEY = "only-for-local-flow-test-signing-key"


def text_parts(parts):
    if isinstance(parts, str):
        return parts
    return "".join(part.text for part in parts or [] if isinstance(part, TextPart))


class FixtureEngine:
    """A deterministic model used at the LM boundary by the real DSPy stack."""

    def __init__(self):
        self.reflections = 0

    def complete(self, request):
        system = text_parts(request.system)
        prompt = text_parts(request.messages[-1].parts)
        if not system and prompt.startswith("I provided an assistant with the following instructions"):
            self.reflections += 1
            return Response(
                id=None,
                model="qa-fixture",
                message=Message.assistant([TextPart(f"```\n{REVISED}\n```")]),
                finish_reason="stop",
                usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0),
            )
        if "new_instruction" in system:
            self.reflections += 1
            answer = {"new_instruction": REVISED}
        elif "QA second chain step" in system:
            assert "billing" in prompt
            answer = {"queue": "accounts-receivable"}
        else:
            request_kind = re.search(r"fixture (account|billing) request", prompt)
            assert request_kind, prompt
            label = request_kind.group(1) if REVISED in system else "technical"
            answer = {"category": label}
        return DummyEngine(DummyLM([answer])).complete(request)


@pytest.fixture
def offline_model(monkeypatch):
    scripted = FixtureEngine()

    def make_model(model):
        return dspy.LM(model, cache=False, engine=scripted)

    monkeypatch.setattr(engine, "make_model", make_model)
    return scripted


@pytest.fixture
def payload():
    return {
        "task": {
            "instructions": "Classify each support request.",
            "input_fields": ["request"],
            "output_fields": ["category"],
            "module": "Predict",
            "model": default_model(),
            "metric": "Exact Match",
            "optimizer": "GEPA",
        },
        "budget": "quick",
        "rows": [
            {"request": f"fixture {kind} request {i}", "category": kind}
            for i in range(8)
            for kind in ("account", "billing")
        ],
    }


@pytest.fixture
def clients():
    app = create_site(access_code=ACCESS_CODE, signing_key=SIGNING_KEY, secure_cookies=False)
    with TestClient(app) as first, TestClient(app) as second:
        for client in (first, second):
            assert client.post("/api/session", json={"code": ACCESS_CODE}).status_code == 200
        yield first, second


def wait_for_job(client, job_id):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()
        if job["status"] in {"succeeded", "failed"}:
            return job
        time.sleep(0.025)
    pytest.fail("Compilation did not reach a terminal status")


def test_real_gepa_compares_held_out_rows_and_reuses_export(clients, payload, offline_model):
    owner, other = clients
    started = owner.post("/api/compile", json=payload)
    assert started.status_code in {200, 202}, started.text
    job_id = started.json()["id"]
    assert other.get(f"/api/jobs/{job_id}").status_code == 404

    job = wait_for_job(owner, job_id)
    assert job["status"] == "succeeded", job
    result = job["result"]
    assert offline_model.reflections > 0
    assert result["program_changed"] is True
    assert result["baseline_score"] == 0
    assert result["optimized_score"] > result["baseline_score"]
    assert result["baseline_instructions"] == payload["task"]["instructions"]
    assert result["optimized_instructions"] == REVISED
    assert len(result["examples"]) == result["split"]["test"]
    assert sum(result["split"].values()) == len(payload["rows"])
    references = {row["request"]: row["category"] for row in payload["rows"]}
    for row in result["examples"]:
        expected = references[row["inputs"]["request"]]
        assert row["expected"]["category"] == expected
        assert row["baseline"]["category"] == "technical"
        assert row["optimized"]["category"] == expected

    imported = owner.post("/api/programs/import", json={"program": result["program"]})
    assert imported.status_code == 200, imported.text
    program = imported.json()["program"]
    assert program == result["program"]
    prediction = owner.post(
        "/api/predict", json={"program": program, "inputs": {"request": "fixture billing request fresh"}}
    )
    assert prediction.status_code == 200, prediction.text
    assert prediction.json() == {"outputs": {"category": "billing"}}

    second_program = {
        "format": program["format"],
        "task": {
            **payload["task"],
            "instructions": "QA second chain step. Pick a queue for the classified request.",
            "input_fields": ["previous_category"],
            "output_fields": ["queue"],
        },
    }
    chain = owner.post("/api/chains/predict", json={
        "steps": [{"program": program}, {
            "program": second_program, "bindings": {"previous_category": "category"},
        }],
        "inputs": {"request": "fixture billing request fresh"},
    })
    assert chain.status_code == 200, chain.text
    assert chain.json() == {
        "outputs": {"queue": "accounts-receivable"},
        "steps": [{"outputs": {"category": "billing"}}, {"outputs": {"queue": "accounts-receivable"}}],
    }


def test_unchanged_program_is_evaluated_once(payload, offline_model, monkeypatch):
    evaluations = []
    evaluate = engine._evaluate

    def count_evaluations(*args):
        evaluations.append(None)
        return evaluate(*args)

    monkeypatch.setattr(engine, "_evaluate", count_evaluations)
    monkeypatch.setattr(engine, "_optimize", lambda task, student, *args: student)

    result = engine.compile_run(payload)

    assert result["program_changed"] is False
    assert result["program"] == result["baseline_program"]
    assert result["optimized_score"] == result["baseline_score"]
    assert all(row["baseline"] == row["optimized"] for row in result["examples"])
    assert len(evaluations) == 1


def test_bad_column_and_unknown_model_are_rejected_before_compiling(clients, payload):
    owner, _ = clients
    payload["rows"][0]["unexpected"] = "value"
    assert owner.post("/api/compile", json=payload).status_code == 422

    del payload["rows"][0]["unexpected"]
    payload["task"]["model"] = "openai/unsupported-workbench-test-model"
    assert owner.post("/api/compile", json=payload).status_code == 422


def test_model_catalog_does_not_enable_provider_api_even_when_configured(clients, monkeypatch):
    monkeypatch.setenv("DSPYUI_MODELS", "openai/gpt-4o-mini,codex/gpt-6-luna,openrouter/openai/gpt-4o-mini")
    monkeypatch.setenv("DSPYUI_DEFAULT_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    assert model_choices() == ("codex/gpt-6-luna",)
    assert default_model() == "codex/gpt-6-luna"

    client, _ = clients
    catalog = client.get("/api/catalog").json()
    assert [model["id"] for model in catalog["models"]] == ["codex/gpt-6-luna"]
    assert catalog["default_model"] == "codex/gpt-6-luna"


def test_duplicate_input_stays_in_one_partition_when_rows_are_reordered(payload):
    payload["rows"].append({"request": " FIXTURE ACCOUNT REQUEST 0 ", "category": "account"})

    def split():
        return engine._split_rows(CompileRequest.model_validate(payload), engine.BUDGETS["quick"])

    partitions = split()
    train, validation, held_out = [
        {row["request"].strip().casefold() for row in rows}
        for rows in partitions
    ]
    assert train and validation and held_out
    assert not train & validation
    assert not train & held_out
    assert not validation & held_out

    payload["rows"].reverse()
    assert split() == partitions


def test_model_timeout_has_safe_error_and_can_be_retried(clients, payload, offline_model, monkeypatch):
    owner, _ = clients
    successful_model = engine.make_model

    def timed_out(*args, **kwargs):
        raise TimeoutError("private upstream exception context")

    monkeypatch.setattr(codex_model, "run_text", timed_out)
    monkeypatch.setattr(engine, "make_model", codex_model.CodexLM)
    first = owner.post("/api/compile", json=payload)
    assert first.status_code in {200, 202}, first.text
    failed = wait_for_job(owner, first.json()["id"])
    assert failed["status"] == "failed", failed
    assert "timed out" in failed["error"]
    assert "private upstream" not in str(failed)

    monkeypatch.setattr(engine, "make_model", successful_model)
    retry = owner.post("/api/compile", json=payload)
    assert retry.status_code in {200, 202}, retry.text
    assert retry.json()["id"] != first.json()["id"]
    assert wait_for_job(owner, retry.json()["id"])["status"] == "succeeded"


@pytest.fixture(scope="module")
def local_url():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    host, port = sock.getsockname()
    app = create_site(access_code=ACCESS_CODE, signing_key=SIGNING_KEY, secure_cookies=False)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    try:
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started, "Local workbench server did not start"
        yield f"http://{host}:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()


@pytest.fixture(scope="module")
def browser():
    options = {"headless": True}
    if channel := os.environ.get("DSPYUI_TEST_BROWSER_CHANNEL"):
        options["channel"] = channel
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**options)
        try:
            yield browser
        finally:
            browser.close()


@pytest.mark.ui
@pytest.mark.parametrize("width,height", [(1280, 900), (375, 812)])
def test_public_walkthrough_changes_examples_without_sign_in(browser, local_url, width, height):
    url = os.environ.get("DSPYUI_PUBLIC_SMOKE_URL", local_url)
    with browser.new_context(viewport={"width": width, "height": height}) as context:
        tab = context.new_page()
        errors = []
        tab.on("pageerror", lambda error: errors.append(str(error)))
        response = tab.goto(url)
        assert response.ok
        expect(tab.get_by_role("heading", level=1)).to_contain_text("Make the instructions better")
        tab.get_by_role("button", name="Show the revision").click()
        expect(tab.get_by_text("Revised instructions", exact=True)).to_be_visible()
        assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert tab.request.get(f"{url}/api/catalog").status == 401
        assert not errors, errors


@pytest.mark.ui
def test_protected_workbench_rejects_the_wrong_code_and_accepts_the_right_one(browser, local_url):
    with browser.new_context(viewport={"width": 375, "height": 812}) as context:
        tab = context.new_page()
        tab.goto(local_url)
        tab.get_by_role("link", name="Live workbench", exact=True).click()
        access_code = tab.get_by_label("Access code")
        access_code.fill("wrong-test-code")
        tab.get_by_role("button", name="Sign in").click()
        expect(tab.get_by_role("alert")).to_contain_text("Incorrect access code")
        assert tab.request.get(f"{local_url}/api/session").json() == {"authenticated": False}
        expect(access_code).to_be_visible()

        access_code.fill(ACCESS_CODE)
        tab.get_by_role("button", name="Sign in").click()
        expect(tab.get_by_role("button", name="Run comparison")).to_be_visible()
        assert tab.request.get(f"{local_url}/api/catalog").status == 200
        assert tab.get_by_label(re.compile("provider key|API key", re.IGNORECASE)).count() == 0
        assert tab.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.ui
def test_comparison_can_retry_and_round_trip_a_program(browser, local_url, offline_model, payload):
    with browser.new_context(accept_downloads=True) as context:
        tab = context.new_page()
        tab.goto(f"{local_url}/#live")
        tab.get_by_label("Access code").fill(ACCESS_CODE)
        tab.get_by_role("button", name="Sign in").click()
        tab.get_by_label("Instructions", exact=True).fill(payload["task"]["instructions"])
        csv = StringIO()
        writer = DictWriter(csv, fieldnames=["request", "category"])
        writer.writeheader()
        writer.writerows(payload["rows"])
        tab.locator("#dataset-file").set_input_files({
            "name": "examples.csv",
            "mimeType": "text/csv",
            "buffer": csv.getvalue().encode(),
        })
        expect(tab.get_by_label("Input fields")).to_have_value("request")
        expect(tab.get_by_label("Output fields")).to_have_value("category")
        expect(tab.locator("#dataset-summary")).to_contain_text("examples.csv")

        # Simulate a temporary rejection before the job is accepted. Retrying
        # still runs the real local job and optimizer with the test model.
        tab.route("**/api/compile", lambda route: route.fulfill(
            status=503, json={"detail": "Temporary test failure."}
        ), times=1)
        run = tab.get_by_role("button", name="Run comparison")
        run.click()
        expect(tab.get_by_role("alert")).to_contain_text("Temporary test failure.")

        run.click()
        expect(tab.locator("#results")).to_be_visible(timeout=25_000)
        expect(tab.locator("#results")).to_contain_text("QA revised instructions")
        assert offline_model.reflections
        with tab.expect_download() as download_info:
            tab.get_by_role("button", name="Download program").click()
        program_file = download_info.value.path()

        program_input = tab.locator("#program-file")
        program_input.set_input_files({
            "name": "invalid.json",
            "mimeType": "application/json",
            "buffer": b'{"format":"unknown"}',
        })
        expect(tab.locator("#program-error")).to_be_visible()
        program_input.set_input_files(program_file)
        predict = tab.get_by_role("button", name="Make a prediction")
        expect(predict).to_be_visible()
        tab.get_by_label("request", exact=True).fill("fixture billing request new")
        predict.click()
        expect(tab.locator("#prediction-result")).to_contain_text("billing")
