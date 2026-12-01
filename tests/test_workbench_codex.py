import json
import subprocess
from pathlib import Path

import dspy
import pytest

from workbench import codex_model
from workbench.engine import compile_run
from workbench.schema import default_model


TEXT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}
COMPLETED = {"type": "turn.completed", "usage": {"input_tokens": 2, "output_tokens": 1}}


def test_codex_subprocess_environment_excludes_provider_and_workspace_credentials(monkeypatch):
    excluded = (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "CODEX_THREAD_ID",
        "DSPYUI_ACCESS_CODE",
        "DSPYUI_SIGNING_KEY",
    )
    for name in excluded:
        monkeypatch.setenv(name, "credential-fixture")

    env = codex_model._clean_env()
    assert not set(excluded) & env.keys()
    assert env["PATH"]


def fake_cli(events, reply, **kwargs):
    def run(command, **options):
        output = Path(command[command.index("--output-last-message") + 1])
        output.write_text(json.dumps(reply), encoding="utf-8")
        return subprocess.CompletedProcess(
            command,
            kwargs.get("returncode", 0),
            "\n".join(map(json.dumps, events)),
            kwargs.get("stderr", ""),
        )

    return run


def test_codex_response_uses_isolated_cli_and_sends_user_text_as_data(monkeypatch):
    task_text = "Read the example text literally."
    payload = json.dumps({"messages": [{"role": "user", "content": task_text}]})
    complete = fake_cli([COMPLETED], {"text": "fixture reply"})

    def run(command, **options):
        assert command[1:3] == ["--no-daemon", "exec"]
        assert {"--ignore-user-config", "--ignore-rules", "--ephemeral", "--strict-config"} <= set(command)
        assert command[command.index("--model") + 1] == "gpt-6-luna"
        assert command[-1] == "-"
        assert task_text not in "\n".join(command)
        assert task_text in options["input"]
        assert Path(options["cwd"]) != Path.cwd()
        assert options["timeout"] > 0
        assert "OPENAI_API_KEY" not in options["env"]
        settings = {command[i + 1] for i, value in enumerate(command[:-1]) if value in {"-c", "--config"}}
        assert any(value.startswith("forced_login_method=") and "chatgpt" in value for value in settings)
        assert "features.shell_tool=false" in settings
        assert "features.unified_exec=false" in settings
        assert 'permissions.dspy-text.filesystem={":minimal"="read"}' in settings
        assert "permissions.dspy-text.network={enabled=false}" in settings
        assert "mcp_servers={}" in settings
        return complete(command, **options)

    monkeypatch.setenv("OPENAI_API_KEY", "credential-fixture")
    monkeypatch.setattr(codex_model.subprocess, "run", run)
    assert json.loads(codex_model.run_text(payload, TEXT_SCHEMA, "gpt-6-luna")) == {"text": "fixture reply"}


@pytest.mark.parametrize(
    ("events", "reply", "options", "message"),
    [
        (
            [{"type": "item.completed", "item": {"type": "command_execution"}}, COMPLETED],
            {"text": "fixture reply"}, {}, "unexpected tool event",
        ),
        ([COMPLETED], {"unexpected": "fixture reply"}, {}, "expected response fields"),
        ([], {"text": "fixture reply"}, {"returncode": 1, "stderr": "private-cli-context"}, "request failed"),
    ],
)
def test_codex_cli_failure_is_closed_and_hides_internal_output(monkeypatch, events, reply, options, message):
    monkeypatch.setattr(codex_model.subprocess, "run", fake_cli(events, reply, **options))
    with pytest.raises(codex_model.CodexIsolationError, match=message) as error:
        codex_model.run_text("{}", TEXT_SCHEMA, "gpt-6-luna")
    assert "private-cli-context" not in str(error.value)


def test_dspy_adapter_passes_typed_fields_to_the_cli(monkeypatch):
    text = "Please correct the invoice for April."

    def run_text(payload, schema, model):
        request = json.loads(payload)
        assert request["messages"][0]["role"] == "system"
        assert json.loads(request["messages"][-1]["content"]) == {"request": text}
        assert schema["properties"]["category"]["type"] == "string"
        assert schema["required"] == ["category"]
        assert schema["additionalProperties"] is False
        assert model == "gpt-6-luna"
        return json.dumps({"category": "billing"})

    monkeypatch.setattr(codex_model, "run_text", run_text)
    model = codex_model.CodexLM("codex/gpt-6-luna")
    with dspy.context(lm=model, adapter=codex_model.CodexJSONAdapter()):
        result = dspy.Predict("request -> category")(request=text)
    assert result.category == "billing"


def test_gepa_uses_text_for_reflection_and_typed_json_for_predictions(monkeypatch):
    improved = "Return billing for invoices and account for sign-ins."
    reflection_calls = 0

    def run_text(payload, schema, model):
        nonlocal reflection_calls
        messages = json.loads(payload)["messages"]
        if schema == TEXT_SCHEMA:
            assert "feedback" in messages[-1]["content"]
            reflection_calls += 1
            return json.dumps({"text": f"```\n{improved}\n```"})
        assert list(schema["properties"]) == ["category"]
        instruction = json.loads(messages[0]["content"])["instructions"]
        request = json.loads(messages[-1]["content"])["request"]
        category = request.split()[0] if instruction == improved else "technical"
        return json.dumps({"category": category})

    monkeypatch.setattr(codex_model, "run_text", run_text)
    comparison = compile_run({
        "task": {
            "instructions": "Classify these tickets.",
            "input_fields": ["request"],
            "output_fields": ["category"],
            "model": default_model(),
            "optimizer": "GEPA",
        },
        "rows": [
            {"request": f"{category} ticket {index}", "category": category}
            for index in range(6)
            for category in ("billing", "account")
        ],
    })
    assert reflection_calls
    assert comparison["model_calls"] > reflection_calls
    assert comparison["baseline_score"] == 0
    assert comparison["optimized_score"] == 1
    assert comparison["optimized_instructions"] == improved
