"""FastAPI routes for the DSPy workbench."""

from __future__ import annotations

import logging
import secrets
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import engine
from .datasets import DATASETS, dataset_list, load_dataset, parse_csv
from .schema import (
    MAX_CELL_CHARS,
    MAX_CSV_CHARS,
    MAX_FIELDS,
    MAX_ROWS,
    METRICS,
    MODULES,
    OPTIMIZERS,
    ChainRequest,
    CompileRequest,
    CsvRequest,
    PredictRequest,
    ProgramRequest,
    default_model,
    model_choices,
)

logger = logging.getLogger(__name__)
DEFAULT_ERROR = "The run could not complete. Check the model and example settings, then try again."


class JobBackend(Protocol):
    async def submit(self, request: dict, owner: str) -> str: ...

    async def read(self, id: str, owner: str) -> dict | None: ...


def run_operation(kind: str, payload: dict) -> dict:
    """Return a terminal result for a signed-in Codex runner operation."""
    try:
        if kind == "compile":
            result = engine.compile_run(payload)
        elif kind == "predict":
            result = engine.predict_run(PredictRequest.model_validate(payload))
        elif kind == "chain":
            result = engine.chain_run(ChainRequest.model_validate(payload))
        else:
            raise engine.RunError("This runner operation is unavailable.")
        return {"status": "succeeded", "result": result}
    except engine.RunError as exc:
        return {"status": "failed", "error": str(exc)}
    except Exception as exc:
        logger.warning("Codex runner operation failed (%s)", type(exc).__name__)
        return {"status": "failed", "error": DEFAULT_ERROR}


def run_job(payload: dict) -> dict:
    return run_operation("compile", payload)


class LocalJobs:
    """In-process queue for local development and tests."""

    def __init__(self):
        self._lock = Lock()
        self._jobs: dict[str, tuple[str, dict]] = {}
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dspyui-job")

    async def submit(self, request: dict, owner: str) -> str:
        job_id = secrets.token_urlsafe(18)
        with self._lock:
            active = sum(status["status"] in {"running", "queued"} for _, status in self._jobs.values())
            if active >= 8:
                raise HTTPException(429, "The local queue is full. Try again after a run finishes.")
            if len(self._jobs) >= 128:
                terminal_id = next(
                    key for key, (_, status) in self._jobs.items()
                    if status["status"] in {"succeeded", "failed"}
                )
                del self._jobs[terminal_id]
            self._jobs[job_id] = (owner, {"id": job_id, "status": "queued"})
        self._pool.submit(self._run, job_id, owner, request)
        return job_id

    def _run(self, job_id: str, owner: str, request: dict) -> None:
        with self._lock:
            self._jobs[job_id] = (owner, {"id": job_id, "status": "running"})
        terminal = run_job(request)
        with self._lock:
            self._jobs[job_id] = (owner, {"id": job_id, **terminal})

    async def read(self, id: str, owner: str) -> dict | None:
        with self._lock:
            record = self._jobs.get(id)
            if record is None or record[0] != owner:
                return None
            return record[1]


def create_app(jobs: JobBackend | None = None) -> FastAPI:
    job_backend = LocalJobs() if jobs is None else jobs
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Pydantic includes raw input values in its default error response. Keep provider
        # inputs out of errors and return the path/message needed to correct the form.
        detail = [{"loc": error["loc"], "msg": error["msg"]} for error in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/healthz")
    def health():
        return {"ok": True}

    @app.get("/api/catalog")
    async def catalog():
        online = getattr(job_backend, "online", None)
        return {
            "models": [{"id": model, "label": model} for model in model_choices()],
            "default_model": default_model(),
            "modules": MODULES,
            "metrics": METRICS,
            "optimizers": OPTIMIZERS,
            "datasets": dataset_list(),
            "chains": True,
            "runner_online": await online() if online is not None else True,
            "limits": {"rows": MAX_ROWS, "fields": MAX_FIELDS, "cell_chars": MAX_CELL_CHARS, "csv_chars": MAX_CSV_CHARS},
        }

    @app.post("/api/datasets/parse")
    def parse(request: CsvRequest):
        try:
            return parse_csv(request.csv)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/datasets/{dataset_id}")
    def dataset(dataset_id: str):
        if dataset_id not in DATASETS:
            raise HTTPException(404, "Dataset not found.")
        return load_dataset(dataset_id)

    @app.post("/api/compile", status_code=202)
    async def compile_job(request_body: CompileRequest, request: Request):
        owner = getattr(request.state, "owner", "local")
        job_id = await job_backend.submit(request_body.model_dump(mode="json"), owner)
        return {"id": job_id, "status": "queued"}

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, request: Request):
        owner = getattr(request.state, "owner", "local")
        record = await job_backend.read(job_id, owner)
        if record is None:
            raise HTTPException(404, "Run not found.")
        return {"id": job_id, **record}

    async def invoke(kind, request_body, request):
        owner = getattr(request.state, "owner", "local")
        payload = request_body.model_dump(mode="json")
        remote = getattr(job_backend, "invoke", None)
        if remote is not None:
            return await remote(kind, payload, owner)
        terminal = await run_in_threadpool(run_operation, kind, payload)
        if terminal["status"] != "succeeded":
            raise HTTPException(502, terminal["error"])
        return terminal["result"]

    @app.post("/api/predict")
    async def predict(request_body: PredictRequest, request: Request):
        return await invoke("predict", request_body, request)

    @app.post("/api/chains/predict")
    async def chain(request_body: ChainRequest, request: Request):
        return await invoke("chain", request_body, request)

    @app.post("/api/programs/import")
    def import_program(request: ProgramRequest):
        return {"program": request.program.model_dump(mode="json")}

    return app
