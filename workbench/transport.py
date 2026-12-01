"""Private Modal transport shared by the web app and the Mac runner."""

from __future__ import annotations

import asyncio
import secrets
import time
from queue import Full

import modal
from fastapi import HTTPException

QUEUE_NAME = "dspy-workbench-jobs"
RESULTS_NAME = "dspy-workbench-results"
HEARTBEAT_KEY = "runner:heartbeat"
HEARTBEAT_TTL = 45
JOB_TTL = 1800
POLL_SECONDS = 1.5
QUEUE_LIMIT = 6
OFFLINE = "The Codex runner is offline. Start the connected Mac runner and try again."


def queue():
    return modal.Queue.from_name(QUEUE_NAME, create_if_missing=True)


def results():
    return modal.Dict.from_name(RESULTS_NAME, create_if_missing=True)


class ModalJobs:
    """Submit browser requests to a private queue and scope results to a session."""

    def __init__(self):
        self.queue = queue()
        self.results = results()

    async def online(self) -> bool:
        heartbeat = await self.results.get.aio(HEARTBEAT_KEY)
        return isinstance(heartbeat, (int, float)) and 0 <= time.time() - heartbeat < HEARTBEAT_TTL

    async def _submit(self, kind: str, payload: dict, owner: str) -> str:
        if not await self.online():
            raise HTTPException(503, OFFLINE)
        if await self.queue.len.aio() >= QUEUE_LIMIT:
            raise HTTPException(429, "The Codex runner is busy. Try again after a run finishes.")

        job_id = secrets.token_urlsafe(24)
        now = time.time()
        job = {"id": job_id, "owner": owner, "created": now, "kind": kind, "payload": payload}
        await self.results.put.aio(job_id, {"owner": owner, "created": now, "status": "queued"})
        try:
            await self.queue.put.aio(job, block=False, partition_ttl=JOB_TTL)
        except (Full, modal.exception.Error):
            await self.results.pop.aio(job_id, None)
            raise HTTPException(503, "Could not reach the Codex queue. Try again.") from None
        return job_id

    async def submit(self, request: dict, owner: str) -> str:
        return await self._submit("compile", request, owner)

    async def read(self, id: str, owner: str) -> dict | None:
        record = await self.results.get.aio(id)
        if record is None or record["owner"] != owner:
            return None
        if time.time() - record["created"] >= JOB_TTL:
            return {"id": id, "status": "failed", "error": "The run expired. Try again."}
        if record["status"] in {"queued", "running"} and not await self.online():
            return {"id": id, "status": "failed", "error": OFFLINE}
        return {"id": id, **{key: value for key, value in record.items() if key not in {"owner", "created"}}}

    async def invoke(self, kind: str, request: dict, owner: str) -> dict:
        id = await self._submit(kind, request, owner)
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            record = await self.read(id, owner)
            if record and record["status"] == "succeeded":
                return record["result"]
            if record and record["status"] == "failed":
                raise HTTPException(502, record["error"])
            await asyncio.sleep(POLL_SECONDS)
        raise HTTPException(504, "The prediction took too long. Retry once the runner is free.")
