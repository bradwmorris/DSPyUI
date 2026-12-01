import asyncio
from queue import Full
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from workbench import transport


@pytest.fixture
def private_jobs(monkeypatch):
    records = {}
    pending = []

    async def get(key):
        return records.get(key)

    async def put(key, value):
        records[key] = value

    async def pop(key, default):
        return records.pop(key, default)

    async def put_job(value, **options):
        pending.append((value, options))

    async def count_jobs():
        return len(pending)

    results = SimpleNamespace(
        get=SimpleNamespace(aio=get), put=SimpleNamespace(aio=put), pop=SimpleNamespace(aio=pop),
    )
    queue = SimpleNamespace(put=SimpleNamespace(aio=put_job), len=SimpleNamespace(aio=count_jobs))
    monkeypatch.setattr(transport, "queue", lambda: queue)
    monkeypatch.setattr(transport, "results", lambda: results)
    return transport.ModalJobs(), records, pending


def test_queue_checks_runner_health_and_scopes_reads_to_the_job_owner(private_jobs):
    jobs, records, pending = private_jobs
    async def check():
        assert not await jobs.online()
        with pytest.raises(HTTPException) as offline:
            await jobs.submit({"task": "fixture"}, "alice")
        assert offline.value.status_code == 503
        assert not records and not pending

        records[transport.HEARTBEAT_KEY] = transport.time.time()
        job_id = await jobs.submit({"task": "fixture"}, "alice")
        queued, options = pending[0]
        assert queued["kind"] == "compile"
        assert queued["payload"] == {"task": "fixture"}
        assert "credential" not in queued
        assert options["partition_ttl"] == transport.JOB_TTL
        assert await jobs.read(job_id, "bob") is None
        assert await jobs.read(job_id, "alice") == {"id": job_id, "status": "queued"}

        records[job_id].update(status="succeeded", result={"baseline_score": 0.4})
        assert await jobs.read(job_id, "alice") == {
            "id": job_id, "status": "succeeded", "result": {"baseline_score": 0.4},
        }
        records[job_id]["created"] -= transport.JOB_TTL + 1
        expired = await jobs.read(job_id, "alice")
        assert expired["status"] == "failed"
        assert "result" not in expired

    asyncio.run(check())


def test_failed_enqueue_rolls_back_the_queued_record(private_jobs):
    jobs, records, _ = private_jobs
    records[transport.HEARTBEAT_KEY] = transport.time.time()

    async def unavailable(*args, **options):
        raise Full

    jobs.queue.put.aio = unavailable
    async def check():
        with pytest.raises(HTTPException) as rejected:
            await jobs.submit({"task": "fixture"}, "alice")
        assert rejected.value.status_code == 503

    asyncio.run(check())
    assert list(records) == [transport.HEARTBEAT_KEY]
