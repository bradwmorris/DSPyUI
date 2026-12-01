"""Consume private Modal work with the Mac's signed-in Codex CLI."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from queue import Empty

from workbench.transport import HEARTBEAT_KEY, JOB_TTL, queue, results

DEFAULT_MODELS = "codex/gpt-6-luna,codex/gpt-6-sol"


def check_login() -> None:
    status = subprocess.run(
        [os.environ.get("DSPYUI_CODEX_EXE", "codex"), "--no-daemon", "login", "status"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if status.returncode or "logged in using chatgpt" not in (status.stdout + status.stderr).lower():
        raise SystemExit("Sign the Codex CLI in with ChatGPT before starting the workbench runner.")


async def heartbeat(store):
    next_cleanup = 0.0
    while True:
        now = time.time()
        await store.put.aio(HEARTBEAT_KEY, now)
        if now >= next_cleanup:
            async for key, record in store.items.aio():
                if isinstance(record, dict) and now - record["created"] >= JOB_TTL:
                    await store.pop.aio(key, None)
            next_cleanup = now + 60
        await asyncio.sleep(10)


async def run():
    from workbench.service import run_operation

    jobs = queue()
    store = results()
    heartbeat_task = asyncio.create_task(heartbeat(store))
    print("DSPy Workbench: connected to the private Modal queue.", flush=True)
    try:
        while True:
            if heartbeat_task.done():
                heartbeat_task.result()
            try:
                job = await jobs.get.aio(timeout=10)
            except Empty:
                continue
            if job is None or time.time() - job["created"] >= JOB_TTL:
                continue
            ident = {"owner": job["owner"], "created": job["created"]}
            await store.put.aio(job["id"], {**ident, "status": "running"})
            terminal = await asyncio.to_thread(run_operation, job["kind"], job["payload"])
            await store.put.aio(job["id"], {**ident, **terminal})
    finally:
        heartbeat_task.cancel()


def main():
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        os.environ.pop(name, None)
    os.environ.setdefault("DSPYUI_MODELS", DEFAULT_MODELS)
    os.environ.setdefault("DSPYUI_DEFAULT_MODEL", os.environ["DSPYUI_MODELS"].split(",")[0])
    check_login()
    asyncio.run(run())


if __name__ == "__main__":
    main()
