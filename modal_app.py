"""Deploy the public walkthrough and protected web app to Modal."""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("dspy-workbench")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements-workbench.txt"))
    .add_local_dir(str(ROOT / "workbench"), remote_path="/root/workbench", copy=True)
    .add_local_dir(str(ROOT / "dspyui"), remote_path="/root/dspyui", copy=True)
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("dspy-workbench-config")],
    timeout=120,
    max_containers=2,
    scaledown_window=30,
)
@modal.asgi_app()
def web():
    from workbench.access import create_site
    from workbench.transport import ModalJobs

    return create_site(jobs=ModalJobs(), secure_cookies=True)
