# DSPy Workbench

DSPy Workbench is a browser interface for turning a written task into a DSPy program, comparing it with an optimized version, and trying the result on new inputs. Start with the public walkthrough to see the steps on a worked example. The walkthrough uses prepared results and does not call a model.

## Run a live comparison

1. Open the live workbench and sign in with the access code from your workspace owner.
2. Start with a built-in example, or describe your task in your own words. Name the inputs you will provide and the outputs you want to see. Keep each field name short and distinct.
3. Load examples that use those field names. Each row contains the input and the answer you expect. With a CSV, use the field names as column headers. With JSON, use an array of objects with the same field names as keys. Use fictional examples or data approved for processing through the workbench’s connected Codex session.
4. Choose the model, how to score its answers, and which optimizer to run. Start with exact match for a task that has a small set of fixed labels. GEPA uses feedback from the scoring function to try revised instructions.
5. Run the comparison. The original and optimized programs answer the same held-out examples. Review the score and individual predictions together. A difference on a small set can depend on a single example. If the optimizer ties or performs worse, read the rows and decide which version to use.
6. Try the optimized program on a fresh input. Export the program if you want to reuse it in the workbench or share it with another authorized user.

## How to read the comparison

The training and validation examples inform optimization. The held-out examples score the original and optimized programs after optimization. Keep related examples together when collecting data, and collect fresh examples before using a comparison to make a consequential change. A program can still make mistakes on inputs that look different from its examples.

If the optimizer keeps the original program, both columns show the same held-out evaluation. A second call to the unchanged program could answer differently through ordinary model variation.

- **Exact match** compares predicted text with the expected text. Use it when the answer should be one of a fixed set.
- **Token F1** measures word overlap. Use it when partial overlap matters and check the rows to see what it missed.
- **Cosine similarity** compares word counts. Inspect the individual rows to see what a high score can hide, such as a changed number or negation.
- **Model judge** asks a model to compare the prediction with the expected answer. Review a few judgments yourself before relying on the score.

## Reuse a program

The workbench export contains the task, settings, and any demonstrations the optimizer kept. Share the file only with people who should see those examples. Import it from **Reuse a program**, then try new inputs. The workbench uses its own versioned JSON format. To bring work from an older DSPyUI export, copy the task instructions and field names and reload the original examples.

For a chain, add programs in the order they should run. Connect a later program’s inputs to the appropriate outputs from an earlier step, then supply the initial inputs and inspect the output of each step.

## Features from DSPyUI

| Workflow | Workbench support |
| --- | --- |
| Task design | Instructions, input and output fields, field descriptions, and optional hints |
| Examples | Built-in support routing and three upstream joke datasets, CSV and JSON upload, and editable JSON rows |
| Modules and models | Predict, Chain of Thought, and Chain of Thought with Hint. Choose from the models enabled by the host. |
| Optimizers | GEPA, Bootstrap Few Shot, Bootstrap Random Search, MIPROv2, COPRO, and Labeled Few Shot |
| Review | Paired scores and predictions, original and optimized instructions, kept examples, and model-call counts |
| Inference | Try a single input, download or import a versioned JSON program, and run chains of two to four programs |

Authorized live runs use the workspace’s signed-in Codex subscription. Modal serves the app and queues the work. The connected Mac runs the task through Codex locally, so its Codex credentials stay on that Mac. Runs need the runner to be online. The workbench displays model-call counts and limits alongside comparisons.

For Program of Thought code execution, local model providers, legacy program archives, and estimated dollar costs, use the upstream app.

## Run the local checks

Install `requirements-workbench.txt`, `modal==1.7.0`, `pytest`, `pytest-timeout`, `httpx`, and `playwright` into the same Python environment. Use `python -m playwright install chromium` for a managed browser or run with `DSPYUI_TEST_BROWSER_CHANNEL=chrome` if Chrome is installed. From the repository root, run `python -m pytest tests/test_workbench*.py`. These checks use a test model with the real DSPy optimizer and a simulated CLI subprocess. Set `DSPYUI_PUBLIC_SMOKE_URL` to check the first-visit walkthrough on a deployed site as well.

## Source

This workbench builds on Mike Taylor’s MIT-licensed DSPyUI and the browser workflow explained in Chapter 10 of *Context Engineering with DSPy*. [Upstream repository](https://github.com/hammer-mt/DSPyUI) · [Chapter 10](https://learning.oreilly.com/library/view/context-engineering-with/0642572261603/ch10.html)

## Host on Modal

Install the [Modal CLI](https://modal.com/docs/guide/getting-started) and authenticate in the workspace where you want to serve the app. Create a Modal secret named `dspy-workbench-config` with these values:

| Setting | Purpose |
| --- | --- |
| `DSPYUI_ACCESS_CODE` | A high-entropy shared access code for the live workbench. Share it privately with authorized users. |
| `DSPYUI_SIGNING_KEY` | A separate high-entropy server key for signed sessions. |
| `DSPYUI_MODELS` | Comma-separated allowlist of enabled Codex model IDs, such as `codex/gpt-6-luna`. Use the same allowlist on the runner. |
| `DSPYUI_DEFAULT_MODEL` | Initial model selection, which must appear in the allowlist. |

```sh
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy modal_app.py
```

Open the HTTPS URL printed by Modal. The walkthrough is public. A live run requires the access code and the connected Codex runner. The Modal deployment accepts jobs in the background and uses an eight-hour browser session.

On the Mac that will run live jobs, install the workbench Python dependencies and `modal==1.7.0`. Confirm that `modal profile current` shows the deployment workspace. Run `codex login status` and confirm that it reports a ChatGPT login. Start the runner from the repository root with the same model settings as Modal.

```sh
DSPYUI_MODELS=codex/gpt-6-luna DSPYUI_DEFAULT_MODEL=codex/gpt-6-luna python -m workbench.runner
```

The runner connects to the `dspy-workbench-jobs` queue and the `dspy-workbench-results` dictionary in that workspace. Keep the runner online while people use the live workbench. Example data travels through Modal to the runner and is sent to OpenAI for inference through Codex. Results are available to the submitting session for 30 minutes. Download a program to keep it. The runner periodically deletes expired results from the private dictionary while it is online.
