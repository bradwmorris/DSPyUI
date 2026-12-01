const $ = (id) => document.getElementById(id);
const state = {
  authenticated: false,
  catalog: null,
  loadingCatalog: null,
  datasetRequest: 0,
  activeJob: null,
  poll: 0,
  program: null,
  baseline: null,
  chain: [],
};

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function show(id, visible) {
  $(id).hidden = !visible;
}

function problem(id, message = "") {
  $(id).textContent = message;
  show(id, !!message);
}

function print(object) {
  return JSON.stringify(object, null, 2);
}

function detailMessage(detail) {
  if (!Array.isArray(detail)) return typeof detail === "string" ? detail : "";
  return detail.map(({ loc, msg }) => {
    const field = loc?.filter((item) => item !== "body").join(" › ");
    return field ? field + ": " + msg : msg;
  }).join("\n");
}

const runnerUnavailable = "The Mac runner is unavailable. Start the Codex runner on the connected Mac, then try again.";

function reportRunnerUnavailable(message) {
  const mentionsRunner = /(?:codex|mac) runner|subscription runner/i.test(message);
  const isUnavailable = /offline|unavailable|not connected|not online|not responding|no heartbeat/i.test(message);
  if (!mentionsRunner || !isUnavailable) return false;
  $("runner-status").textContent = runnerUnavailable;
  show("runner-status", true);
  return true;
}

function updateModelSummary() {
  const option = $("model").selectedOptions[0];
  $("model-summary").textContent = option ? "Model: " + option.textContent : "";
}
$("model").addEventListener("change", updateModelSummary);

async function request(path, method = "GET", input) {
  let response;
  try {
    response = await fetch("/api/" + path, {
      credentials: "same-origin",
      method,
      ...(input !== undefined ? {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
      } : {}),
    });
  } catch {
    throw new Error("The workbench could not reach the server. Check your connection and try again.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && path !== "session") setSession(false);
    const message = detailMessage(body.detail || body.error);
    const offline = reportRunnerUnavailable(message);
    const error = new Error((offline ? runnerUnavailable : message) || (response.status === 401
      ? "Sign in to continue."
      : "The server could not complete that request (" + response.status + ")."));
    error.status = response.status;
    throw error;
  }
  return body;
}

let revised = false;
$("revision-button").addEventListener("click", () => {
  revised = !revised;
  $("revision-button").setAttribute("aria-pressed", String(revised));
  $("revision-button").setAttribute("aria-label", revised ? "Show the starting version" : "Show the revision");
  $("revision-button").firstChild.nodeValue = revised ? "Show the starting version " : "Show the revision ";
  $("demo-ledger").toggleAttribute("data-revised", revised);
  $("demo-prompt-label").textContent = revised ? "Revised instructions" : "Starting instructions";
  $("demo-prompt").textContent = revised
    ? "Classify each request as billing, account, or technical. If the request concerns an invoice or a charge, choose billing even if the person reports an error."
    : "Classify each request as billing, account, or technical.";
  $("demo-column").textContent = revised ? "Revised" : "Baseline";
  $("demo-change").textContent = revised ? "billing" : "technical";
  $("demo-change").dataset.match = revised ? "yes" : "no";
  $("demo-score").querySelector("strong").textContent = revised ? "3 / 3" : "2 / 3";
});

let sessionChecked = false;

function setSession(authenticated) {
  const wasAuthenticated = state.authenticated;
  sessionChecked = true;
  state.authenticated = authenticated;
  show("session-status", false);
  show("signin-form", !authenticated);
  show("workspace", authenticated);
  show("sign-out", authenticated);
  if (authenticated) {
    loadCatalog();
    const previousJob = sessionStorage.getItem("workbench.activeJob");
    if (previousJob && !state.activeJob) startPolling(previousJob);
    return;
  }
  show("runner-status", false);
  if (wasAuthenticated) {
    state.datasetRequest += 1;
    state.catalog = null;
    $("compile-form").reset();
    $("example-rows").value = "";
    $("field-descriptions").value = "";
    $("dataset-summary").textContent = "Loading examples…";
    problem("compile-error");
    problem("program-error");
  }
  state.poll += 1;
  state.activeJob = null;
  sessionStorage.removeItem("workbench.activeJob");
  $("compile-button").disabled = false;
  setProgram(null);
  state.chain = [];
  renderChain();
  $("results").replaceChildren();
  show("results", false);
  show("retry-poll", false);
  $("run-status").textContent = "Run a comparison to see predictions and revised instructions here.";
}

async function checkSession() {
  try {
    const data = await request("session");
    setSession(data.authenticated);
  } catch (error) {
    setSession(false);
    problem("signin-error", error.message);
  }
}

function renderRoute() {
  const live = location.hash === "#live";
  show("walkthrough", !live);
  show("live", live);
  $("walkthrough-tab").removeAttribute("aria-current");
  $("live-tab").removeAttribute("aria-current");
  $(live ? "live-tab" : "walkthrough-tab").setAttribute("aria-current", "page");
  if (live && !sessionChecked) checkSession();
  if (location.hash === "#method") requestAnimationFrame(() => $("method").scrollIntoView());
  if (live || location.hash === "#walkthrough") window.scrollTo(0, 0);
}
document.querySelector(".skip").addEventListener("click", (event) => {
  event.preventDefault();
  $("main").focus();
  $("main").scrollIntoView();
});
window.addEventListener("hashchange", renderRoute);
renderRoute();

$("signin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  const code = $("access-code").value;
  button.disabled = true;
  problem("signin-error");
  try {
    const data = await request("session", "POST", { code });
    setSession(data.authenticated);
    $("live-heading").tabIndex = -1;
    $("live-heading").focus();
  } catch (error) {
    problem("signin-error", error.message);
  } finally {
    button.disabled = false;
    $("access-code").value = "";
  }
});

$("sign-out").addEventListener("click", async () => {
  try {
    await request("session", "DELETE");
    setSession(false);
    $("access-code").value = "";
    $("access-code").focus();
  } catch (error) {
    $("session-status").textContent = error.message;
    show("session-status", true);
  }
});

function populate(select, options, defaultValue, empty = "") {
  select.replaceChildren();
  if (empty) select.add(new Option(empty, ""));
  for (const item of options) {
    const id = typeof item === "string" ? item : item.id;
    const label = typeof item === "string" ? item : item.label || item.id;
    select.add(new Option(label, id));
  }
  if ([...select.options].some((option) => option.value === defaultValue)) select.value = defaultValue;
}

async function loadCatalog() {
  if (state.loadingCatalog) return state.loadingCatalog;
  if (state.catalog) return;
  state.loadingCatalog = (async () => {
    $("compile-button").disabled = true;
    try {
      const catalog = await request("catalog");
      populate($("dataset"), [...catalog.datasets, { id: "custom", label: "Custom examples" }], catalog.datasets[0]?.id);
      populate($("model"), catalog.models, catalog.default_model);
      updateModelSummary();
      if (catalog.runner_online === false) reportRunnerUnavailable("The Mac runner is offline.");
      populate($("teacher-model"), catalog.models, "", "Use the main model");
      populate($("module"), catalog.modules, "Predict");
      updateHint();
      populate($("metric"), catalog.metrics, "Exact Match");
      populate($("optimizer"), catalog.optimizers, "GEPA");
      show("chain-tools", Boolean(catalog.chains));
      renderChain();
      if ($("dataset").value) await loadDataset($("dataset").value);
      if (state.authenticated) state.catalog = catalog;
    } catch (error) {
      problem("compile-error", error.message);
      $("dataset-summary").textContent = "Could not load the catalog.";
      show("retry-catalog", true);
    } finally {
      $("compile-button").disabled = Boolean(state.activeJob);
    }
  })();
  try {
    await state.loadingCatalog;
  } finally {
    state.loadingCatalog = null;
  }
}

function writeDataset(data) {
  $("instructions").value = data.instructions;
  $("input-fields").value = data.input_fields.join(", ");
  $("output-fields").value = data.output_fields.join(", ");
  $("example-rows").value = print(data.rows);
  $("field-descriptions").value = data.field_descriptions ? print(data.field_descriptions) : "";
  $("dataset-summary").textContent = [data.label, data.rows.length + " examples"].filter(Boolean).join(" · ");
}

async function loadDataset(id) {
  const sequence = ++state.datasetRequest;
  problem("compile-error");
  if (id === "custom") {
    writeDataset({ label: "Custom dataset", instructions: "", input_fields: [], output_fields: [], rows: [] });
    $("example-rows").closest("details").open = true;
    return;
  }
  $("dataset-summary").textContent = "Loading examples…";
  try {
    const dataset = await request("datasets/" + encodeURIComponent(id));
    if (sequence === state.datasetRequest) writeDataset(dataset);
  } catch (error) {
    if (sequence !== state.datasetRequest) return;
    $("dataset-summary").textContent = "Could not load the selected dataset.";
    problem("compile-error", error.message);
  }
}

$("dataset").addEventListener("change", (event) => loadDataset(event.target.value));

function parseObject(value, description) {
  let parsed;
  try {
    parsed = JSON.parse(value);
  } catch {
    throw new Error(description + " must be valid JSON.");
  }
  if (!parsed || typeof parsed !== "object") throw new Error(description + " must be a JSON object or array.");
  return parsed;
}

async function readSmallFile(file) {
  if (file.size > 600_000) throw new Error("Choose a file smaller than 600 KB.");
  return file.text();
}

$("dataset-file").addEventListener("change", async (event) => {
  const input = event.currentTarget;
  const file = input.files?.[0];
  if (!file) return;
  const sequence = ++state.datasetRequest;
  problem("compile-error");
  try {
    const value = await readSmallFile(file);
    const data = /\.csv$/i.test(file.name)
      ? await request("datasets/parse", "POST", { csv: value })
      : parseObject(value, "The dataset");
    const rows = Array.isArray(data) ? data : data.rows;
    if (!Array.isArray(rows) || !rows.length || rows.some((row) => !row || Array.isArray(row) || typeof row !== "object")) {
      throw new Error("The dataset needs an array of example rows.");
    }
    const fields = data.fields || Object.keys(rows[0]);
    if (!Array.isArray(fields) || fields.length < 2 || fields.some((field) => typeof field !== "string")) {
      throw new Error("Use at least two columns, including an input and an expected output.");
    }
    if (sequence !== state.datasetRequest) return;
    $("dataset").value = "custom";
    writeDataset({
      label: file.name,
      instructions: data.instructions || $("instructions").value,
      input_fields: data.input_fields || fields.slice(0, -1),
      output_fields: data.output_fields || fields.slice(-1),
      field_descriptions: data.field_descriptions,
      rows,
    });
    $("example-rows").closest("details").open = true;
    $("dataset-summary").textContent += " · Check the inferred input and output fields below.";
  } catch (error) {
    if (sequence === state.datasetRequest) problem("compile-error", error.message);
  } finally {
    input.value = "";
  }
});

function fieldList(id) {
  return $(id).value.split(",").map((field) => field.trim()).filter(Boolean);
}

function updateHint() {
  show("hint-control", $("module").value === "ChainOfThoughtWithHint");
}
$("module").addEventListener("change", updateHint);

function taskInputs() {
  const rows = parseObject($("example-rows").value, "The example rows");
  if (!Array.isArray(rows)) throw new Error("Example rows must be a JSON array.");
  const inputFields = fieldList("input-fields");
  const outputFields = fieldList("output-fields");
  const fields = [...inputFields, ...outputFields];
  if (!inputFields.length || !outputFields.length) throw new Error("Set at least one input field and one output field.");
  if (fields.some((field) => !/^[A-Za-z][A-Za-z0-9_]{0,39}$/.test(field)) || new Set(fields).size !== fields.length) {
    throw new Error("Use unique field names up to 40 characters long. Start each name with a letter, then use letters, digits, or underscores.");
  }
  const descriptionsText = $("field-descriptions").value.trim();
  const descriptions = descriptionsText ? parseObject(descriptionsText, "Field descriptions") : undefined;
  if (descriptions && (Array.isArray(descriptions) || Object.values(descriptions).some((value) => typeof value !== "string"))) {
    throw new Error("Field descriptions must map names to text, like " + print({ label: "billing, account, or technical" }) + ".");
  }
  return {
    task: {
      instructions: $("instructions").value.trim(),
      input_fields: inputFields,
      output_fields: outputFields,
      field_descriptions: descriptions,
      hint: $("hint-control").hidden ? undefined : ($("module-hint").value.trim() || undefined),
      model: $("model").value,
      teacher_model: $("teacher-model").value || undefined,
      module: $("module").value,
      metric: $("metric").value,
      optimizer: $("optimizer").value,
    },
    rows,
    budget: $("budget").value,
  };
}

$("compile-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.activeJob) return;
  problem("compile-error");
  const button = $("compile-button");
  button.disabled = true;
  try {
    const data = taskInputs();
    const { id } = await request("compile", "POST", data);
    show("runner-status", false);
    startPolling(id);
  } catch (error) {
    problem("compile-error", error.message);
    button.disabled = false;
  }
});

function startPolling(id) {
  state.activeJob = id;
  sessionStorage.setItem("workbench.activeJob", id);
  $("compile-button").disabled = true;
  show("retry-poll", false);
  show("results", false);
  $("run-status").textContent = "Waiting for the comparison to start…";
  pollJob(id, ++state.poll);
}

async function pollJob(id, sequence, failures = 0) {
  try {
    const job = await request("jobs/" + encodeURIComponent(id));
    if (sequence !== state.poll) return;
    const runError = detailMessage(job.error);
    const offline = job.status === "failed" && reportRunnerUnavailable(runError);
    const messages = {
      queued: "Waiting for the Mac runner…",
      running: "Running the comparison with Codex. This can take a few minutes.",
      succeeded: "Comparison complete.",
      failed: offline ? runnerUnavailable : "Run failed. " + (runError || "Check the setup and run the comparison again."),
    };
    $("run-status").textContent = messages[job.status] || "Checking run status…";
    if (job.status === "succeeded" || job.status === "failed") {
      state.activeJob = null;
      sessionStorage.removeItem("workbench.activeJob");
      $("compile-button").disabled = false;
      if (job.status === "succeeded") renderResult(job.result);
      return;
    }
    setTimeout(() => pollJob(id, sequence), 1600);
  } catch (error) {
    if (sequence !== state.poll) return;
    if (error.status === 404) {
      state.activeJob = null;
      sessionStorage.removeItem("workbench.activeJob");
      $("compile-button").disabled = false;
      $("run-status").textContent = "This run is no longer available. Start a new comparison.";
      return;
    }
    if (failures < 2) {
      $("run-status").textContent = "Connection interrupted. Checking the run again…";
      setTimeout(() => pollJob(id, sequence, failures + 1), 2000);
      return;
    }
    $("run-status").textContent = error.message;
    show("retry-poll", true);
  }
}

$("retry-poll").addEventListener("click", () => {
  if (state.activeJob) startPolling(state.activeJob);
});

function percentage(score) {
  return Number.isFinite(score) ? new Intl.NumberFormat("en", {
    style: "percent",
    maximumFractionDigits: 1,
  }).format(score) : "—";
}

function values(value) {
  if (value == null) return "—";
  if (typeof value === "string") return value;
  return Object.entries(value).map(([key, item]) => key + " = " + String(item)).join("\n");
}

function outputBlock(label, content) {
  const block = node("div");
  block.append(node("strong", label), node("pre", content, "run-output"));
  return block;
}

function renderResult(result) {
  const results = $("results");
  results.replaceChildren();
  const scores = node("div", undefined, "scoreline");
  for (const [label, score] of [["Baseline", result.baseline_score], ["Optimized", result.optimized_score]]) {
    const block = node("div");
    block.append(node("strong", percentage(score)), node("span", label + " score"));
    scores.append(block);
  }
  const split = result.split;
  const prompt = node("details", undefined, "incision prompt-review");
  const promptBody = node("div", undefined, "detail-body case-grid");
  promptBody.append(
    outputBlock("Starting instructions", result.baseline_instructions),
    outputBlock("Optimized instructions", result.optimized_instructions),
  );
  prompt.append(node("summary", "Compare instructions"), promptBody);
  results.append(scores);
  if (result.program_changed === false) {
    results.append(node("p", "The optimizer kept the original program. Both columns show the same evaluation.", "help splits"));
  }
  if (split) {
    results.append(node("p", split.train + " training · " + split.validation + " validation · " + split.test + " reserved for scoring", "help splits"));
  }
  if (Number.isInteger(result.model_calls) && Number.isInteger(result.model_call_limit)) {
    results.append(node("p", `${result.model_calls} model calls · limit ${result.model_call_limit}`, "help splits"));
  }
  for (const [index, example] of (result.examples || []).entries()) {
    const item = node("details", undefined, "case");
    const input = Object.values(example.inputs || {}).join(" · ");
    const summary = node("summary", input || "Example " + (index + 1));
    const blocks = node("div", undefined, "case-grid");
    blocks.append(
      outputBlock("Expected", values(example.expected)),
      outputBlock("Baseline · " + percentage(example.baseline_score), values(example.baseline)),
      outputBlock("Optimized · " + percentage(example.optimized_score), values(example.optimized)),
    );
    item.append(summary, blocks);
    results.append(item);
  }
  results.append(prompt);
  if (result.program?.demos?.length) {
    const examples = node("details", undefined, "incision prompt-review");
    examples.append(node("summary", "Examples kept in the program"), node("pre", print(result.program.demos), "run-output"));
    results.append(examples);
  }
  show("results", true);
  setProgram(result.program, result.baseline_program);
}

function setProgram(program, baseline = null) {
  state.program = program || null;
  state.baseline = baseline || null;
  $("download-program").disabled = !program;
  $("program-status").textContent = program
    ? "Loaded " + program.task.module + " · " + program.task.model
    : "No program loaded.";
  show("predict-form", Boolean(program));
  const fields = $("prediction-fields");
  fields.replaceChildren();
  $("prediction-result").replaceChildren();
  $("prediction-version").value = "optimized";
  $("prediction-version").disabled = !baseline;
  if (program) {
    for (const [index, field] of program.task.input_fields.entries()) {
      const id = "prediction-field-" + index;
      const group = node("div", undefined, "control");
      const label = node("label", field);
      label.htmlFor = id;
      const input = node("textarea");
      input.rows = 2;
      input.id = id;
      input.name = field;
      input.required = true;
      group.append(label, input);
      fields.append(group);
    }
  }
  renderChain();
}

$("program-file").addEventListener("change", async (event) => {
  const input = event.currentTarget;
  const file = input.files?.[0];
  if (!file) return;
  problem("program-error");
  try {
    const { program } = await request("programs/import", "POST", {
      program: parseObject(await readSmallFile(file), "The program"),
    });
    setProgram(program);
  } catch (error) {
    problem("program-error", error.message);
  } finally {
    input.value = "";
  }
});

$("download-program").addEventListener("click", () => {
  if (!state.program) return;
  const href = URL.createObjectURL(new Blob([print(state.program) + "\n"], { type: "application/json" }));
  const anchor = node("a");
  anchor.href = href;
  anchor.download = "dspy-workbench-program.json";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
});

$("predict-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const result = $("prediction-result");
  const program = $("prediction-version").value === "baseline" ? state.baseline : state.program;
  button.disabled = true;
  result.textContent = "Getting a prediction…";
  try {
    const { outputs } = await request("predict", "POST", {
      program,
      inputs: Object.fromEntries(new FormData(form)),
    });
    result.replaceChildren(outputBlock("Prediction", values(outputs)));
  } catch (error) {
    result.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

function renderChain() {
  const container = $("chain-body");
  // Keep current bindings and input text when a different program is imported.
  const previousInputs = container.querySelector("textarea")?.value;
  container.replaceChildren();
  container.append(node("p", "Add 2 to 4 programs. A step uses earlier outputs or the starting inputs. Fields with matching names connect automatically.", "help"));
  const add = node("button", "Add loaded program", "quiet");
  add.type = "button";
  add.disabled = !state.program || state.chain.length >= 4;
  add.addEventListener("click", () => {
    state.chain.push({ program: state.program, bindings: {} });
    renderChain();
  });
  const actions = node("div", undefined, "actions");
  actions.append(add);
  container.append(actions);
  for (const [index, step] of state.chain.entries()) {
    const block = node("div", undefined, "chain-step");
    const title = node("h3", "Step " + (index + 1) + " · " + step.program.task.output_fields.join(", "));
    block.append(title, node("p", step.program.task.instructions, "help"));
    for (const [fieldIndex, field] of step.program.task.input_fields.entries()) {
      const control = node("div", undefined, "control");
      const fieldId = "chain-step-" + index + "-field-" + fieldIndex;
      const label = node("label", "Source for " + field);
      label.htmlFor = fieldId;
      const input = node("input");
      input.id = fieldId;
      input.placeholder = field;
      input.value = step.bindings[field] || "";
      input.addEventListener("input", () => {
        const target = input.value.trim();
        if (target) step.bindings[field] = target;
        else delete step.bindings[field];
      });
      control.append(label, input);
      block.append(control);
    }
    const remove = node("button", "Remove step " + (index + 1), "quiet");
    remove.type = "button";
    remove.addEventListener("click", () => {
      state.chain.splice(index, 1);
      renderChain();
    });
    const stepActions = node("div", undefined, "actions");
    stepActions.append(remove);
    block.append(stepActions);
    container.append(block);
  }
  if (state.chain.length < 2) return;
  const form = node("form");
  const label = node("label", "Starting inputs (JSON)");
  label.htmlFor = "chain-inputs";
  const input = node("textarea");
  input.id = "chain-inputs";
  input.rows = 3;
  input.required = true;
  input.value = previousInputs ?? print(Object.fromEntries(
    state.chain[0].program.task.input_fields.map((field) => [state.chain[0].bindings[field] || field, ""]),
  ));
  const controls = node("div", undefined, "control");
  controls.append(label, input);
  const run = node("button", "Run chain", "quiet");
  run.type = "submit";
  const runActions = node("div", undefined, "actions");
  runActions.append(run);
  const result = node("div");
  result.id = "chain-output";
  result.setAttribute("role", "status");
  form.append(controls, runActions, result);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    run.disabled = true;
    result.textContent = "Running the chain…";
    try {
      const inputs = parseObject(input.value, "Starting inputs");
      if (Array.isArray(inputs)) throw new Error("Starting inputs must be a JSON object.");
      const response = await request("chains/predict", "POST", { steps: state.chain, inputs });
      result.replaceChildren(outputBlock("Chain output", values(response.outputs)));
      for (const [index, step] of response.steps.entries()) {
        result.append(outputBlock("Step " + (index + 1), values(step.outputs)));
      }
    } catch (error) {
      result.textContent = error.message;
    } finally {
      run.disabled = false;
    }
  });
  container.append(form);
}

$("retry-catalog").addEventListener("click", () => {
  show("retry-catalog", false);
  problem("compile-error");
  loadCatalog();
});
