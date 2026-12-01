"""Bounded DSPy compilation, evaluation, and portable program inference."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from statistics import fmean
from threading import Lock

# DSPy otherwise downloads its own provider-pricing map on import.
os.environ.setdefault("DSPY_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import dspy

from .codex_model import CodexJSONAdapter, CodexLM
from .schema import (
    DEFAULT_MODELS,
    MAX_CELL_CHARS,
    PROGRAM_FORMAT,
    ChainRequest,
    CompileRequest,
    PredictRequest,
    Program,
    Task,
)

# Upstream installs a default provider LM only when no LM is active.
# Leave the workbench process without that fallback.
with dspy.context(lm=CodexLM(DEFAULT_MODELS[0])):
    from dspyui.core import create_custom_signature, create_metric, create_module, with_feedback

# DSPy can log full evaluation examples and reflected instructions. The
# workbench reports only sanitized summaries and error classes to server logs.
dspy.disable_logging()

MAX_PROMPT_BYTES = 24_000


class RunError(Exception):
    """A safe run failure whose message may be shown to the user."""


@dataclass(frozen=True)
class Budget:
    metric_calls: int
    lm_calls: int
    prompt_bytes: int
    max_train_rows: int
    max_validation_rows: int
    max_test_rows: int


BUDGETS = {
    "quick": Budget(18, 90, 550_000, 32, 6, 10),
    "standard": Budget(40, 220, 1_800_000, 80, 14, 24),
}


def _run_budget(request: CompileRequest) -> Budget:
    budget = BUDGETS[request.budget]
    task = request.task
    judgements_per_call = 2 if task.metric == "LLM-as-a-Judge" else 1
    held_out_calls = 2 * budget.max_test_rows
    if task.optimizer in {"COPRO", "BootstrapFewShot"}:
        passes = 3 if task.optimizer == "COPRO" else 1
        available = budget.lm_calls // judgements_per_call - held_out_calls - 4
        return replace(budget, max_train_rows=min(budget.max_train_rows, max(1, available // passes)))
    if task.optimizer == "BootstrapRS":
        # Six validation sweeps and up to four training sweeps on these settings.
        limits = (7, 3, 7) if request.budget == "quick" else (21, 6, 12)
        if judgements_per_call == 1:
            limits = (11, 4, 8) if request.budget == "quick" else (29, 8, 20)
    elif task.optimizer == "MIPROv2":
        # Leave room for instruction generation and the dataset summary.
        limits = (8, 3, 5) if request.budget == "quick" else (22, 8, 12)
    else:
        return budget
    max_train, max_validation, max_test = limits
    return replace(budget, max_train_rows=max_train, max_validation_rows=max_validation, max_test_rows=max_test)


@dataclass
class BudgetLedger:
    max_calls: int
    max_prompt_bytes: int
    calls: int = 0
    prompt_bytes: int = 0
    failure: RunError | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)

    def __deepcopy__(self, memo):
        # Optimizers copy language models. Every copy draws from the same run.
        return self

    def reserve(self, prompt_bytes: int) -> None:
        with self._lock:
            if self.failure is not None:
                raise RunError(str(self.failure))
            if prompt_bytes > MAX_PROMPT_BYTES:
                self.failure = RunError("A model prompt was too large. Shorten the instructions or example cells.")
            elif self.calls >= self.max_calls or self.prompt_bytes + prompt_bytes > self.max_prompt_bytes:
                self.failure = RunError("This run reached its model-call limit. Try a smaller dataset or a larger run budget.")
            if self.failure is not None:
                raise RunError(str(self.failure))
            self.calls += 1
            self.prompt_bytes += prompt_bytes

    def remember_codex_failure(self, exc: Exception) -> RunError:
        message = "The signed-in Codex request timed out. Try again." if isinstance(exc, TimeoutError) else str(exc)
        with self._lock:
            if self.failure is None:
                self.failure = RunError(message)
            return RunError(str(self.failure))


def make_model(model: str) -> dspy.BaseLM:
    """Build a signed-in Codex model. Test runs can inject a fake here."""
    return CodexLM(model)


def _with_ledger(model: str, ledger: BudgetLedger) -> dspy.BaseLM:
    lm = make_model(model)
    if isinstance(lm, CodexLM):
        lm.ledger = ledger
    return lm


def _adapter(lm: dspy.BaseLM):
    if isinstance(lm, CodexLM):
        return CodexJSONAdapter()
    return dspy.ChatAdapter(use_native_function_calling=False)


def _new_module(task: Task) -> dspy.Module:
    signature = create_custom_signature(
        task.input_fields,
        task.output_fields,
        task.instructions,
        [task.field_descriptions.get(field_name, "") for field_name in task.input_fields],
        [task.field_descriptions.get(field_name, "") for field_name in task.output_fields],
    )
    return create_module(task.module, signature, hint=task.hint)


def _ordered_groups(request: CompileRequest) -> list[list[dict[str, str]]]:
    groups = defaultdict(list)
    for row in request.rows:
        key = tuple(row[field].strip().casefold() for field in request.task.input_fields)
        groups[key].append(dict(row))

    # Stable across retries and row order. Related duplicate inputs stay in one partition.
    def key_hash(fields):
        return hashlib.sha256(json.dumps(fields, ensure_ascii=True).encode()).digest()

    return [
        sorted(groups[key], key=lambda row: tuple(
            row[field] for field in request.task.input_fields + request.task.output_fields
        ))
        for key in sorted(groups, key=key_hash)
    ]


def _split_rows(request: CompileRequest, budget: Budget):
    groups = _ordered_groups(request)
    count = len(groups)
    test_groups = min(max(1, round(count * 0.2)), count - 2)
    validation_groups = min(max(1, round(count * 0.2)), count - test_groups - 1)
    train_groups = count - test_groups - validation_groups

    def flatten(selected, maximum):
        # Sample across input groups before taking multiple references from any one group.
        rows = []
        for index in range(max(map(len, selected))):
            for group in selected:
                if index < len(group):
                    rows.append(group[index])
                    if len(rows) == maximum:
                        return rows
        return rows

    return (
        flatten(groups[:train_groups], budget.max_train_rows),
        flatten(groups[train_groups:train_groups + validation_groups], budget.max_validation_rows),
        flatten(groups[train_groups + validation_groups:], budget.max_test_rows),
    )


def _examples(rows, field_names):
    return [dspy.Example(row).with_inputs(*field_names) for row in rows]


def _metric(task: Task, judge_lm):
    if task.metric in {"Exact Match", "LLM-as-a-Judge"}:
        return create_metric(task.metric, task.output_fields, judge_model=judge_lm)

    def token_metric(gold, prediction, trace=None, pred_name=None, pred_trace=None):
        def compare(expected, actual):
            left = Counter(re.findall(r"\w+", expected.casefold()))
            right = Counter(re.findall(r"\w+", actual.casefold()))
            if not left or not right:
                return float(expected.strip() == actual.strip())
            if task.metric == "Token F1":
                return 2 * sum((left & right).values()) / (left.total() + right.total())
            dot = sum(value * right[word] for word, value in left.items())
            norm_left = math.sqrt(sum(value**2 for value in left.values()))
            norm_right = math.sqrt(sum(value**2 for value in right.values()))
            return min(1.0, dot / (norm_left * norm_right))

        return fmean(compare(str(gold[field]), str(prediction[field])) for field in task.output_fields)

    return token_metric


def _score(metric, example, prediction) -> float:
    result = metric(example, prediction)
    score = float(result.score if isinstance(result, dspy.Prediction) else result)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RunError("The metric returned an invalid score. Choose a different metric and try again.")
    return score


def _evaluate(module, samples, task, metric):
    evaluated = []
    for example in samples:
        inputs = {field: example[field] for field in task.input_fields}
        expected = {field: example[field] for field in task.output_fields}
        prediction = module(**inputs)
        outputs = {field: str(prediction[field]) for field in task.output_fields}
        evaluated.append((inputs, expected, outputs, _score(metric, example, prediction)))
    return evaluated


def _optimize(task, student, teacher_lm, metric, trainset, valset, budget):
    def scalar_metric(example, prediction, trace=None):
        return _score(metric, example, prediction)

    if task.optimizer == "GEPA":
        optimizer = dspy.GEPA(
            metric=with_feedback(metric, task.output_fields),
            max_metric_calls=budget.metric_calls,
            reflection_minibatch_size=min(3, len(trainset)),
            reflection_lm=teacher_lm,
            skip_perfect_score=False,
            use_merge=False,
            num_threads=1,
            track_stats=True,
            seed=0,
        )
        return optimizer.compile(student, trainset=trainset, valset=valset)

    if task.optimizer == "LabeledFewShot":
        return dspy.LabeledFewShot(k=min(4, len(trainset))).compile(student, trainset=trainset)

    teacher = student.deepcopy()
    teacher.set_lm(teacher_lm)
    if task.optimizer == "BootstrapFewShot":
        optimizer = dspy.BootstrapFewShot(metric=scalar_metric, max_bootstrapped_demos=2, max_labeled_demos=4)
        return optimizer.compile(student, teacher=teacher, trainset=trainset)

    if task.optimizer == "BootstrapRS":
        optimizer = dspy.BootstrapFewShotWithRandomSearch(
            metric=scalar_metric,
            max_bootstrapped_demos=2,
            max_labeled_demos=4,
            num_candidate_programs=3,
            num_threads=1,
        )
        return optimizer.compile(student, trainset=trainset, valset=valset, teacher=teacher)

    if task.optimizer == "MIPROv2":
        optimizer = dspy.MIPROv2(
            metric=scalar_metric,
            prompt_model=teacher_lm,
            task_model=dspy.settings.lm,
            auto=None,
            num_candidates=3,
            num_threads=1,
            max_bootstrapped_demos=1,
            max_labeled_demos=2,
        )
        return optimizer.compile(
            student,
            trainset=trainset,
            valset=valset,
            teacher=teacher,
            num_trials=4,
            minibatch=False,
            program_aware_proposer=False,
        )

    optimizer = dspy.COPRO(prompt_model=teacher_lm, metric=scalar_metric, breadth=3, depth=1)
    return optimizer.compile(
        student,
        trainset=trainset,
        eval_kwargs={"num_threads": 1, "display_progress": False, "display_table": False},
    )


def _make_portable(task: Task, module) -> Program:
    predictor = module.named_predictors()[0][1]
    fields = [*task.input_fields, *task.output_fields, "reasoning", "hint"]
    demos = []
    for demo in predictor.demos:
        entry = {name: str(demo[name]) for name in fields if name in demo}
        if any(len(value) > MAX_CELL_CHARS for value in entry.values()):
            raise RunError("The compiled program contains a demonstration too large to export.")
        # An incomplete generated demo cannot be imported reproducibly.
        if set(task.input_fields + task.output_fields) <= entry.keys():
            demos.append(entry)
    portable_task = task.model_dump(mode="json")
    portable_task["instructions"] = predictor.signature.instructions
    portable_task["field_descriptions"] = {
        field_name: predictor.signature.fields[field_name].json_schema_extra["desc"]
        for field_name in task.input_fields + task.output_fields
        if predictor.signature.fields[field_name].json_schema_extra.get("desc")
    }
    try:
        prefixes = {
            name: info.json_schema_extra["prefix"]
            for name, info in predictor.signature.fields.items()
            if info.json_schema_extra.get("prefix")
        }
        return Program(format=PROGRAM_FORMAT, task=portable_task, demos=demos, field_prefixes=prefixes)
    except (TypeError, ValueError):
        raise RunError("The optimizer returned a program outside the portable format limits. Try a shorter task.") from None


def _restore(program: Program) -> dspy.Module:
    module = _new_module(program.task)
    # Assign only validated, inert data. No serialized DSPy runtime state or model config is loaded.
    predictor = module.named_predictors()[0][1]
    for name, prefix in program.field_prefixes.items():
        predictor.signature = predictor.signature.with_updated_fields(name, prefix=prefix)
    predictor.demos = [dict(demo) for demo in program.demos]
    return module


def compile_run(request: CompileRequest | dict) -> dict:
    if not isinstance(request, CompileRequest):
        request = CompileRequest.model_validate(request)
    task = request.task
    budget = _run_budget(request)
    ledger = BudgetLedger(budget.lm_calls, budget.prompt_bytes)
    student_lm = _with_ledger(task.model, ledger)
    teacher_lm = _with_ledger(task.teacher_model or task.model, ledger)
    train, validation, test = _split_rows(request, budget)
    trainset = _examples(train, task.input_fields)
    valset = _examples(validation, task.input_fields)
    testset = _examples(test, task.input_fields)
    metric = _metric(task, teacher_lm)
    student = _new_module(task)
    baseline_program = _make_portable(task, student)

    try:
        with dspy.context(lm=student_lm, adapter=_adapter(student_lm), disable_history=True):
            before = _evaluate(student, testset, task, metric)
            compiled = _optimize(task, student, teacher_lm, metric, trainset, valset, budget)
            if ledger.failure:
                raise ledger.failure
            optimized_program = _make_portable(task, compiled)
            program_changed = optimized_program != baseline_program
            after = _evaluate(compiled, testset, task, metric) if program_changed else before
    except Exception:
        if ledger.failure:
            raise ledger.failure from None
        raise

    split = {"train": len(train), "validation": len(validation), "test": len(test)}
    pairs = [
        {
            "inputs": first[0], "expected": first[1],
            "baseline": first[2], "optimized": last[2],
            "baseline_score": first[3], "optimized_score": last[3],
        }
        for first, last in zip(before, after, strict=True)
    ]
    summary = {
        "baseline_score": fmean(pair["baseline_score"] for pair in pairs),
        "optimized_score": fmean(pair["optimized_score"] for pair in pairs),
        "program_changed": program_changed,
        "baseline_instructions": baseline_program.task.instructions,
        "optimized_instructions": optimized_program.task.instructions,
        "examples": pairs,
        "split": split,
        "unused_rows": len(request.rows) - sum(split.values()),
        "program": optimized_program.model_dump(mode="json"),
        "baseline_program": baseline_program.model_dump(mode="json"),
        "model_calls": ledger.calls,
        "model_call_limit": budget.lm_calls,
    }
    details = getattr(compiled, "detailed_results", None)
    if task.optimizer == "GEPA" and details is not None:
        summary["gepa_candidates"] = len(details.candidates)
        summary["gepa_metric_calls"] = details.total_metric_calls
    return summary


def _predict(program: Program, inputs: dict[str, str], ledger: BudgetLedger) -> dict[str, str]:
    lm = _with_ledger(program.task.model, ledger)
    module = _restore(program)
    try:
        with dspy.context(lm=lm, adapter=_adapter(lm), disable_history=True):
            result = module(**inputs)
    except Exception:
        if ledger.failure:
            raise RunError(str(ledger.failure)) from None
        raise
    return {field: str(result[field]) for field in program.task.output_fields}


def predict_run(request: PredictRequest) -> dict:
    return {"outputs": _predict(request.program, request.inputs, BudgetLedger(4, 65_000))}


def chain_run(request: ChainRequest) -> dict:
    ledger = BudgetLedger(12, 220_000)
    available = dict(request.inputs)
    steps = []
    for step in request.steps:
        fields = step.program.task.input_fields
        inputs = {field: available[step.bindings.get(field, field)] for field in fields}
        outputs = _predict(step.program, inputs, ledger)
        available.update(outputs)
        steps.append({"outputs": outputs})
    return {"outputs": steps[-1]["outputs"], "steps": steps}
