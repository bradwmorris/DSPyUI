"""JSON request and portable program formats for the workbench."""

from __future__ import annotations

import keyword
from math import isfinite
import os
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, field_validator, model_validator

DEFAULT_MODELS = (
    "codex/gpt-6-luna",
    "codex/gpt-6-sol",
)
MODULES = ("Predict", "ChainOfThought", "ChainOfThoughtWithHint")
METRICS = ("Exact Match", "Token F1", "Cosine Similarity", "LLM-as-a-Judge")
OPTIMIZERS = ("GEPA", "BootstrapFewShot", "BootstrapRS", "MIPROv2", "COPRO", "LabeledFewShot")
MAX_ROWS = 120
MAX_CELL_CHARS = 2_000
MAX_FIELDS = 8
MAX_CSV_CHARS = 240_000
MAX_DATA_CHARS = 160_000
PROGRAM_FORMAT = "dspyui-workbench/v1"

# Avoid names used for DSPy call arguments, generated fields, or Example methods.
RESERVED_FIELDS = frozenset({
    "augmented", "config", "copy", "demos", "dump_state", "get", "hint", "inputs", "items",
    "keys", "labels", "lm", "model_config", "model_fields", "model_fields_set", "model_post_init",
    "pop", "reasoning", "signature", "toDict", "values", "with_inputs", "without",
})

FieldName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")]


def _text_cell(value):
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is float and not isfinite(value):
        raise ValueError("Use a finite value in example cells.")
    return str(value) if type(value) in {int, float} else value


Cell = Annotated[str, StringConstraints(max_length=MAX_CELL_CHARS), BeforeValidator(_text_cell)]
Row = Annotated[dict[FieldName, Cell], Field(max_length=MAX_FIELDS + 2)]
FieldList = Annotated[list[FieldName], Field(min_length=1, max_length=MAX_FIELDS)]
ModelName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_./:-]{0,115}$")]
Description = Annotated[str, StringConstraints(max_length=400)]
Instructions = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4_000)]
ModuleName = Literal["Predict", "ChainOfThought", "ChainOfThoughtWithHint"]
MetricName = Literal["Exact Match", "Token F1", "Cosine Similarity", "LLM-as-a-Judge"]
OptimizerName = Literal["GEPA", "BootstrapFewShot", "BootstrapRS", "MIPROv2", "COPRO", "LabeledFewShot"]
BudgetName = Literal["quick", "standard"]


def model_choices() -> tuple[str, ...]:
    configured = os.environ.get("DSPYUI_MODELS")
    names = DEFAULT_MODELS if configured is None else tuple(
        dict.fromkeys(name.strip() for name in configured.split(",") if name.strip())
    )
    return tuple(name for name in names if name in DEFAULT_MODELS)


def default_model() -> str | None:
    choices = model_choices()
    requested = os.environ.get("DSPYUI_DEFAULT_MODEL")
    return requested if requested in choices else next(iter(choices), None)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Task(StrictModel):
    instructions: Instructions
    input_fields: FieldList
    output_fields: FieldList
    field_descriptions: Annotated[dict[FieldName, Description], Field(max_length=MAX_FIELDS)] = Field(default_factory=dict)
    module: ModuleName = "Predict"
    model: ModelName
    teacher_model: ModelName | None = None
    metric: MetricName = "Exact Match"
    optimizer: OptimizerName = "GEPA"
    hint: Description = ""

    @field_validator("model", "teacher_model")
    @classmethod
    def allowlisted_models(cls, name: str | None) -> str | None:
        if name is not None and name not in model_choices():
            raise ValueError("Choose a model enabled by the server.")
        return name

    @model_validator(mode="after")
    def validate_fields(self) -> Task:
        ordered_fields = self.input_fields + self.output_fields
        if len(ordered_fields) > MAX_FIELDS:
            raise ValueError(f"Use at most {MAX_FIELDS} input and output fields in total.")
        all_fields = set(ordered_fields)
        if len(all_fields) != len(ordered_fields):
            raise ValueError("Input and output field names must be distinct.")
        if any(keyword.iskeyword(name) or name in RESERVED_FIELDS for name in all_fields):
            raise ValueError("Choose different names for reserved fields such as reasoning, hint, or config.")
        if self.field_descriptions.keys() - all_fields:
            raise ValueError("A field description refers to a field outside the task.")
        return self


class CompileRequest(StrictModel):
    task: Task
    rows: Annotated[list[Row], Field(min_length=3, max_length=MAX_ROWS)]
    budget: BudgetName = "quick"

    @model_validator(mode="after")
    def validate_rows(self) -> CompileRequest:
        fields = set(self.task.input_fields + self.task.output_fields)
        if sum(len(value) for row in self.rows for value in row.values()) > MAX_DATA_CHARS:
            raise ValueError(f"Keep the dataset under {MAX_DATA_CHARS:,} characters.")
        unique_inputs = set()
        for index, row in enumerate(self.rows, 1):
            if row.keys() != fields:
                raise ValueError(f"Row {index} must have exactly the task's input and output fields.")
            if any(not row[name].strip() for name in self.task.output_fields):
                raise ValueError(f"Row {index} needs a reference in each output field.")
            if not any(row[name].strip() for name in self.task.input_fields):
                raise ValueError(f"Row {index} needs a value in at least one input field.")
            unique_inputs.add(tuple(row[name].strip().casefold() for name in self.task.input_fields))
        if len(unique_inputs) < 3:
            raise ValueError("Provide at least three distinct inputs for training, validation, and testing.")
        return self


class Program(StrictModel):
    format: Literal["dspyui-workbench/v1"]
    task: Task
    demos: Annotated[list[Row], Field(max_length=8)] = Field(default_factory=list)
    field_prefixes: Annotated[dict[FieldName, Description], Field(max_length=MAX_FIELDS + 2)] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_demonstrations(self) -> Program:
        inputs = set(self.task.input_fields)
        outputs = set(self.task.output_fields)
        extra = {"reasoning"} if self.task.module != "Predict" else set()
        if self.task.module == "ChainOfThoughtWithHint":
            extra.add("hint")
        if self.field_prefixes.keys() - (inputs | outputs | extra):
            raise ValueError("A field prefix refers to a field outside the program.")
        for demo in self.demos:
            if not inputs | outputs <= demo.keys() or demo.keys() - (inputs | outputs | extra):
                raise ValueError("Each demonstration must match its program fields.")
        return self


class ProgramRequest(StrictModel):
    program: Program


class PredictRequest(ProgramRequest):
    inputs: Row

    @model_validator(mode="after")
    def validate_inputs(self) -> PredictRequest:
        if self.inputs.keys() != set(self.program.task.input_fields):
            raise ValueError("Supply exactly the program's input fields.")
        if not any(value.strip() for value in self.inputs.values()):
            raise ValueError("Supply a value in at least one input field.")
        return self


class ChainStep(ProgramRequest):
    bindings: Annotated[dict[FieldName, FieldName], Field(max_length=MAX_FIELDS)] = Field(default_factory=dict)


class ChainRequest(StrictModel):
    steps: Annotated[list[ChainStep], Field(min_length=2, max_length=4)]
    inputs: Row

    @model_validator(mode="after")
    def validate_bindings(self) -> ChainRequest:
        available = set(self.inputs)
        for index, step in enumerate(self.steps, 1):
            fields = step.program.task.input_fields
            if step.bindings.keys() - set(fields):
                raise ValueError(f"Step {index} binds a field outside its inputs.")
            for field in fields:
                source = step.bindings.get(field, field)
                if source not in available:
                    raise ValueError(f"Step {index} needs an input named {source}.")
            available.update(step.program.task.output_fields)
        return self


class CsvRequest(StrictModel):
    csv: Annotated[str, StringConstraints(min_length=1, max_length=MAX_CSV_CHARS)]
