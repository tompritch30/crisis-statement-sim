"""`study.toml` loaded into frozen, validated models. Nothing study-specific lives in code."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["full", "demographics", "none", "placebo", "backstory"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Study(_Frozen):
    seed: int
    bootstrap: int = Field(gt=0)
    max_attempts: int = Field(gt=0)
    results: Path
    personas: Path


class Frame(_Frozen):
    instructions: str
    person: str
    user: str


class Arm(_Frozen):
    statement: str
    facts: str = ""


class Question(_Frozen):
    key: str
    kind: Literal["text", "choice"]
    text: str
    options: tuple[str, ...] = ()  # a choice item's score is its position here
    max_length: int = 500


class Source(_Frozen):
    url: str
    sha256: str
    member: str = ""


class PartyCheck(_Frozen):
    attitude: str
    code: int


class Personas(_Frozen):
    size: int = Field(gt=0)
    max_donor_uses: int = Field(gt=0)
    match_on: tuple[str, ...]
    none: str
    placebo: str
    demographics: str
    full: str
    attitudes: dict[str, dict[int, str]]
    backstory: dict[str, dict[int, str]]  # the same codes as experience lines (mode "backstory")
    party_check: PartyCheck
    sources: dict[Literal["recs", "gss"], Source]


class Model(_Frozen):
    """One model's settings. `effort`: Claude effort or OpenAI reasoning effort; `thinking_budget`: Gemini."""

    usd_per_mtok: tuple[float, float]  # input, output
    cache_usd_per_mtok: tuple[float, float] | None = None  # cache write, cache read
    output_tokens: int = Field(gt=0)  # expected per call, for the estimate
    max_output_tokens: int = Field(gt=0)
    effort: str | None = None
    thinking_budget: int | None = None


class Run(_Frozen):
    arms: tuple[str, ...]
    personas: int = Field(gt=0)
    calls: int = Field(gt=0)
    mode: Mode
    models: tuple[str, ...]


class Index(_Frozen):
    """The weighted mean of choice items' scores, each over its top score, x 100 (`analysis.scores`)."""

    key: str
    weights: dict[str, float]


class Analysis(_Frozen):
    primary: str
    trust: str
    items: tuple[str, ...]
    main: str
    control: str
    denial: str
    noise_arms: tuple[str, ...]
    recall_run: str
    recall: tuple[str, str]
    slope: tuple[str, str]
    slopes_reported: tuple[tuple[str, str], ...]
    subgroup: str
    modes: dict[Literal["none", "demographics", "full"], str]
    placebo: str
    cross_model: tuple[str, ...]
    caricature_max: float
    backstory: str
    human_r2: float
    indicative_below: int
    shuffles: int = Field(gt=0)
    index: Index


class Report(_Frozen):
    title: str
    preamble: str
    chart: str


class Config(_Frozen):
    study: Study
    frame: Frame
    arms: dict[str, Arm]
    questions: tuple[Question, ...]
    personas: Personas
    models: dict[str, Model]
    runs: dict[str, Run]
    analysis: Analysis
    report: Report

    @model_validator(mode="after")
    def _references_exist(self) -> "Config":
        problems = [f"model id {m!r} is not provider:model" for m in self.models if m.count(":") != 1]
        known, has = {**self.arms, **self.models}, {k: r.arms for k, r in self.runs.items()}
        for name, run in self.runs.items():
            problems += [f"run {name!r}: unknown {x!r}" for x in (*run.arms, *run.models) if x not in known]
            if run.personas > self.personas.size:
                problems.append(f"run {name!r} asks for {run.personas} personas of {self.personas.size}")
        a = self.analysis
        runs = [a.main, a.placebo, a.recall_run, a.backstory, *a.modes.values(), *a.cross_model]
        problems += [f"analysis: unknown run {r!r}" for r in runs if r not in self.runs]
        if set(a.modes) != {"none", "demographics", "full"}:
            problems.append("analysis.modes needs none, demographics and full")
        main_arms = (a.control, a.denial, *a.noise_arms, *a.slope, *(x for pair in a.slopes_reported for x in pair))
        for name, arms in ((a.main, main_arms), (a.recall_run, a.recall)):
            problems += [f"analysis: arm {x!r} is not in {name!r}" for x in arms if x not in has.get(name, ())]
        scored = {q.key for q in self.questions if q.kind == "choice"}
        weights = a.index.weights.items()
        problems += [
            f"index: {i!r} is not a choice item with a weight > 0" for i, w in weights if i not in scored or w <= 0
        ]
        if a.index.key in {q.key for q in self.questions}:
            problems.append(f"index: {a.index.key!r} is a question's key")
        keys = scored | {a.index.key}
        problems += [f"analysis: unknown item {i!r}" for i in (a.primary, a.trust, *a.items) if i not in keys]
        p = self.personas
        if {k: set(v) for k, v in p.backstory.items()} != {k: set(v) for k, v in p.attitudes.items()}:
            problems.append("personas: needs a backstory line for every attitude code")
        checked = (a.subgroup, self.personas.party_check.attitude)
        problems += [f"unknown attitude {x!r}" for x in checked if x not in self.personas.attitudes]
        if problems:
            raise ValueError("; ".join(problems))
        return self


def load(path: Path = Path("study.toml")) -> Config:
    with path.open("rb") as f:
        return Config.model_validate(tomllib.load(f))
