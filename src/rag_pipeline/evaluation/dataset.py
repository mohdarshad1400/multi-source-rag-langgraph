"""Evaluation cases, stored as JSON Lines (one case per line) so they diff cleanly in git."""

import json
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError


class EvalCase(BaseModel):
    id: str
    question: str
    # False for questions the documents cannot answer; the right result is a refusal.
    answerable: bool = True
    expected_collection: str | None = None
    # File names (not full paths) of documents that contain the answer.
    expected_sources: list[str] = Field(default_factory=list)
    # Words or phrases a correct answer must contain, e.g. "24 days".
    must_include: list[str] = Field(default_factory=list)


class DatasetError(ValueError):
    pass


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            case = EvalCase(**json.loads(line))
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise DatasetError(f"{path}:{line_no}: invalid case: {exc}") from exc
        if case.id in seen:
            raise DatasetError(f"{path}:{line_no}: duplicate case id '{case.id}'")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise DatasetError(f"{path}: no cases found")
    return cases
