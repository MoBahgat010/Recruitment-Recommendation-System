from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    id: str
    fullName: str
    headline: str = ""
    location: str = ""
    yearsOfExperience: float = 0.0
    skills: tuple[str, ...] = ()
    availability: str = ""
    updatedAt: str = ""
    status: str = ""
    score: float | None = None
    summary: str = ""
    experience: tuple[Mapping[str, Any], ...] = ()
    projects: tuple[Mapping[str, Any], ...] = ()
    notes: tuple[Mapping[str, Any], ...] = ()
    languages: tuple[str, ...] = ()
    education: str = ""
    links: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True)
class JobRequirements:
    mustHaveSkills: tuple[str, ...] = ()
    niceToHaveSkills: tuple[str, ...] = ()
    minYears: float = 0.0
    location: str = ""


@dataclass(frozen=True, slots=True)
class JobRecord:
    id: str
    title: str
    description: str = ""
    requirements: JobRequirements = field(default_factory=JobRequirements)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing input file: {path}") from exc


def _as_tuple_of_strings(values: Any) -> tuple[str, ...]:
    if not isinstance(values, list):
        return ()
    return tuple(str(value).strip() for value in values if str(value).strip())


def _as_tuple_of_mappings(values: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(values, list):
        return ()
    result: list[Mapping[str, Any]] = []
    for value in values:
        if isinstance(value, Mapping):
            result.append(dict(value))
    return tuple(result)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_candidates(path: str | Path) -> list[CandidateRecord]:
    payload = _read_json(Path(path))
    if not isinstance(payload, list):
        raise ValueError("candidates.json must contain a JSON array")

    candidates: list[CandidateRecord] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            warnings.warn(f"Skipping malformed candidate entry at index {index}")
            continue
        candidate_id = str(item.get("id", "")).strip()
        full_name = str(item.get("fullName", "")).strip()
        if not candidate_id or not full_name:
            warnings.warn(f"Skipping candidate entry at index {index} because id/fullName is missing")
            continue

        score_value = item.get("score")
        candidates.append(
            CandidateRecord(
                id=candidate_id,
                fullName=full_name,
                headline=str(item.get("headline", "") or "").strip(),
                location=str(item.get("location", "") or "").strip(),
                yearsOfExperience=_to_float(item.get("yearsOfExperience", 0.0)),
                skills=_as_tuple_of_strings(item.get("skills")),
                availability=str(item.get("availability", "") or "").strip(),
                updatedAt=str(item.get("updatedAt", "") or "").strip(),
                status=str(item.get("status", "") or "").strip(),
                score=_to_float(score_value) if score_value is not None else None,
                summary=str(item.get("summary", "") or "").strip(),
                experience=_as_tuple_of_mappings(item.get("experience")),
                projects=_as_tuple_of_mappings(item.get("projects")),
                notes=_as_tuple_of_mappings(item.get("notes")),
                languages=_as_tuple_of_strings(item.get("languages")),
                education=str(item.get("education", "") or "").strip(),
                links=dict(item.get("links", {})) if isinstance(item.get("links", {}), Mapping) else {},
                raw=dict(item),
            )
        )
    return candidates


def load_jobs(path: str | Path) -> list[JobRecord]:
    payload = _read_json(Path(path))
    if not isinstance(payload, list):
        raise ValueError("jobs.json must contain a JSON array")

    jobs: list[JobRecord] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            warnings.warn(f"Skipping malformed job entry at index {index}")
            continue
        job_id = str(item.get("id", "")).strip()
        title = str(item.get("title", "")).strip()
        if not job_id or not title:
            warnings.warn(f"Skipping job entry at index {index} because id/title is missing")
            continue

        requirements = item.get("requirements", {})
        requirements_mapping = requirements if isinstance(requirements, Mapping) else {}
        jobs.append(
            JobRecord(
                id=job_id,
                title=title,
                description=str(item.get("description", "") or "").strip(),
                requirements=JobRequirements(
                    mustHaveSkills=_as_tuple_of_strings(requirements_mapping.get("mustHaveSkills")),
                    niceToHaveSkills=_as_tuple_of_strings(requirements_mapping.get("niceToHaveSkills")),
                    minYears=_to_float(requirements_mapping.get("minYears", 0.0)),
                    location=str(requirements_mapping.get("location", "") or "").strip(),
                ),
                raw=dict(item),
            )
        )
    return jobs


def index_by_id(records: list[Any]) -> dict[str, Any]:
    return {record.id: record for record in records}
