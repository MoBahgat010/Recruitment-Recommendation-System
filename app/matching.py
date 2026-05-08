from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from app.data import CandidateRecord, JobRecord, index_by_id, load_candidates, load_jobs
from app.skill_normalization import normalize_skill_list

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "outputs" / "embeddings.npz"

_STOPWORDS = {
    "and",
    "or",
    "the",
    "a",
    "an",
    "to",
    "for",
    "of",
    "in",
    "on",
    "with",
    "by",
    "you",
    "we",
    "will",
    "is",
    "are",
    "be",
    "as",
    "at",
    "from",
    "this",
    "that",
    "across",
    "into",
    "own",
    "strong",
    "experience",
    "role",
    "job",
    "candidate",
    "frontend",
    "engineer",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    text = value.lower().strip()
    text = text.replace("/", " ")
    text = re.sub(r"[^a-z0-9.+#-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(value: str | None) -> list[str]:
    text = _normalize_text(value)
    if not text:
        return []
    return [token for token in re.split(r"\s+", text) if token and token not in _STOPWORDS]


def _as_list_of_strings(values: Iterable[str] | None) -> list[str]:
    if not values:
        return []
    return [str(value) for value in values if str(value).strip()]


def _join_non_empty(parts: Iterable[str]) -> str:
    return " ".join(part.strip() for part in parts if str(part).strip())


def _sorted_unique_shared_items(primary: Sequence[str], secondary: Sequence[str]) -> list[str]:
    secondary_keys = {_normalize_text(item) for item in secondary}
    shared: list[str] = []
    seen: set[str] = set()
    for item in primary:
        key = _normalize_text(item)
        if not key or key not in secondary_keys or key in seen:
            continue
        seen.add(key)
        shared.append(item)
    return shared


def _parse_updated_at(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _location_match(candidate_location: str, job_location: str) -> bool:
    if not candidate_location or not job_location:
        return False
    candidate_norm = _normalize_text(candidate_location)
    job_norm = _normalize_text(job_location)
    return job_norm in candidate_norm or candidate_norm in job_norm


def _build_candidate_text(candidate: CandidateRecord) -> str:
    project_texts: list[str] = []
    for project in candidate.projects:
        if not isinstance(project, Mapping):
            continue
        tech_text = ""
        tech_values = project.get("tech")
        if isinstance(tech_values, list):
            tech_text = " ".join(str(item) for item in tech_values if str(item).strip())
        project_texts.extend(
            [
                str(project.get("name", "") or ""),
                str(project.get("description", "") or ""),
                tech_text,
            ]
        )

    experience_texts: list[str] = []
    for experience in candidate.experience:
        if not isinstance(experience, Mapping):
            continue
        highlight_text = ""
        highlight_values = experience.get("highlights")
        if isinstance(highlight_values, list):
            highlight_text = " ".join(str(item) for item in highlight_values if str(item).strip())
        experience_texts.extend(
            [
                str(experience.get("company", "") or ""),
                str(experience.get("title", "") or ""),
                highlight_text,
            ]
        )

    note_texts = [str(note.get("text", "") or "") for note in candidate.notes if isinstance(note, Mapping)]

    return _join_non_empty(
        [
            candidate.fullName,
            candidate.headline,
            candidate.summary,
            candidate.location,
            candidate.education,
            " ".join(normalize_skill_list(candidate.skills)),
            " ".join(candidate.languages),
            " ".join(project_texts),
            " ".join(experience_texts),
            " ".join(note_texts),
        ]
    )


def _build_job_text(job: JobRecord) -> str:
    return _join_non_empty(
        [
            job.title,
            job.description,
            " ".join(job.requirements.mustHaveSkills),
            " ".join(job.requirements.niceToHaveSkills),
            job.requirements.location,
        ]
    )


def _bm25_scores(query_tokens: Sequence[str], documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    if not documents:
        return []
    doc_frequencies = Counter()
    for document in documents:
        for token in set(document):
            doc_frequencies[token] += 1
    doc_count = len(documents)
    average_document_length = sum(len(document) for document in documents) / max(doc_count, 1)
    scores: list[float] = []
    for document in documents:
        term_counts = Counter(document)
        document_length = len(document)
        score = 0.0
        normalizer = k1 * (1 - b + b * document_length / max(average_document_length, 1.0))
        for token in query_tokens:
            if token not in term_counts:
                continue
            document_frequency = doc_frequencies.get(token, 0)
            idf = math.log(1.0 + (doc_count - document_frequency + 0.5) / (document_frequency + 0.5))
            term_frequency = term_counts[token]
            score += idf * (term_frequency * (k1 + 1.0)) / (term_frequency + normalizer)
        scores.append(score)
    return scores


def _min_max_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def _clip_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    candidateId: str
    score: float
    matchedSkills: list[str]
    missingMustHaveSkills: list[str]
    missingNiceToHaveSkills: list[str]
    reasons: list[dict[str, Any]]
    summary: str
    insights: dict[str, Any]
    candidateName: str


class EmbeddingBackend:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._model = None
        self._available = False
        self._load_attempted = False
        self._cache: dict[str, np.ndarray] = {}
        self._cache_file: Path | None = None

    @property
    def available(self) -> bool:
        return self._available

    def load(self) -> bool:
        self._load()
        return self._available

    def load_cache(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        try:
            data = np.load(path, allow_pickle=True)
            texts = list(data["texts"].tolist())
            vectors = data["vectors"]
            for text, vec in zip(texts, vectors):
                self._cache[text] = vec.astype(np.float32)
            self._cache_file = path
            return True
        except Exception as exc:
            print("Failed to load embedding cache %s: %s", path, exc)
            return False

    def save_cache(self, path: str | Path) -> None:
        path = Path(path)
        texts = list(self._cache.keys())
        if texts:
            vectors = np.stack([self._cache[t] for t in texts], axis=0)
        else:
            vectors = np.zeros((0, 1), dtype=np.float32)
        np.savez_compressed(path, texts=np.array(texts, dtype=object), vectors=vectors)
        self._cache_file = path

    @property
    def cached_count(self) -> int:
        return len(self._cache)

    def _load(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            self._model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)

            self._model.eval()
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(self._device)
            self._torch = torch
            self._available = True
        except Exception as exc:
            print("Embedding model %s could not be loaded: %s", self.model_name, exc)
            self._available = False

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        # If all texts are already cached, avoid attempting to load the model.
        missing_texts = [text for text in texts if text not in self._cache]
        if missing_texts:
            self._load()
            if not self._available:
                embeddings = self._heuristic_encode(missing_texts)
            else:
                embeddings = self._encode_uncached(missing_texts)
            for text, embedding in zip(missing_texts, embeddings):
                self._cache[text] = embedding
        return np.stack([self._cache[text] for text in texts], axis=0)

    def _encode_uncached(self, texts: Sequence[str]) -> np.ndarray:
        assert self._tokenizer is not None and self._model is not None
        assert hasattr(self, "_torch")
        torch = self._torch
        encoded = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(self._device) for key, value in encoded.items()}
        with torch.no_grad():
            output = self._model(**encoded)
            token_embeddings = output.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1)
            summed = (token_embeddings * attention_mask).sum(dim=1)
            counts = attention_mask.sum(dim=1).clamp(min=1)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.detach().cpu().numpy().astype(np.float32)

    def _heuristic_encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        dimension = 256
        for text in texts:
            tokens = _tokenize(text)
            if not tokens:
                vectors.append(np.zeros(dimension, dtype=np.float32))
                continue
            vector = np.zeros(dimension, dtype=np.float32)
            for token in tokens:
                vector[hash(token) % dimension] += 1.0
            vector = vector / max(np.linalg.norm(vector), 1e-9)
            vectors.append(vector)
        return np.stack(vectors, axis=0)


class CandidateMatcher:
    def __init__(
        self,
        candidates: Sequence[CandidateRecord],
        jobs: Sequence[JobRecord],
    ) -> None:
        self.candidates = list(candidates)
        self.jobs = list(jobs)
        self.candidate_index = index_by_id(self.candidates)
        self.job_index = index_by_id(self.jobs)
        self.embedding_backend = EmbeddingBackend(model_name=DEFAULT_EMBEDDING_MODEL)
        if DEFAULT_EMBEDDINGS_PATH.exists():
            self.embedding_backend.load_cache(DEFAULT_EMBEDDINGS_PATH)

    def rank_job(self, job_id: str, top_k: int = 10, include_insights: bool = True) -> dict[str, Any]:
        job = self.job_index.get(job_id)
        if job is None:
            raise KeyError(f"Unknown jobId: {job_id}")

        scores = self._score_job(job, include_insights=include_insights)
        top_candidates = sorted(
            scores,
            key=lambda item: (
                -item.score,
                -item.reasons[0].get("value", 0.0) if item.reasons else 0.0,
                -item.reasons[2].get("value", 0.0) if len(item.reasons) > 2 else 0.0,
                -_parse_updated_at(self.candidate_index[item.candidateId].updatedAt),
                item.candidateName.lower(),
                item.candidateId,
            ),
        )[: max(top_k, 0)]

        return {
            "jobId": job.id,
            "topK": max(top_k, 0),
            "results": [self._result_to_payload(job, candidate, include_insights=include_insights) for candidate in top_candidates],
            "meta": {
                "approach": "option-b-hybrid-v1",
                "generatedAt": _now_iso(),
            },
        }

    def explain(self, job_id: str, candidate_id: str, include_insights: bool = True) -> dict[str, Any]:
        job = self.job_index.get(job_id)
        if job is None:
            raise KeyError(f"Unknown jobId: {job_id}")
        candidate = self.candidate_index.get(candidate_id)
        if candidate is None:
            raise KeyError(f"Unknown candidateId: {candidate_id}")

        scored = self._score_single(job, candidate, include_insights=include_insights)
        result = self._result_payload(job, candidate, scored, include_insights=include_insights)
        result.update(
            {
                "jobId": job.id,
                "candidateId": candidate.id,
                "meta": {
                    "approach": "option-b-hybrid-v1",
                    "generatedAt": _now_iso(),
                },
            }
        )
        return result

    def _score_job(self, job: JobRecord, include_insights: bool = True) -> list[ScoredCandidate]:
        job_text = _build_job_text(job)
        job_tokens = _tokenize(job_text)
        candidate_texts = [_build_candidate_text(candidate) for candidate in self.candidates]
        candidate_tokens = [_tokenize(text) for text in candidate_texts]
        bm25_scores = _min_max_normalize(_bm25_scores(job_tokens, candidate_tokens))

        if self.embedding_backend.load():
            job_embedding = self.embedding_backend.encode([job_text])[0]
            candidate_embeddings = self.embedding_backend.encode(candidate_texts)
            dense_scores = [_clip_score(float(np.dot(candidate_embedding, job_embedding))) for candidate_embedding in candidate_embeddings]
        else:
            dense_scores = self._heuristic_dense_scores(job_tokens, candidate_tokens)

        scored_candidates: list[ScoredCandidate] = []
        for index, candidate in enumerate(self.candidates):
            preview = self._build_scored_candidate(
                job=job,
                candidate=candidate,
                dense_similarity=dense_scores[index] if index < len(dense_scores) else 0.0,
                sparse_similarity=bm25_scores[index] if index < len(bm25_scores) else 0.0,
                include_insights=include_insights,
            )
            scored_candidates.append(preview)
        return scored_candidates

    def _heuristic_dense_scores(self, job_tokens: Sequence[str], candidate_tokens: Sequence[Sequence[str]]) -> list[float]:
        job_set = set(job_tokens)
        scores: list[float] = []
        for tokens in candidate_tokens:
            candidate_set = set(tokens)
            union = len(job_set | candidate_set) or 1
            scores.append(len(job_set & candidate_set) / union)
        return scores

    def _score_single(self, job: JobRecord, candidate: CandidateRecord, include_insights: bool = True) -> ScoredCandidate:
        return self._build_scored_candidate(
            job=job,
            candidate=candidate,
            dense_similarity=self._semantic_similarity(job, candidate),
            sparse_similarity=self._lexical_similarity(job, candidate),
            include_insights=include_insights,
        )

    def _semantic_similarity(self, job: JobRecord, candidate: CandidateRecord) -> float:
        if self.embedding_backend.load():
            embeddings = self.embedding_backend.encode([_build_job_text(job), _build_candidate_text(candidate)])
            if embeddings.shape[0] == 2:
                return _clip_score(float(np.dot(embeddings[0], embeddings[1])))
        job_tokens = set(_tokenize(_build_job_text(job)))
        candidate_tokens = set(_tokenize(_build_candidate_text(candidate)))
        union = len(job_tokens | candidate_tokens) or 1
        return len(job_tokens & candidate_tokens) / union

    def _lexical_similarity(self, job: JobRecord, candidate: CandidateRecord) -> float:
        raw_score = _bm25_scores(_tokenize(_build_job_text(job)), [_tokenize(_build_candidate_text(candidate))])
        if not raw_score:
            return 0.0
        return _clip_score(raw_score[0] / (raw_score[0] + 1.0))

    def _build_scored_candidate(
        self,
        *,
        job: JobRecord,
        candidate: CandidateRecord,
        dense_similarity: float,
        sparse_similarity: float,
        include_insights: bool,
    ) -> ScoredCandidate:
        candidate_skills = normalize_skill_list(candidate.skills)
        job_must = normalize_skill_list(job.requirements.mustHaveSkills)
        job_nice = normalize_skill_list(job.requirements.niceToHaveSkills)

        candidate_skill_lookup = {_normalize_text(skill): skill for skill in candidate_skills}
        matched_must = [skill for skill in job_must if _normalize_text(skill) in candidate_skill_lookup]
        matched_nice = [skill for skill in job_nice if _normalize_text(skill) in candidate_skill_lookup]
        missing_must = [skill for skill in job_must if skill not in matched_must]
        missing_nice = [skill for skill in job_nice if skill not in matched_nice]

        must_ratio = len(matched_must) / max(len(job_must), 1)
        nice_ratio = len(matched_nice) / max(len(job_nice), 1) if job_nice else 1.0
        skill_signal = 0.75 * must_ratio + 0.25 * nice_ratio

        if job.requirements.minYears > 0:
            if candidate.yearsOfExperience >= job.requirements.minYears:
                experience_fit = min(1.0, 0.85 + 0.15 * min((candidate.yearsOfExperience - job.requirements.minYears) / max(job.requirements.minYears, 1.0), 1.0))
            else:
                experience_fit = max(0.0, (candidate.yearsOfExperience / max(job.requirements.minYears, 1.0)) * 0.6)
        else:
            experience_fit = 1.0

        location_fit = 1.0 if _location_match(candidate.location, job.requirements.location) else 0.0

        base_score = (
            0.30 * dense_similarity
            + 0.16 * sparse_similarity
            + 0.30 * skill_signal
            + 0.16 * experience_fit
            + 0.08 * location_fit
        )
        score = round(_clip_score(base_score * (0.25 + 0.75 * must_ratio)), 4)

        shared_terms = _sorted_unique_shared_items(
            _as_list_of_strings(job_must + job_nice),
            _as_list_of_strings(candidate_skills),
        )
        evidence_terms = shared_terms[:5] or _sorted_unique_shared_items(
            _as_list_of_strings(_tokenize(job.description) + _tokenize(job.title)),
            _as_list_of_strings(_tokenize(_build_candidate_text(candidate))),
        )[:5]

        reasons = [
            {
                "type": "must_have_match",
                "evidence": ", ".join(matched_must) if matched_must else "none",
                "weight": 0.30,
                "value": round(must_ratio, 4),
            },
            {
                "type": "nice_to_have_match",
                "evidence": ", ".join(matched_nice) if matched_nice else "none",
                "weight": 0.10,
                "value": round(nice_ratio, 4),
            },
            {
                "type": "experience_fit",
                "evidence": f"{candidate.yearsOfExperience:g} years vs min {job.requirements.minYears:g}",
                "weight": 0.16,
                "value": round(experience_fit, 4),
            },
            {
                "type": "semantic_similarity",
                "evidence": ", ".join(evidence_terms) if evidence_terms else candidate.headline or candidate.summary or "profile text overlap",
                "weight": 0.24,
                "value": round(dense_similarity, 4),
            },
            {
                "type": "lexical_overlap",
                "evidence": ", ".join(evidence_terms) if evidence_terms else "BM25 lexical overlap",
                "weight": 0.12,
                "value": round(sparse_similarity, 4),
            },
            {
                "type": "location_fit",
                "evidence": job.requirements.location if location_fit else "no location match",
                "weight": 0.08,
                "value": round(location_fit, 4),
            },
        ]

        matched_skills = matched_must + [skill for skill in matched_nice if skill not in matched_must]
        temp_scored = ScoredCandidate(
            candidateId=candidate.id,
            score=score,
            matchedSkills=matched_skills,
            missingMustHaveSkills=missing_must,
            missingNiceToHaveSkills=missing_nice,
            reasons=reasons,
            summary="",
            insights={},
            candidateName=candidate.fullName,
        )
        insights = self._fallback_insights(candidate, job, temp_scored) if include_insights else {}
        return ScoredCandidate(
            candidateId=candidate.id,
            score=score,
            matchedSkills=matched_skills,
            missingMustHaveSkills=missing_must,
            missingNiceToHaveSkills=missing_nice,
            reasons=reasons,
            summary=str(insights.get("summary", "")).strip(),
            insights=insights,
            candidateName=candidate.fullName,
        )

    def _fallback_insights(self, candidate: CandidateRecord, job: JobRecord, scored: ScoredCandidate) -> dict[str, Any]:
        strengths = []
        if scored.matchedSkills:
            strengths.append(f"Matches {', '.join(scored.matchedSkills[:4])} against the role requirements.")
        if candidate.headline:
            strengths.append(f"Headline supports the role focus: {candidate.headline}.")
        if candidate.summary:
            strengths.append(candidate.summary)

        gaps = []
        if scored.missingMustHaveSkills:
            gaps.append(f"Missing must-have skills: {', '.join(scored.missingMustHaveSkills)}.")
        if scored.missingNiceToHaveSkills:
            gaps.append(f"Missing nice-to-have skills: {', '.join(scored.missingNiceToHaveSkills[:4])}.")
        if job.requirements.minYears and candidate.yearsOfExperience < job.requirements.minYears:
            gaps.append(
                f"Experience is below the target by {job.requirements.minYears - candidate.yearsOfExperience:.1f} years."
            )

        next_steps = []
        if scored.missingMustHaveSkills:
            next_steps.append(f"Add evidence for {scored.missingMustHaveSkills[0]} in the profile or a recent project.")
        if scored.missingNiceToHaveSkills:
            next_steps.append(f"Highlight any real work using {scored.missingNiceToHaveSkills[0]} or a closely related tool.")
        if not next_steps:
            next_steps.append("Tighten the summary with one concrete recent delivery and the outcome.")

        summary = f"{candidate.fullName} is a {scored.score:.2f} fit for {job.title}; strongest where the existing profile overlaps with the role."
        return {
            "strengths": strengths[:5],
            "skillGaps": gaps[:5],
            "nextSteps": next_steps[:5],
            "summary": summary,
        }

    def _result_to_payload(self, job: JobRecord, candidate: ScoredCandidate, include_insights: bool = True) -> dict[str, Any]:
        candidate_record = self.candidate_index[candidate.candidateId]
        return self._result_payload(job, candidate_record, candidate, include_insights=include_insights)

    def _result_payload(self, job: JobRecord, candidate: CandidateRecord, scored: ScoredCandidate, include_insights: bool = True) -> dict[str, Any]:
        insights = scored.insights if include_insights else {}
        if include_insights and not insights:
            insights = self._fallback_insights(candidate, job, scored)
        return {
            "candidateId": scored.candidateId,
            "score": scored.score,
            "matchedSkills": scored.matchedSkills,
            "missingMustHaveSkills": scored.missingMustHaveSkills,
            "missingNiceToHaveSkills": scored.missingNiceToHaveSkills,
            "reasons": scored.reasons,
            "summary": scored.summary,
            "insights": insights,
        }


def load_matcher(
    *,
    candidates_path: str | Path,
    jobs_path: str | Path,
) -> CandidateMatcher:
    return CandidateMatcher(load_candidates(candidates_path), load_jobs(jobs_path))


def dump_json(payload: Mapping[str, Any], *, out_path: str | Path | None = None) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    return text
