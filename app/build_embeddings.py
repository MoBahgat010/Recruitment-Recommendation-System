from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from app.matching import EmbeddingBackend, _build_candidate_text, _build_job_text
from app.data import load_candidates, load_jobs

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and save embeddings for candidates and jobs.")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz file path to write embeddings")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    candidates = load_candidates(project_root / "candidates.json")
    jobs = load_jobs(project_root / "jobs.json")

    texts_candidates = [(_build_candidate_text(c), c.id) for c in candidates]
    texts_jobs = [(_build_job_text(j), j.id) for j in jobs]

    backend = EmbeddingBackend(model_name="BAAI/bge-small-en-v1.5")

    # Ensure model is loaded (downloads weights if necessary)
    backend._load()
    if not backend.available:
        print("Embedding model not available; building cache using heuristic encoder.")

    # Build candidate embeddings
    candidate_texts = [text for text, _ in texts_candidates]
    job_texts = [text for text, _ in texts_jobs]

    all_texts = list(dict.fromkeys(candidate_texts + job_texts))
    print("Computing embeddings for unique texts:", len(all_texts))
    embeddings = backend.encode(all_texts)

    # map back to candidates/jobs
    text_to_index = {text: idx for idx, text in enumerate(all_texts)}
    candidate_ids = [cid for _, cid in texts_candidates]
    candidate_indices = [text_to_index[text] for text in candidate_texts]
    candidate_vectors = embeddings[candidate_indices]

    job_ids = [jid for _, jid in texts_jobs]
    job_indices = [text_to_index[text] for text in job_texts]
    job_vectors = embeddings[job_indices]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        candidate_ids=np.array(candidate_ids, dtype=object),
        candidate_texts=np.array(candidate_texts, dtype=object),
        candidate_vectors=np.array(candidate_vectors, dtype=np.float32),
        job_ids=np.array(job_ids, dtype=object),
        job_texts=np.array(job_texts, dtype=object),
        job_vectors=np.array(job_vectors, dtype=np.float32),
        texts=np.array(all_texts, dtype=object),
        vectors=np.array(embeddings, dtype=np.float32),
    )

    print("Saved embeddings to %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
