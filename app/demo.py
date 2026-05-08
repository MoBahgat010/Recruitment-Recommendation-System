from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.matching import dump_json, load_matcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the matcher for all jobs and save one JSON file per job.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory where JSON outputs will be written")
    parser.add_argument("--top-k", type=int, default=10, help="Number of candidates to keep per job")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    matcher = load_matcher(candidates_path=project_root / "candidates.json", jobs_path=project_root / "jobs.json")

    jobs = matcher.jobs
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for job in jobs:
        payload = matcher.rank_job(job.id, top_k=args.top_k)
        out_path = args.out_dir / f"{job.id}.json"
        dump_json(payload, out_path=out_path)
        results.append({"jobId": job.id, "outPath": str(out_path), "topK": args.top_k})

    payload = {
        "jobs": results,
        "meta": {
            "approach": "option-b-hybrid-v1",
            "generatedAt": matcher.rank_job(jobs[0].id, top_k=1)["meta"]["generatedAt"] if jobs else None,
        },
    }
    text = dump_json(payload)
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
