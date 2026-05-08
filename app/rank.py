from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.matching import dump_json, load_matcher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank candidates for a job.")
    parser.add_argument("--job-id", required=True, help="Job identifier, for example j-001")
    parser.add_argument("--top-k", type=int, default=10, help="Number of candidates to return")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for the JSON result")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    matcher = load_matcher(candidates_path=project_root / "candidates.json", jobs_path=project_root / "jobs.json")

    try:
        payload = matcher.rank_job(args.job_id, top_k=args.top_k)
    except KeyError as exc:
        parser.error(str(exc))
        return 2

    text = dump_json(payload, out_path=args.out)
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
