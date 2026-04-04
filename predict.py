#!/usr/bin/env python3
"""
Prediction CLI with an explicit XGBoost/OpenMP dependency check.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.ml_dependencies import (  # noqa: E402
    MLDependencyError,
    ensure_entrypoint_runtime_environment,
    ensure_ml_dependencies_ready,
)


ensure_entrypoint_runtime_environment()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict VALORANT matches with dependency safeguards.",
    )
    parser.add_argument("team_a", nargs="?")
    parser.add_argument("team_b", nargs="?")
    parser.add_argument("--stage", default="group")
    parser.add_argument("--bo", type=int, default=3, dest="bo")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    try:
        ensure_ml_dependencies_ready()
    except MLDependencyError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.team_a and args.team_b:
        from src.predict import predict_match

        predict_match(
            args.team_a,
            args.team_b,
            stage=args.stage,
            bo_type=args.bo,
            verbose=True,
        )
        return 0

    if args.team_a or args.team_b:
        print("Provide both teams for a single-match prediction, or no teams for upcoming matches.", file=sys.stderr)
        return 2

    from src.predict import predict_from_vlr_upcoming

    df = predict_from_vlr_upcoming()
    if df.empty:
        print("No upcoming matches were predicted.")
        return 0

    out_path = config.DATA_CLEAN / "predictions_latest.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
