"""
CLI entry point for the Valorant Match Prediction System.

Usage examples:
  python run_pipeline.py init                          # bootstrap with VCT history
  python run_pipeline.py ingest --pages 10             # ingest last 10 pages
  python run_pipeline.py ingest --event vct_2024_champions_london
  python run_pipeline.py elo                           # recompute Elo
  python run_pipeline.py features                      # rebuild feature matrix
  python run_pipeline.py train                         # train / retrain models
  python run_pipeline.py evaluate                      # evaluate on holdout set
  python run_pipeline.py predict "Team A" "Team B"     # single match prediction
  python run_pipeline.py predict-upcoming              # predict all upcoming VLR matches
  python run_pipeline.py stats-refresh                 # rebuild player/map/round stats from cached matches
  python run_pipeline.py discover-willminder          # save the indexed willminder post catalog
  python run_pipeline.py update                        # ingest + elo + features (no retrain)
  python run_pipeline.py full                          # ingest + elo + features + retrain + predict
  python run_pipeline.py leaderboard                   # show current Elo rankings
  python run_pipeline.py audit                         # scraper/data completeness audit
"""
import argparse
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.ml_dependencies import (  # noqa: E402
    MLDependencyError,
    ensure_entrypoint_runtime_environment,
    ensure_ml_dependencies_ready,
)


ensure_entrypoint_runtime_environment()


def _require_ml_dependencies() -> None:
    try:
        ensure_ml_dependencies_ready()
    except MLDependencyError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc


def cmd_init(args):
    from src.pipeline import ingest_vct_history
    seasons = args.seasons if args.seasons else None
    ingest_vct_history(seasons=seasons)


def cmd_ingest(args):
    from src.ingest import Ingestor
    ing = Ingestor()
    if args.event:
        import config
        eid = config.VCT_EVENT_IDS.get(args.event, args.event)
        ing.ingest_event(eid)
    elif args.match_id:
        ing.ingest_match(args.match_id)
    else:
        ing.ingest_recent_pages(n=args.pages)


def cmd_elo(args):
    from src.elo import compute_overall_elo, compute_map_elo
    compute_overall_elo()
    compute_map_elo()


def cmd_features(args):
    from src.features import build_feature_matrix
    build_feature_matrix(save=True)


def cmd_train(args):
    _require_ml_dependencies()
    from src.train import train_all
    train_all()


def cmd_evaluate(args):
    _require_ml_dependencies()
    from src.evaluate import evaluate_model, feature_importance, calibration_analysis
    evaluate_model()
    feature_importance(top_n=15)
    calibration_analysis()


def cmd_predict(args):
    _require_ml_dependencies()
    from src.predict import predict_match
    predict_match(args.team_a, args.team_b,
                  stage=args.stage, bo_type=args.bo, verbose=True)


def cmd_predict_upcoming(args):
    _require_ml_dependencies()
    from src.predict import predict_from_vlr_upcoming
    pages = None if args.pages == 0 else args.pages
    df = predict_from_vlr_upcoming(pages=pages, bust_cache=not args.use_cache)
    if not df.empty:
        import config
        out = Path(config.DATA_CLEAN) / "predictions_latest.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nSaved → {out}")


def cmd_stats_refresh(args):
    from src.ingest import Ingestor
    ing = Ingestor()
    ing.refresh_completed_stats(limit=args.limit)


def cmd_discover_willminder(args):
    from src.willminder_discovery import save_willminder_catalog, summarize_catalog_lines
    catalog = save_willminder_catalog()
    for line in summarize_catalog_lines(catalog):
        print(line)


def cmd_update(args):
    from src.pipeline import run_full_pipeline
    run_full_pipeline(recent_pages=args.pages, retrain=False, predict_upcoming_matches=False)


def cmd_full(args):
    _require_ml_dependencies()
    from src.pipeline import run_full_pipeline
    run_full_pipeline(recent_pages=args.pages, retrain=True, predict_upcoming_matches=True)


def cmd_leaderboard(args):
    from src.elo import get_current_elo
    df = get_current_elo("overall")
    if df.empty:
        print("No Elo data. Run `python run_pipeline.py elo` first.")
        return
    df["rank"] = range(1, len(df) + 1)
    print("\n  VALORANT TEAM ELO LEADERBOARD")
    print("  " + "─" * 40)
    for _, row in df.head(args.top).iterrows():
        bar = "█" * int((row["elo"] - 1200) / 30)
        print(f"  #{row['rank']:>3}  {row['team_name']:<25} {row['elo']:>7.1f}  {bar}")
    print()


def cmd_audit(args):
    from src.scrape_audit import PIPELINE_AUDIT_PATH, save_pipeline_audit_report, summarize_pipeline_audit_lines
    report = save_pipeline_audit_report()
    for line in summarize_pipeline_audit_lines(report):
        print(line)
    print(f"[audit] Report saved to {PIPELINE_AUDIT_PATH}")


# ── argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Valorant Match Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # init
    s = sub.add_parser("init", help="Bootstrap DB with historical VCT data")
    s.add_argument("--seasons", nargs="*",
                   help="Keys from config.VCT_EVENT_IDS (default: all)")

    # ingest
    s = sub.add_parser("ingest", help="Ingest match data")
    s.add_argument("--event",    help="VCT event key or raw event_id")
    s.add_argument("--match-id", help="Single VLR match id")
    s.add_argument("--pages", type=int, default=5,
                   help="Number of completed-match listing pages to scrape (default 5)")

    # elo
    sub.add_parser("elo", help="Recompute Elo ratings")

    # features
    sub.add_parser("features", help="Rebuild feature matrix")

    # train
    sub.add_parser("train", help="Train / retrain models")

    # evaluate
    sub.add_parser("evaluate", help="Evaluate model on holdout set")

    # predict
    s = sub.add_parser("predict", help="Predict a single match")
    s.add_argument("team_a")
    s.add_argument("team_b")
    s.add_argument("--stage", default="group")
    s.add_argument("--bo",    type=int, default=3, dest="bo")

    # predict-upcoming
    s = sub.add_parser("predict-upcoming", help="Predict upcoming VLR matches")
    s.add_argument(
        "--pages",
        type=int,
        default=0,
        help="Schedule pages to scrape (0 = auto-discover all visible schedule pages)",
    )
    s.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse cached HTML instead of forcing a fresh schedule fetch",
    )

    # stats-refresh
    s = sub.add_parser("stats-refresh", help="Rebuild player/map/round stats from cached matches")
    s.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on how many completed matches to refresh",
    )

    # discover-willminder
    sub.add_parser("discover-willminder", help="Save indexed/public willminder stat-post catalog")

    # update
    s = sub.add_parser("update", help="Ingest + Elo + features (no retrain)")
    s.add_argument("--pages", type=int, default=5)

    # full
    s = sub.add_parser("full", help="Full pipeline: ingest + elo + features + train + predict")
    s.add_argument("--pages", type=int, default=5)

    # leaderboard
    s = sub.add_parser("leaderboard", help="Show Elo leaderboard")
    s.add_argument("--top", type=int, default=20)

    # audit
    sub.add_parser("audit", help="Generate scraper/data completeness audit")

    return p


COMMAND_MAP = {
    "init":             cmd_init,
    "ingest":           cmd_ingest,
    "elo":              cmd_elo,
    "features":         cmd_features,
    "train":            cmd_train,
    "evaluate":         cmd_evaluate,
    "predict":          cmd_predict,
    "predict-upcoming": cmd_predict_upcoming,
    "stats-refresh":    cmd_stats_refresh,
    "discover-willminder": cmd_discover_willminder,
    "update":           cmd_update,
    "full":             cmd_full,
    "leaderboard":      cmd_leaderboard,
    "audit":            cmd_audit,
}


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    COMMAND_MAP[args.command](args)
