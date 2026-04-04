"""
Prediction pipeline.

predict_match(team_a, team_b)          → win probability for team_a
predict_upcoming(matches_list)         → DataFrame of predictions
predict_from_vlr_upcoming()            → scrapes /matches and predicts upcoming
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

import config
from src.database import db_conn
from src.elo import get_current_elo, win_probability_from_elo
from src.features import _team_features, _load_matches, _load_elo_snapshots, _load_player_stats, _load_rosters, _encode_stage
from src.ingest import team_id_from_name
from src.ml_dependencies import ensure_ml_dependencies_ready
from src.train import load_model


# ── single-match prediction ───────────────────────────────────────────────────

def predict_match(
    team_a: str,
    team_b: str,
    stage: str = "group",
    bo_type: int = 3,
    use_model: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Returns a prediction dict:
      {
        team_a, team_b,
        team_a_win_prob,
        team_b_win_prob,
        model_used,
        elo_a, elo_b, elo_diff,
        key_features: {...},
      }
    """
    a_id = team_id_from_name(team_a)
    b_id = team_id_from_name(team_b)

    # ── Elo baseline ──────────────────────────────────────────────────────────
    elo_df = get_current_elo("overall")
    elo_map = dict(zip(elo_df["team_id"], elo_df["elo"]))
    elo_a = elo_map.get(a_id, config.ELO_INITIAL)
    elo_b = elo_map.get(b_id, config.ELO_INITIAL)
    elo_prob = win_probability_from_elo(elo_a, elo_b)

    result = {
        "team_a": team_a,
        "team_b": team_b,
        "model_used": "elo_baseline",
        "elo_a": round(elo_a, 1),
        "elo_b": round(elo_b, 1),
        "elo_diff": round(elo_a - elo_b, 1),
        "team_a_win_prob": round(elo_prob, 4),
        "team_b_win_prob": round(1 - elo_prob, 4),
        "key_features": {},
    }

    # ── ML model ─────────────────────────────────────────────────────────────
    if use_model:
        ensure_ml_dependencies_ready()
        try:
            bundle = load_model()
            feats  = _build_prediction_features(a_id, b_id, stage, bo_type, elo_a, elo_b)
            feat_arr = np.array([[feats.get(c, 0) for c in bundle["feature_cols"]]])
            feat_arr = np.nan_to_num(feat_arr, nan=0.0)  # teams with no history → neutral
            ml_prob = bundle["model"].predict_proba(feat_arr)[0][1]

            result["team_a_win_prob"] = round(float(ml_prob), 4)
            result["team_b_win_prob"] = round(1 - float(ml_prob), 4)
            result["model_used"] = bundle["model_name"]
            result["key_features"] = {
                "elo_diff":          round(elo_a - elo_b, 1),
                "win_rate_last_5_a": round(feats.get("win_rate_last_5_a", 0.5), 3),
                "win_rate_last_5_b": round(feats.get("win_rate_last_5_b", 0.5), 3),
                "avg_acs_a":         round(feats.get("avg_acs_a", 0), 1),
                "avg_acs_b":         round(feats.get("avg_acs_b", 0), 1),
                "stage_encoded":     feats.get("stage_encoded", 0),
            }
        except FileNotFoundError:
            pass  # fall back to Elo

    if verbose:
        _print_prediction(result)

    return result


def predict_upcoming(matches: list[dict], verbose: bool = True) -> pd.DataFrame:
    """
    matches: list of dicts with keys: team_a, team_b, [stage], [bo_type]
    Returns a DataFrame with one prediction row per match.
    """
    passthrough_keys = (
        "match_id",
        "match_url",
        "match_date",
        "match_time",
        "match_datetime",
        "match_eta",
        "date_label",
        "event",
        "event_raw",
        "event_series",
        "event_tier",
        "event_region",
        "event_status",
        "event_date_range",
        "event_start_date",
        "event_end_date",
        "event_url",
        "stage",
        "status",
        "schedule_page",
        "schedule_page_url",
    )
    rows = []
    for m in matches:
        pred = predict_match(
            m["team_a"], m["team_b"],
            stage=m.get("stage", "group"),
            bo_type=m.get("bo_type", 3),
            verbose=verbose,
        )
        for key in passthrough_keys:
            if key in m:
                pred[key] = m[key]
        rows.append(pred)
    return pd.DataFrame(rows)


def predict_from_vlr_upcoming(
    pages: int | None = None,
    bust_cache: bool = True,
) -> pd.DataFrame:
    """
    Scrapes upcoming matches on VLR.gg and predicts outcomes.
    """
    from src.scraper import VLRScraper
    scraper = VLRScraper()
    upcoming = scraper.get_upcoming_match_stubs(pages=pages, bust_cache=bust_cache)
    report = scraper.get_last_upcoming_report()

    if report:
        print(
            "[predict] Scrape coverage: "
            f"{report.get('matches_scraped', 0)} matches across "
            f"{report.get('unique_event_count', 0)} event(s)."
        )
        if report.get("fetch_source_counts"):
            print(f"[predict] Fetch sources: {report['fetch_source_counts']}")
        if report.get("found_major_vct_events"):
            print(
                "[predict] Major VCT events in schedule scrape: "
                + ", ".join(report["found_major_vct_events"])
            )
        for warning in report.get("warnings", []):
            print(f"[predict][warn] {warning}")
        print(f"[predict] Scrape report saved to {scraper.UPCOMING_REPORT_PATH}")

    print(f"[predict] Parsed {len(upcoming)} upcoming match candidates from VLR.gg.")

    usable = [m for m in upcoming if _is_usable_upcoming_match(m)]
    skipped = len(upcoming) - len(usable)
    print(f"[predict] Filtered to {len(usable)} usable matches ({skipped} skipped as TBD/unusable).")

    if not usable:
        print("[predict] No usable upcoming matches found on VLR.gg.")
        return pd.DataFrame()

    df = predict_upcoming(usable, verbose=False)
    if df.empty:
        print("[predict] Upcoming matches were parsed, but no predictions were generated.")
        return df

    preferred_cols = [
        "match_id",
        "match_url",
        "match_date",
        "match_time",
        "match_datetime",
        "event",
        "event_series",
        "stage",
        "team_a",
        "team_b",
        "model_used",
        "elo_a",
        "elo_b",
        "elo_diff",
        "team_a_win_prob",
        "team_b_win_prob",
        "key_features",
    ]
    ordered = [c for c in preferred_cols if c in df.columns]
    remainder = [c for c in df.columns if c not in ordered]
    df = df[ordered + remainder]

    print(f"[predict] Generated predictions for {len(df)} upcoming matches.")
    return df


# ── helpers ───────────────────────────────────────────────────────────────────

def _is_usable_upcoming_match(match: dict) -> bool:
    def _is_placeholder_team(name: str) -> bool:
        cleaned = (name or "").strip().lower()
        return cleaned in {"", "tbd", "tba", "unknown"}

    team_a = match.get("team_a", "")
    team_b = match.get("team_b", "")
    return (
        not _is_placeholder_team(team_a)
        and not _is_placeholder_team(team_b)
        and team_a != team_b
    )


def _build_prediction_features(
    a_id: str,
    b_id: str,
    stage: str,
    bo_type: int,
    elo_a: float,
    elo_b: float,
) -> dict:
    """Build the feature vector for an upcoming (unlabeled) match."""
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    with db_conn() as conn:
        all_matches = _load_matches(conn)
        elo_snap    = _load_elo_snapshots(conn)
        pms         = _load_player_stats(conn)
        rosters     = _load_rosters(conn)

    past = all_matches[all_matches["date"] < now]

    feats: dict = {
        "bo_type":       bo_type,
        "stage_encoded": _encode_stage(stage),
        "elo_diff":      elo_a - elo_b,
    }

    feats.update(_team_features(a_id, now, past, elo_snap, pms, rosters, prefix="_a"))
    feats.update(_team_features(b_id, now, past, elo_snap, pms, rosters, prefix="_b"))

    return feats


def _print_prediction(r: dict) -> None:
    bar_a = "█" * int(r["team_a_win_prob"] * 20)
    bar_b = "█" * int(r["team_b_win_prob"] * 20)
    print(f"\n{'─'*50}")
    print(f"  {r['team_a']:<22} vs  {r['team_b']}")
    print(f"  {r['team_a_win_prob']*100:5.1f}%  {bar_a:<20}  "
          f"{bar_b:>20}  {r['team_b_win_prob']*100:5.1f}%")
    print(f"  Elo: {r['elo_a']:.0f} vs {r['elo_b']:.0f}  "
          f"(Δ {r['elo_diff']:+.0f})   model={r['model_used']}")
    if r.get("key_features"):
        kf = r["key_features"]
        print(f"  WR-5: {kf.get('win_rate_last_5_a',0)*100:.0f}% "
              f"vs {kf.get('win_rate_last_5_b',0)*100:.0f}%  |  "
              f"ACS: {kf.get('avg_acs_a',0):.0f} vs {kf.get('avg_acs_b',0):.0f}")
