from __future__ import annotations

import ast
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import config

PREDICTIONS_PATH = Path(config.DATA_CLEAN) / "predictions_latest.csv"
LOCAL_TZ = datetime.now().astimezone().tzinfo or timezone.utc
LIVE_WINDOW_MINUTES = 15


def load_predictions(
    path: Path | None = None,
    *,
    parse_features: bool = False,
) -> pd.DataFrame:
    pred_path = path or PREDICTIONS_PATH
    if not pred_path.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(pred_path)
        return prepare_predictions(df, parse_features=parse_features)
    except Exception:
        return pd.DataFrame()


def predictions_age_hours(path: Path | None = None) -> float | None:
    pred_path = path or PREDICTIONS_PATH
    if not pred_path.exists():
        return None

    mtime = datetime.fromtimestamp(pred_path.stat().st_mtime, tz=timezone.utc)
    return (datetime.now(tz=timezone.utc) - mtime).total_seconds() / 3600


def local_today() -> date:
    return datetime.now(LOCAL_TZ).date()


def local_timezone_label() -> str:
    return datetime.now(LOCAL_TZ).strftime("%Z").strip() or "local"


def prepare_predictions(df: pd.DataFrame, *, parse_features: bool = False) -> pd.DataFrame:
    if df.empty:
        return df

    prepared = df.copy()

    if "region" not in prepared.columns and "event_region" in prepared.columns:
        prepared["region"] = prepared["event_region"]
    if "event_name" not in prepared.columns and "event" in prepared.columns:
        prepared["event_name"] = prepared["event"]
    if "match_status" not in prepared.columns and "status" in prepared.columns:
        prepared["match_status"] = prepared["status"]
    if "parsed_datetime" not in prepared.columns and "match_datetime" in prepared.columns:
        prepared["parsed_datetime"] = prepared["match_datetime"]

    if parse_features and "key_features" in prepared.columns:
        prepared["key_features"] = prepared["key_features"].apply(parse_key_features)

    prepared["_max_conf"] = prepared.apply(max_prediction_confidence, axis=1)
    prepared["_match_dt_local"] = prepared.apply(parse_match_datetime, axis=1)
    prepared["_match_date_local"] = prepared.apply(parse_match_date, axis=1)
    prepared["_event_name"] = (
        prepared.get("event", pd.Series("", index=prepared.index))
        .fillna("")
        .astype(str)
        .str.strip()
    )
    return prepared


def parse_key_features(value) -> dict:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return {}

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return {}

    return parsed if isinstance(parsed, dict) else {}


def clean_schedule_date_text(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""

    text = re.sub(r"\b(today|tomorrow|yesterday)\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip(" ,")


def coerce_local_timestamp(value) -> pd.Timestamp | pd.NaT:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return pd.NaT

    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return pd.NaT

    ts = pd.Timestamp(parsed)
    if ts.tzinfo is None:
        return ts.tz_localize(LOCAL_TZ)
    return ts.tz_convert(LOCAL_TZ)


def parse_match_datetime(row: pd.Series) -> pd.Timestamp | pd.NaT:
    match_dt = coerce_local_timestamp(row.get("match_datetime"))
    if not pd.isna(match_dt):
        return match_dt

    date_text = clean_schedule_date_text(row.get("match_date") or row.get("date_label"))
    time_text = str(row.get("match_time", "")).strip()
    if not date_text or not time_text or time_text.lower() in {"nan", "tbd", "-"}:
        return pd.NaT

    return coerce_local_timestamp(f"{date_text} {time_text}")


def parse_match_date(row: pd.Series) -> date | None:
    match_dt = row.get("_match_dt_local")
    if isinstance(match_dt, pd.Timestamp) and not pd.isna(match_dt):
        return match_dt.date()

    for raw_value in (row.get("match_date"), row.get("date_label")):
        cleaned = clean_schedule_date_text(raw_value)
        if not cleaned:
            continue

        parsed = pd.to_datetime(cleaned, errors="coerce")
        if not pd.isna(parsed):
            return parsed.date()

    return None


def format_local_match_time(match_dt: pd.Timestamp | pd.NaT) -> str:
    if pd.isna(match_dt):
        return ""

    tz_label = match_dt.strftime("%Z").strip()
    day_label = f"{match_dt.strftime('%a, %b')} {match_dt.day}"
    time_label = match_dt.strftime("%I:%M %p").lstrip("0")
    suffix = f" {tz_label}" if tz_label else ""
    return f"{day_label} · {time_label}{suffix}"


def humanize_delta(delta: timedelta) -> str:
    total_seconds = max(int(delta.total_seconds()), 0)
    if total_seconds < 60:
        return "moments"

    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60

    if days >= 2:
        return f"{days} days" + (f" {hours}h" if hours else "")
    if days == 1:
        return "1 day" + (f" {hours}h" if hours else "")
    if hours >= 1:
        return f"{hours}h" + (f" {minutes}m" if minutes else "")
    return f"{minutes}m"


def format_match_eta(match_dt: pd.Timestamp | pd.NaT, status: str = "") -> str:
    if pd.isna(match_dt):
        return ""

    status_text = str(status or "").strip().lower()
    now_local = pd.Timestamp.now(tz=LOCAL_TZ)
    delta = match_dt - now_local

    if "live" in status_text or abs(delta.total_seconds()) <= LIVE_WINDOW_MINUTES * 60:
        return "Live now"
    if delta.total_seconds() > 0:
        return f"Starts in {humanize_delta(delta.to_pytimedelta())}"
    return f"Started {humanize_delta((-delta).to_pytimedelta())} ago"


def event_options(df: pd.DataFrame) -> list[str]:
    if "event" not in df.columns:
        return ["All"]

    events = sorted(
        {
            str(value).strip()
            for value in df["event"].dropna()
            if str(value).strip() and str(value).strip().lower() != "nan"
        }
    )
    return ["All", *events]


def max_prediction_confidence(row: pd.Series) -> float:
    prob_a = float(row.get("team_a_win_prob", 0.5))
    return max(prob_a, 1 - prob_a)


def apply_date_filter(
    df: pd.DataFrame,
    mode: str,
    preset: str,
    exact_value: date | None,
    range_value,
) -> tuple[pd.DataFrame, str]:
    if df.empty:
        return df, "All Dates"

    match_dates = df["_match_date_local"]
    today = local_today()

    if mode == "Exact Date" and exact_value is not None:
        label = exact_value.strftime("%b %d, %Y")
        return df[match_dates == exact_value].copy(), label

    if mode == "Date Range":
        if isinstance(range_value, (tuple, list)) and len(range_value) == 2:
            start_date, end_date = range_value
        else:
            start_date = end_date = range_value

        if not start_date and not end_date:
            return df.copy(), "All Dates"
        if start_date and not end_date:
            end_date = start_date
        if end_date and not start_date:
            start_date = end_date
        if end_date < start_date:
            start_date, end_date = end_date, start_date

        mask = match_dates.apply(lambda d: d is not None and start_date <= d <= end_date)
        label = f"{start_date:%b %d}–{end_date:%b %d}"
        return df[mask].copy(), label

    if preset == "Today":
        return df[match_dates == today].copy(), "Today"

    if preset == "Next 7 Days":
        end_date = today + timedelta(days=6)
        mask = match_dates.apply(lambda d: d is not None and today <= d <= end_date)
        return df[mask].copy(), "Next 7 Days"

    if preset == "This Month":
        month_start = today.replace(day=1)
        if month_start.month == 12:
            next_month = date(month_start.year + 1, 1, 1)
        else:
            next_month = date(month_start.year, month_start.month + 1, 1)
        month_end = next_month - timedelta(days=1)
        mask = match_dates.apply(lambda d: d is not None and month_start <= d <= month_end)
        return df[mask].copy(), "This Month"

    return df.copy(), "All Dates"


def sort_predictions(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    now_local = pd.Timestamp.now(tz=LOCAL_TZ)
    future_mask = df["_match_dt_local"].apply(
        lambda value: isinstance(value, pd.Timestamp) and not pd.isna(value) and value >= now_local
    )
    past_mask = df["_match_dt_local"].apply(
        lambda value: isinstance(value, pd.Timestamp) and not pd.isna(value) and value < now_local
    )

    future = df[future_mask].sort_values("_match_dt_local", ascending=True)
    past = df[past_mask].sort_values("_match_dt_local", ascending=False)
    missing = df[~future_mask & ~past_mask]
    return pd.concat([future, past, missing], ignore_index=True)


def match_status_label(row: pd.Series) -> str:
    """Return LIVE, TODAY, UPCOMING, or COMPLETED for a prediction row."""
    status = str(row.get("status", "")).strip().lower()
    if "live" in status:
        return "LIVE"

    now_local = pd.Timestamp.now(tz=LOCAL_TZ)
    match_dt = row.get("_match_dt_local")
    match_date = row.get("_match_date_local")
    today = local_today()

    if isinstance(match_dt, pd.Timestamp) and not pd.isna(match_dt):
        delta = match_dt - now_local
        if abs(delta.total_seconds()) <= LIVE_WINDOW_MINUTES * 60:
            return "LIVE"
        if delta.total_seconds() > 0:
            return "TODAY" if match_dt.date() == today else "UPCOMING"
        return "COMPLETED"

    if match_date is not None:
        if match_date == today:
            return "TODAY"
        if match_date > today:
            return "UPCOMING"

    return "UPCOMING"


def confidence_reasons(row: pd.Series) -> list[str]:
    """Return short reason tags for a prediction card."""
    reasons: list[str] = []
    prob_a = float(row.get("team_a_win_prob", 0.5))
    predicted_a_wins = prob_a >= 0.5

    try:
        elo_diff = row.get("elo_diff")
        if elo_diff is not None and not pd.isna(elo_diff):
            diff = float(elo_diff)
            if abs(diff) > 150:
                reasons.append("Elo edge")
            if predicted_a_wins and diff < -60:
                reasons.append("Upset pick")
            elif not predicted_a_wins and diff > 60:
                reasons.append("Upset pick")
    except (TypeError, ValueError):
        pass

    kf = row.get("key_features", {})
    if isinstance(kf, dict):
        try:
            wr_a = kf.get("win_rate_last_5_a")
            wr_b = kf.get("win_rate_last_5_b")
            if wr_a is not None and wr_b is not None and not pd.isna(wr_a) and not pd.isna(wr_b):
                if abs(float(wr_a) - float(wr_b)) > 0.30:
                    reasons.append("Form edge")
        except (TypeError, ValueError):
            pass

    if max(prob_a, 1 - prob_a) >= 0.80:
        reasons.append("High confidence")

    try:
        agreement_score = row.get("model_agreement_score")
        if agreement_score is not None and not pd.isna(agreement_score):
            if float(agreement_score) >= 0.99:
                reasons.append("Model consensus")
            elif float(agreement_score) <= 0.67 and str(row.get("model_used", "")).strip():
                reasons.append("Model split")
    except (TypeError, ValueError):
        pass

    return reasons


def region_options(df: pd.DataFrame) -> list[str]:
    """Return sorted list of regions available in predictions."""
    source_col = "region" if "region" in df.columns else ("event_region" if "event_region" in df.columns else "")
    if not source_col:
        return ["All Regions"]
    regions = sorted({
        str(v).strip()
        for v in df[source_col].dropna()
        if str(v).strip() and str(v).strip().lower() not in ("nan", "")
    })
    return ["All Regions", *regions] if regions else ["All Regions"]


def tier_options(df: pd.DataFrame) -> list[str]:
    """Return sorted list of tournament tiers available in predictions."""
    if "event_tier" not in df.columns:
        return ["All Tiers"]
    tiers = sorted({
        str(v).strip()
        for v in df["event_tier"].dropna()
        if str(v).strip() and str(v).strip().lower() not in ("nan", "")
    })
    return ["All Tiers", *tiers] if tiers else ["All Tiers"]


def top_confident_picks(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return the n highest-confidence upcoming predictions."""
    if df.empty or "_max_conf" not in df.columns:
        return pd.DataFrame()
    now_local = pd.Timestamp.now(tz=LOCAL_TZ)
    upcoming = df[df["_match_dt_local"].apply(
        lambda v: isinstance(v, pd.Timestamp) and not pd.isna(v) and v >= now_local
    )].copy()
    if upcoming.empty:
        upcoming = df.copy()
    return upcoming.sort_values("_max_conf", ascending=False).head(n)


def upset_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows where the model prediction disagrees with Elo by a large margin."""
    if df.empty:
        return pd.DataFrame()
    results = []
    for _, row in df.iterrows():
        try:
            elo_diff = float(row.get("elo_diff", 0) or 0)
            prob_a = float(row.get("team_a_win_prob", 0.5))
            predicted_a_wins = prob_a >= 0.5
            elo_favors_a = elo_diff > 0
            if abs(elo_diff) > 100 and predicted_a_wins != elo_favors_a:
                results.append(row)
        except (TypeError, ValueError):
            pass
    return pd.DataFrame(results) if results else pd.DataFrame()


def apply_prediction_filters(
    df: pd.DataFrame,
    *,
    min_conf: int,
    event_filter: str,
    date_filter_mode: str,
    date_preset: str,
    exact_date: date | None,
    date_range,
) -> tuple[pd.DataFrame, str, list[str]]:
    if df.empty:
        return df, "All Dates", [f"≥{min_conf}% confidence"]

    filtered = df[df["_max_conf"] >= (min_conf / 100.0)].copy()
    if event_filter != "All":
        filtered = filtered[filtered["_event_name"] == event_filter].copy()

    filtered, active_date_label = apply_date_filter(
        filtered,
        mode=date_filter_mode,
        preset=date_preset,
        exact_value=exact_date,
        range_value=date_range,
    )
    filtered = sort_predictions(filtered)

    filter_bits = [f"≥{min_conf}% confidence"]
    if event_filter != "All":
        filter_bits.append(event_filter)
    if active_date_label != "All Dates":
        filter_bits.append(active_date_label)

    return filtered, active_date_label, filter_bits
