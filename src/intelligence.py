from __future__ import annotations

from functools import lru_cache

from src.database import db_conn, initialize_db


@lru_cache(maxsize=512)
def get_head_to_head_summary(
    team_a_id: str,
    team_b_id: str,
    before_date: str = "",
    recent_limit: int = 5,
) -> dict:
    initialize_db()
    cutoff = (before_date or "").strip()
    rows = []

    with db_conn() as conn:
        query = """
            SELECT
                m.match_id,
                m.date,
                m.team_a_id,
                m.team_b_id,
                m.team_a_score,
                m.team_b_score,
                m.winner_id,
                COALESCE(NULLIF(m.event_name, ''), m.event) AS event_name,
                COALESCE(NULLIF(m.stage_name, ''), m.stage) AS stage_name,
                m.vlr_url
            FROM matches m
            WHERE m.winner_id IS NOT NULL
              AND (
                    (m.team_a_id = ? AND m.team_b_id = ?)
                 OR (m.team_a_id = ? AND m.team_b_id = ?)
              )
        """
        params: list[object] = [team_a_id, team_b_id, team_b_id, team_a_id]
        if cutoff:
            query += " AND COALESCE(m.date, '') < ?"
            params.append(cutoff)
        query += " ORDER BY m.date DESC"
        rows = conn.execute(query, params).fetchall()

    total = len(rows)
    if total == 0:
        return {
            "total_meetings": 0,
            "team_a_wins": 0,
            "team_b_wins": 0,
            "last_meeting_date": "",
            "recent_trend": "",
            "recent_team_a_wins": 0,
            "recent_team_b_wins": 0,
            "recent_span": 0,
            "recent_meetings": [],
        }

    team_a_wins = sum(1 for row in rows if row["winner_id"] == team_a_id)
    team_b_wins = sum(1 for row in rows if row["winner_id"] == team_b_id)
    last_meeting_date = str(rows[0]["date"] or "")[:10]

    recent_rows = rows[: max(int(recent_limit), 1)]
    recent_team_a_wins = sum(1 for row in recent_rows if row["winner_id"] == team_a_id)
    recent_team_b_wins = sum(1 for row in recent_rows if row["winner_id"] == team_b_id)
    recent_span = len(recent_rows)
    recent_trend = ""
    if recent_span >= 2:
        if recent_team_a_wins > recent_team_b_wins:
            recent_trend = f"{team_a_id} won {recent_team_a_wins} of the last {recent_span}"
        elif recent_team_b_wins > recent_team_a_wins:
            recent_trend = f"{team_b_id} won {recent_team_b_wins} of the last {recent_span}"
        else:
            recent_trend = f"Split {recent_team_a_wins}-{recent_team_b_wins} over the last {recent_span}"

    recent_meetings = []
    for row in recent_rows:
        recent_meetings.append(
            {
                "match_id": row["match_id"],
                "date": str(row["date"] or "")[:10],
                "event_name": row["event_name"] or "",
                "stage_name": row["stage_name"] or "",
                "team_a_id": row["team_a_id"] or "",
                "team_b_id": row["team_b_id"] or "",
                "team_a_score": row["team_a_score"],
                "team_b_score": row["team_b_score"],
                "winner_id": row["winner_id"] or "",
                "vlr_url": row["vlr_url"] or "",
            }
        )

    return {
        "total_meetings": total,
        "team_a_wins": team_a_wins,
        "team_b_wins": team_b_wins,
        "last_meeting_date": last_meeting_date,
        "recent_trend": recent_trend,
        "recent_team_a_wins": recent_team_a_wins,
        "recent_team_b_wins": recent_team_b_wins,
        "recent_span": recent_span,
        "recent_meetings": recent_meetings,
    }
