"""Persistencia local en SQLite para sesiones, vueltas y análisis de delta por sector."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
from typing import Any


DEFAULT_DB_PATH = Path("data/telemetry.db")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TelemetryDB:
    """Almacenamiento thread-safe de sesiones y vueltas en SQLite."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            if str(self.db_path) != ":memory:":
                cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sim TEXT NOT NULL,
                    track_name TEXT NOT NULL,
                    car_name TEXT NOT NULL,
                    compound TEXT,
                    track_temp REAL,
                    started_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS laps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    lap_number INTEGER NOT NULL,
                    lap_time_s REAL NOT NULL,
                    s1_s REAL,
                    s2_s REAL,
                    s3_s REAL,
                    fuel_used_l REAL,
                    tyre_wear_avg REAL,
                    fl_wear_pct REAL,
                    fr_wear_pct REAL,
                    rl_wear_pct REAL,
                    rr_wear_pct REAL,
                    fl_temp_c REAL,
                    fr_temp_c REAL,
                    rl_temp_c REAL,
                    rr_temp_c REAL,
                    coasting_pct REAL,
                    full_throttle_pct REAL,
                    max_brake_temp_c REAL,
                    track_wetness REAL,
                    rain_intensity REAL,
                    is_valid INTEGER NOT NULL DEFAULT 1,
                    is_in_lap INTEGER NOT NULL DEFAULT 0,
                    is_out_lap INTEGER NOT NULL DEFAULT 0,
                    is_fcy_sc INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )
            # Migración automática segura para bases existentes sin columnas por rueda
            existing_cols = {
                row[1] for row in cur.execute("PRAGMA table_info(laps);").fetchall()
            }
            for col_name in (
                "fl_wear_pct",
                "fr_wear_pct",
                "rl_wear_pct",
                "rr_wear_pct",
                "fl_temp_c",
                "fr_temp_c",
                "rl_temp_c",
                "rr_temp_c",
                "coasting_pct",
                "full_throttle_pct",
                "max_brake_temp_c",
                "track_wetness",
                "rain_intensity",
            ):
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE laps ADD COLUMN {col_name} REAL;")
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sessions_track_car
                ON sessions (track_name, car_name);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_laps_session_valid
                ON laps (session_id, is_valid, is_in_lap, is_out_lap, is_fcy_sc);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS minisectors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    lap_number INTEGER NOT NULL,
                    minisector_idx INTEGER NOT NULL,
                    dist_start_m REAL,
                    dist_end_m REAL,
                    player_dt_s REAL NOT NULL,
                    player_vmin_kmh REAL,
                    player_vmax_kmh REAL,
                    rival_dt_s REAL,
                    rival_vmin_kmh REAL,
                    delta_vs_rival_s REAL,
                    delta_vs_pb_s REAL,
                    vmin_diff_vs_rival_kmh REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_minisectors_session_lap
                ON minisectors (session_id, lap_number, minisector_idx);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(
        self,
        sim: str,
        track_name: str,
        car_name: str,
        compound: str | None = None,
        track_temp: float | None = None,
        started_at: str | None = None,
    ) -> int:
        ts = started_at or _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO sessions (sim, track_name, car_name, compound, track_temp, started_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    sim.strip() or "UNKNOWN",
                    track_name.strip() or "Unknown",
                    car_name.strip() or "Unknown",
                    compound,
                    track_temp,
                    ts,
                ),
            )
            self._conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def record_lap(
        self,
        session_id: int,
        lap_number: int,
        lap_time_s: float,
        *,
        s1_s: float | None = None,
        s2_s: float | None = None,
        s3_s: float | None = None,
        fuel_used_l: float | None = None,
        tyre_wear_avg: float | None = None,
        fl_wear_pct: float | None = None,
        fr_wear_pct: float | None = None,
        rl_wear_pct: float | None = None,
        rr_wear_pct: float | None = None,
        fl_temp_c: float | None = None,
        fr_temp_c: float | None = None,
        rl_temp_c: float | None = None,
        rr_temp_c: float | None = None,
        coasting_pct: float | None = None,
        full_throttle_pct: float | None = None,
        max_brake_temp_c: float | None = None,
        track_wetness: float | None = None,
        rain_intensity: float | None = None,
        is_valid: bool = True,
        is_in_lap: bool = False,
        is_out_lap: bool = False,
        is_fcy_sc: bool = False,
        created_at: str | None = None,
    ) -> int:
        ts = created_at or _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO laps (
                    session_id, lap_number, lap_time_s,
                    s1_s, s2_s, s3_s,
                    fuel_used_l, tyre_wear_avg,
                    fl_wear_pct, fr_wear_pct, rl_wear_pct, rr_wear_pct,
                    fl_temp_c, fr_temp_c, rl_temp_c, rr_temp_c,
                    coasting_pct, full_throttle_pct, max_brake_temp_c,
                    track_wetness, rain_intensity,
                    is_valid, is_in_lap, is_out_lap, is_fcy_sc,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(session_id),
                    int(lap_number),
                    float(lap_time_s),
                    float(s1_s) if s1_s is not None else None,
                    float(s2_s) if s2_s is not None else None,
                    float(s3_s) if s3_s is not None else None,
                    float(fuel_used_l) if fuel_used_l is not None else None,
                    float(tyre_wear_avg) if tyre_wear_avg is not None else None,
                    float(fl_wear_pct) if fl_wear_pct is not None else None,
                    float(fr_wear_pct) if fr_wear_pct is not None else None,
                    float(rl_wear_pct) if rl_wear_pct is not None else None,
                    float(rr_wear_pct) if rr_wear_pct is not None else None,
                    float(fl_temp_c) if fl_temp_c is not None else None,
                    float(fr_temp_c) if fr_temp_c is not None else None,
                    float(rl_temp_c) if rl_temp_c is not None else None,
                    float(rr_temp_c) if rr_temp_c is not None else None,
                    float(coasting_pct) if coasting_pct is not None else None,
                    float(full_throttle_pct) if full_throttle_pct is not None else None,
                    float(max_brake_temp_c) if max_brake_temp_c is not None else None,
                    float(track_wetness) if track_wetness is not None else None,
                    float(rain_intensity) if rain_intensity is not None else None,
                    1 if is_valid else 0,
                    1 if is_in_lap else 0,
                    1 if is_out_lap else 0,
                    1 if is_fcy_sc else 0,
                    ts,
                ),
            )
            self._conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def get_best_sectors(
        self,
        track_name: str,
        car_name: str | None = None,
    ) -> dict[str, Any]:
        """Devuelve PB, mejores sectores (S1, S2, S3) y vuelta teórica para (track_name, car_name)."""
        track_clean = track_name.strip()
        car_clean = car_name.strip() if car_name is not None and car_name.strip() else None

        where_clauses = [
            "LOWER(s.track_name) = LOWER(?)",
            "l.is_valid = 1",
            "l.is_in_lap = 0",
            "l.is_out_lap = 0",
            "l.is_fcy_sc = 0",
            "l.lap_time_s > 0",
        ]
        params: list[Any] = [track_clean]
        if car_clean is not None:
            where_clauses.append("LOWER(s.car_name) = LOWER(?)")
            params.append(car_clean)

        where_sql = " AND ".join(where_clauses)

        with self._lock:
            row = self._conn.execute(
                f"""
                SELECT
                    COUNT(l.id) AS total_valid_laps,
                    MIN(l.lap_time_s) AS pb_lap_s,
                    MIN(CASE WHEN l.s1_s > 0 THEN l.s1_s END) AS best_s1_s,
                    MIN(CASE WHEN l.s2_s > 0 THEN l.s2_s END) AS best_s2_s,
                    MIN(CASE WHEN l.s3_s > 0 THEN l.s3_s END) AS best_s3_s
                FROM laps l
                JOIN sessions s ON s.id = l.session_id
                WHERE {where_sql};
                """,
                params,
            ).fetchone()

            latest_row = self._conn.execute(
                f"""
                SELECT
                    l.id, l.session_id, l.lap_number, l.lap_time_s,
                    l.s1_s, l.s2_s, l.s3_s, l.fuel_used_l, l.tyre_wear_avg,
                    l.created_at, s.car_name
                FROM laps l
                JOIN sessions s ON s.id = l.session_id
                WHERE {where_sql}
                ORDER BY l.id DESC
                LIMIT 1;
                """,
                params,
            ).fetchone()

        total_valid = int(row["total_valid_laps"]) if row and row["total_valid_laps"] else 0
        pb_lap = round(float(row["pb_lap_s"]), 3) if row and row["pb_lap_s"] is not None else None
        best_s1 = round(float(row["best_s1_s"]), 3) if row and row["best_s1_s"] is not None else None
        best_s2 = round(float(row["best_s2_s"]), 3) if row and row["best_s2_s"] is not None else None
        best_s3 = round(float(row["best_s3_s"]), 3) if row and row["best_s3_s"] is not None else None

        if best_s1 is not None and best_s2 is not None and best_s3 is not None:
            theoretical_best = round(best_s1 + best_s2 + best_s3, 3)
        else:
            theoretical_best = None

        if pb_lap is not None and theoretical_best is not None:
            potential_gain = round(max(0.0, pb_lap - theoretical_best), 3)
        else:
            potential_gain = None

        latest_lap = None
        if latest_row is not None:
            latest_lap = {
                "lap_id": int(latest_row["id"]),
                "session_id": int(latest_row["session_id"]),
                "lap_number": int(latest_row["lap_number"]),
                "car_name": latest_row["car_name"],
                "lap_time_s": round(float(latest_row["lap_time_s"]), 3),
                "s1_s": round(float(latest_row["s1_s"]), 3) if latest_row["s1_s"] is not None else None,
                "s2_s": round(float(latest_row["s2_s"]), 3) if latest_row["s2_s"] is not None else None,
                "s3_s": round(float(latest_row["s3_s"]), 3) if latest_row["s3_s"] is not None else None,
                "fuel_used_l": round(float(latest_row["fuel_used_l"]), 3)
                if latest_row["fuel_used_l"] is not None
                else None,
                "tyre_wear_avg": round(float(latest_row["tyre_wear_avg"]), 2)
                if latest_row["tyre_wear_avg"] is not None
                else None,
                "created_at": latest_row["created_at"],
            }

        return {
            "track_name": track_clean,
            "car_name": car_clean,
            "total_valid_laps": total_valid,
            "pb_lap_s": pb_lap,
            "best_s1_s": best_s1,
            "best_s2_s": best_s2,
            "best_s3_s": best_s3,
            "theoretical_best_s": theoretical_best,
            "potential_gain_s": potential_gain,
            "latest_lap": latest_lap,
        }

    def compute_sector_deltas(
        self,
        track_name: str,
        car_name: str | None = None,
        *,
        s1_s: float | None = None,
        s2_s: float | None = None,
        s3_s: float | None = None,
        lap_time_s: float | None = None,
    ) -> dict[str, Any]:
        """Calcula deltas por sector (sN - best_sN) y señala el sector con mayor pérdida."""
        summary = self.get_best_sectors(track_name, car_name)

        latest = summary["latest_lap"]
        ref_s1 = s1_s if s1_s is not None else (latest["s1_s"] if latest else None)
        ref_s2 = s2_s if s2_s is not None else (latest["s2_s"] if latest else None)
        ref_s3 = s3_s if s3_s is not None else (latest["s3_s"] if latest else None)
        ref_lap = lap_time_s if lap_time_s is not None else (latest["lap_time_s"] if latest else None)

        delta_s1 = (
            round(ref_s1 - summary["best_s1_s"], 3)
            if ref_s1 is not None and summary["best_s1_s"] is not None
            else None
        )
        delta_s2 = (
            round(ref_s2 - summary["best_s2_s"], 3)
            if ref_s2 is not None and summary["best_s2_s"] is not None
            else None
        )
        delta_s3 = (
            round(ref_s3 - summary["best_s3_s"], 3)
            if ref_s3 is not None and summary["best_s3_s"] is not None
            else None
        )
        delta_lap = (
            round(ref_lap - summary["pb_lap_s"], 3)
            if ref_lap is not None and summary["pb_lap_s"] is not None
            else None
        )

        sector_deltas = {
            "S1": delta_s1,
            "S2": delta_s2,
            "S3": delta_s3,
        }
        valid_deltas = {k: v for k, v in sector_deltas.items() if v is not None}
        if valid_deltas:
            worst_sector = max(valid_deltas, key=lambda k: valid_deltas[k])
            worst_sector_loss_s = valid_deltas[worst_sector]
        else:
            worst_sector = None
            worst_sector_loss_s = None

        return {
            **summary,
            "reference_lap_s": round(float(ref_lap), 3) if ref_lap is not None else None,
            "reference_sectors_s": {
                "S1": round(float(ref_s1), 3) if ref_s1 is not None else None,
                "S2": round(float(ref_s2), 3) if ref_s2 is not None else None,
                "S3": round(float(ref_s3), 3) if ref_s3 is not None else None,
            },
            "delta_lap_s": delta_lap,
            "sector_deltas_s": sector_deltas,
            "worst_sector": worst_sector,
            "worst_sector_loss_s": worst_sector_loss_s,
        }

    def get_setup_telemetry_summary(
        self,
        track_name: str,
        car_name: str | None = None,
        *,
        session_id: int | None = None,
    ) -> dict[str, Any]:
        """Agrega desgaste y temperatura promedio por rueda, consumo y deltas de sector para setup."""
        track_clean = track_name.strip()
        car_clean = car_name.strip() if car_name is not None and car_name.strip() else None

        where_clauses = [
            "LOWER(s.track_name) = LOWER(?)",
            "l.is_valid = 1",
            "l.is_in_lap = 0",
            "l.is_out_lap = 0",
            "l.is_fcy_sc = 0",
            "l.lap_time_s > 0",
        ]
        params: list[Any] = [track_clean]
        if car_clean is not None:
            where_clauses.append("LOWER(s.car_name) = LOWER(?)")
            params.append(car_clean)
        if session_id is not None:
            where_clauses.append("l.session_id = ?")
            params.append(int(session_id))

        where_sql = " AND ".join(where_clauses)

        with self._lock:
            row = self._conn.execute(
                f"""
                SELECT
                    COUNT(l.id) AS laps_analyzed,
                    AVG(l.fuel_used_l) AS avg_fuel_used_l,
                    AVG(l.fl_wear_pct) AS fl_wear_pct,
                    AVG(l.fr_wear_pct) AS fr_wear_pct,
                    AVG(l.rl_wear_pct) AS rl_wear_pct,
                    AVG(l.rr_wear_pct) AS rr_wear_pct,
                    AVG(l.fl_temp_c) AS fl_temp_c,
                    AVG(l.fr_temp_c) AS fr_temp_c,
                    AVG(l.rl_temp_c) AS rl_temp_c,
                    AVG(l.rr_temp_c) AS rr_temp_c
                FROM laps l
                JOIN sessions s ON s.id = l.session_id
                WHERE {where_sql};
                """,
                params,
            ).fetchone()

        def _r(val: Any, ndigits: int = 2) -> float | None:
            return round(float(val), ndigits) if val is not None else None

        wear_by_wheel = {
            "FL": _r(row["fl_wear_pct"], 1) if row else None,
            "FR": _r(row["fr_wear_pct"], 1) if row else None,
            "RL": _r(row["rl_wear_pct"], 1) if row else None,
            "RR": _r(row["rr_wear_pct"], 1) if row else None,
        }
        temp_by_wheel = {
            "FL": _r(row["fl_temp_c"], 1) if row else None,
            "FR": _r(row["fr_temp_c"], 1) if row else None,
            "RL": _r(row["rl_temp_c"], 1) if row else None,
            "RR": _r(row["rr_temp_c"], 1) if row else None,
        }

        sector_deltas = self.compute_sector_deltas(track_clean, car_clean)
        return {
            "track_name": track_clean,
            "car_name": car_clean,
            "laps_analyzed": int(row["laps_analyzed"]) if row and row["laps_analyzed"] else 0,
            "avg_fuel_used_l": _r(row["avg_fuel_used_l"], 3) if row else None,
            "wear_by_wheel": wear_by_wheel,
            "temp_by_wheel": temp_by_wheel,
            "sector_deltas": sector_deltas,
        }

    def list_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        """Lista sesiones registradas con cantidad de vueltas y mejor vuelta válida."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    s.id AS session_id,
                    s.sim,
                    s.track_name,
                    s.car_name,
                    s.compound,
                    s.track_temp,
                    s.started_at,
                    COUNT(l.id) AS total_laps,
                    SUM(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.lap_time_s > 0 THEN 1 ELSE 0 END
                    ) AS valid_laps,
                    MIN(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.lap_time_s > 0 THEN l.lap_time_s END
                    ) AS best_lap_s
                FROM sessions s
                LEFT JOIN laps l ON l.session_id = s.id
                GROUP BY s.id
                ORDER BY s.id DESC
                LIMIT ?;
                """,
                (max(1, int(limit)),),
            ).fetchall()

        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "session_id": int(r["session_id"]),
                    "sim": r["sim"],
                    "track_name": r["track_name"],
                    "car_name": r["car_name"],
                    "compound": r["compound"],
                    "track_temp": round(float(r["track_temp"]), 1) if r["track_temp"] is not None else None,
                    "started_at": r["started_at"],
                    "total_laps": int(r["total_laps"] or 0),
                    "valid_laps": int(r["valid_laps"] or 0),
                    "best_lap_s": round(float(r["best_lap_s"]), 3) if r["best_lap_s"] is not None else None,
                }
            )
        return result

    def get_laps_export_rows(
        self,
        *,
        track_name: str | None = None,
        car_name: str | None = None,
        session_id: int | None = None,
        valid_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Devuelve todas las vueltas unidas con su sesión (listas para dashboard, CSV y XLSX)."""
        where_clauses = ["l.lap_time_s > 0"]
        params: list[Any] = []
        if track_name and track_name.strip():
            where_clauses.append("LOWER(s.track_name) = LOWER(?)")
            params.append(track_name.strip())
        if car_name and car_name.strip():
            where_clauses.append("LOWER(s.car_name) = LOWER(?)")
            params.append(car_name.strip())
        if session_id is not None:
            where_clauses.append("l.session_id = ?")
            params.append(int(session_id))
        if valid_only:
            where_clauses.append("l.is_valid = 1 AND l.is_in_lap = 0 AND l.is_out_lap = 0 AND l.is_fcy_sc = 0")

        where_sql = " AND ".join(where_clauses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    l.id AS lap_id,
                    l.session_id,
                    s.sim,
                    s.track_name,
                    s.car_name,
                    s.compound,
                    s.track_temp,
                    s.started_at AS session_started_at,
                    l.lap_number,
                    l.lap_time_s,
                    l.s1_s,
                    l.s2_s,
                    l.s3_s,
                    l.fuel_used_l,
                    l.tyre_wear_avg,
                    l.fl_wear_pct,
                    l.fr_wear_pct,
                    l.rl_wear_pct,
                    l.rr_wear_pct,
                    l.fl_temp_c,
                    l.fr_temp_c,
                    l.rl_temp_c,
                    l.rr_temp_c,
                    l.coasting_pct,
                    l.full_throttle_pct,
                    l.max_brake_temp_c,
                    l.track_wetness,
                    l.rain_intensity,
                    l.is_valid,
                    l.is_in_lap,
                    l.is_out_lap,
                    l.is_fcy_sc,
                    l.created_at
                FROM laps l
                JOIN sessions s ON s.id = l.session_id
                WHERE {where_sql}
                ORDER BY l.session_id ASC, l.lap_number ASC, l.id ASC;
                """,
                params,
            ).fetchall()

        return [dict(r) for r in rows]

    def get_track_car_summary_rows(self) -> list[dict[str, Any]]:
        """Resumen agregado por (track_name, car_name) ideal para Power BI y Looker Studio."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    s.track_name,
                    s.car_name,
                    COUNT(l.id) AS total_laps,
                    SUM(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.lap_time_s > 0 THEN 1 ELSE 0 END
                    ) AS valid_laps,
                    MIN(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.lap_time_s > 0 THEN l.lap_time_s END
                    ) AS pb_lap_s,
                    MIN(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.s1_s > 0 THEN l.s1_s END
                    ) AS best_s1_s,
                    MIN(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.s2_s > 0 THEN l.s2_s END
                    ) AS best_s2_s,
                    MIN(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.s3_s > 0 THEN l.s3_s END
                    ) AS best_s3_s,
                    AVG(
                        CASE WHEN l.is_valid = 1 AND l.is_in_lap = 0
                             AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
                             AND l.fuel_used_l > 0 THEN l.fuel_used_l END
                    ) AS avg_fuel_used_l,
                    AVG(l.fl_wear_pct) AS avg_fl_wear_pct,
                    AVG(l.fr_wear_pct) AS avg_fr_wear_pct,
                    AVG(l.rl_wear_pct) AS avg_rl_wear_pct,
                    AVG(l.rr_wear_pct) AS avg_rr_wear_pct
                FROM laps l
                JOIN sessions s ON s.id = l.session_id
                GROUP BY s.track_name, s.car_name
                ORDER BY s.track_name ASC, s.car_name ASC;
                """
            ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            s1 = round(float(r["best_s1_s"]), 3) if r["best_s1_s"] is not None else None
            s2 = round(float(r["best_s2_s"]), 3) if r["best_s2_s"] is not None else None
            s3 = round(float(r["best_s3_s"]), 3) if r["best_s3_s"] is not None else None
            pb = round(float(r["pb_lap_s"]), 3) if r["pb_lap_s"] is not None else None
            theo = round(s1 + s2 + s3, 3) if (s1 is not None and s2 is not None and s3 is not None) else None
            pot = round(max(0.0, pb - theo), 3) if (pb is not None and theo is not None) else None
            out.append(
                {
                    "track_name": r["track_name"],
                    "car_name": r["car_name"],
                    "total_laps": int(r["total_laps"] or 0),
                    "valid_laps": int(r["valid_laps"] or 0),
                    "pb_lap_s": pb,
                    "best_s1_s": s1,
                    "best_s2_s": s2,
                    "best_s3_s": s3,
                    "theoretical_best_s": theo,
                    "potential_gain_s": pot,
                    "avg_fuel_used_l": round(float(r["avg_fuel_used_l"]), 3) if r["avg_fuel_used_l"] is not None else None,
                    "avg_fl_wear_pct": round(float(r["avg_fl_wear_pct"]), 1) if r["avg_fl_wear_pct"] is not None else None,
                    "avg_fr_wear_pct": round(float(r["avg_fr_wear_pct"]), 1) if r["avg_fr_wear_pct"] is not None else None,
                    "avg_rl_wear_pct": round(float(r["avg_rl_wear_pct"]), 1) if r["avg_rl_wear_pct"] is not None else None,
                    "avg_rr_wear_pct": round(float(r["avg_rr_wear_pct"]), 1) if r["avg_rr_wear_pct"] is not None else None,
                }
            )
        return out

    def record_minisectors(
        self,
        session_id: int,
        lap_number: int,
        records: list[dict[str, Any]],
        *,
        created_at: str | None = None,
    ) -> int:
        """Persiste los mini-sectores (tramos/curvas) completados de una vuelta."""
        if not records:
            return 0
        ts = created_at or _utc_now_iso()
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO minisectors (
                    session_id, lap_number, minisector_idx,
                    dist_start_m, dist_end_m,
                    player_dt_s, player_vmin_kmh, player_vmax_kmh,
                    rival_dt_s, rival_vmin_kmh,
                    delta_vs_rival_s, delta_vs_pb_s, vmin_diff_vs_rival_kmh,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        int(session_id),
                        int(lap_number),
                        int(r["minisector_idx"]),
                        float(r["dist_start_m"]) if r.get("dist_start_m") is not None else None,
                        float(r["dist_end_m"]) if r.get("dist_end_m") is not None else None,
                        float(r["player_dt_s"]),
                        float(r["player_vmin_kmh"]) if r.get("player_vmin_kmh") is not None else None,
                        float(r["player_vmax_kmh"]) if r.get("player_vmax_kmh") is not None else None,
                        float(r["rival_dt_s"]) if r.get("rival_dt_s") is not None else None,
                        float(r["rival_vmin_kmh"]) if r.get("rival_vmin_kmh") is not None else None,
                        float(r["delta_vs_rival_s"]) if r.get("delta_vs_rival_s") is not None else None,
                        float(r["delta_vs_pb_s"]) if r.get("delta_vs_pb_s") is not None else None,
                        float(r["vmin_diff_vs_rival_kmh"]) if r.get("vmin_diff_vs_rival_kmh") is not None else None,
                        ts,
                    )
                    for r in records
                    if r.get("player_dt_s") is not None
                ],
            )
            self._conn.commit()
            return len(records)

    def get_minisectors_export_rows(
        self,
        *,
        track_name: str | None = None,
        car_name: str | None = None,
        session_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Devuelve tabla de hechos de mini-sectores unida con sesiones para Dashboard, SQL y BI."""
        where_clauses = ["m.player_dt_s > 0"]
        params: list[Any] = []
        if track_name and track_name.strip():
            where_clauses.append("LOWER(s.track_name) = LOWER(?)")
            params.append(track_name.strip())
        if car_name and car_name.strip():
            where_clauses.append("LOWER(s.car_name) = LOWER(?)")
            params.append(car_name.strip())
        if session_id is not None:
            where_clauses.append("m.session_id = ?")
            params.append(int(session_id))

        where_sql = " AND ".join(where_clauses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    m.id AS minisector_row_id,
                    m.session_id,
                    s.sim,
                    s.track_name,
                    s.car_name,
                    m.lap_number,
                    m.minisector_idx,
                    m.dist_start_m,
                    m.dist_end_m,
                    m.player_dt_s,
                    m.player_vmin_kmh,
                    m.player_vmax_kmh,
                    m.rival_dt_s,
                    m.rival_vmin_kmh,
                    m.delta_vs_rival_s,
                    m.delta_vs_pb_s,
                    m.vmin_diff_vs_rival_kmh,
                    m.created_at
                FROM minisectors m
                JOIN sessions s ON s.id = m.session_id
                WHERE {where_sql}
                ORDER BY m.session_id ASC, m.lap_number ASC, m.minisector_idx ASC;
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_minisector_summary(
        self,
        track_name: str,
        car_name: str | None = None,
        *,
        session_id: int | None = None,
    ) -> dict[str, Any]:
        """Agrega por mini-sector el delta promedio vs rival, delta vs PB y velocidad mínima."""
        where_clauses = ["LOWER(s.track_name) = LOWER(?)"]
        params: list[Any] = [track_name.strip()]
        if car_name and car_name.strip():
            where_clauses.append("LOWER(s.car_name) = LOWER(?)")
            params.append(car_name.strip())
        if session_id is not None:
            where_clauses.append("m.session_id = ?")
            params.append(int(session_id))
        where_sql = " AND ".join(where_clauses)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    m.minisector_idx,
                    MIN(m.dist_start_m) AS dist_start_m,
                    MAX(m.dist_end_m) AS dist_end_m,
                    COUNT(m.id) AS samples,
                    AVG(m.player_dt_s) AS avg_player_dt_s,
                    AVG(m.player_vmin_kmh) AS avg_player_vmin_kmh,
                    AVG(m.rival_dt_s) AS avg_rival_dt_s,
                    AVG(m.rival_vmin_kmh) AS avg_rival_vmin_kmh,
                    AVG(m.delta_vs_rival_s) AS avg_delta_vs_rival_s,
                    AVG(m.delta_vs_pb_s) AS avg_delta_vs_pb_s,
                    AVG(m.vmin_diff_vs_rival_kmh) AS avg_vmin_diff_kmh
                FROM minisectors m
                JOIN sessions s ON s.id = m.session_id
                WHERE {where_sql}
                GROUP BY m.minisector_idx
                ORDER BY m.minisector_idx ASC;
                """,
                params,
            ).fetchall()

        def _r(val: Any, n: int = 3) -> float | None:
            return round(float(val), n) if val is not None else None

        sectors = [
            {
                "minisector_idx": int(r["minisector_idx"]),
                "dist_start_m": _r(r["dist_start_m"], 1),
                "dist_end_m": _r(r["dist_end_m"], 1),
                "samples": int(r["samples"]),
                "avg_player_dt_s": _r(r["avg_player_dt_s"], 3),
                "avg_player_vmin_kmh": _r(r["avg_player_vmin_kmh"], 1),
                "avg_rival_dt_s": _r(r["avg_rival_dt_s"], 3),
                "avg_rival_vmin_kmh": _r(r["avg_rival_vmin_kmh"], 1),
                "avg_delta_vs_rival_s": _r(r["avg_delta_vs_rival_s"], 3),
                "avg_delta_vs_pb_s": _r(r["avg_delta_vs_pb_s"], 3),
                "avg_vmin_diff_kmh": _r(r["avg_vmin_diff_kmh"], 1),
            }
            for r in rows
        ]
        with_rival = [s for s in sectors if s["avg_delta_vs_rival_s"] is not None]
        worst_vs_rival = (
            max(with_rival, key=lambda s: s["avg_delta_vs_rival_s"]) if with_rival else None
        )
        return {
            "track_name": track_name.strip(),
            "car_name": car_name.strip() if car_name else None,
            "minisectors": sectors,
            "worst_vs_rival": worst_vs_rival,
        }
