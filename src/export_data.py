"""Exportación de telemetría SQLite a CSV y Excel (.xlsx multi-hoja) para SQL, Looker Studio y Power BI."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape
import zipfile

from src.database import DEFAULT_DB_PATH, TelemetryDB


LAPS_EXPORT_COLUMNS = [
    "lap_id",
    "session_id",
    "sim",
    "track_name",
    "car_name",
    "compound",
    "track_temp",
    "session_started_at",
    "lap_number",
    "lap_time_s",
    "s1_s",
    "s2_s",
    "s3_s",
    "delta_to_pb_s",
    "delta_s1_s",
    "delta_s2_s",
    "delta_s3_s",
    "fuel_used_l",
    "tyre_wear_avg",
    "fl_wear_pct",
    "fr_wear_pct",
    "rl_wear_pct",
    "rr_wear_pct",
    "front_wear_avg_pct",
    "rear_wear_avg_pct",
    "fl_temp_c",
    "fr_temp_c",
    "rl_temp_c",
    "rr_temp_c",
    "front_temp_avg_c",
    "rear_temp_avg_c",
    "coasting_pct",
    "full_throttle_pct",
    "max_brake_temp_c",
    "track_wetness",
    "rain_intensity",
    "is_valid",
    "is_in_lap",
    "is_out_lap",
    "is_fcy_sc",
    "created_at",
]

SESSIONS_EXPORT_COLUMNS = [
    "session_id",
    "sim",
    "track_name",
    "car_name",
    "compound",
    "track_temp",
    "started_at",
    "total_laps",
    "valid_laps",
    "best_lap_s",
]

SUMMARY_EXPORT_COLUMNS = [
    "track_name",
    "car_name",
    "total_laps",
    "valid_laps",
    "pb_lap_s",
    "best_s1_s",
    "best_s2_s",
    "best_s3_s",
    "theoretical_best_s",
    "potential_gain_s",
    "avg_fuel_used_l",
    "avg_fl_wear_pct",
    "avg_fr_wear_pct",
    "avg_rl_wear_pct",
    "avg_rr_wear_pct",
]

MINISECTORS_EXPORT_COLUMNS = [
    "minisector_row_id",
    "session_id",
    "sim",
    "track_name",
    "car_name",
    "lap_number",
    "minisector_idx",
    "dist_start_m",
    "dist_end_m",
    "player_dt_s",
    "player_vmin_kmh",
    "player_vmax_kmh",
    "rival_dt_s",
    "rival_vmin_kmh",
    "delta_vs_rival_s",
    "delta_vs_pb_s",
    "vmin_diff_vs_rival_kmh",
    "created_at",
]


def _avg_two(a: Any, b: Any) -> float | None:
    vals = [float(v) for v in (a, b) if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def enrich_lap_rows(db: TelemetryDB, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agrega deltas contra PB / mejores sectores y promedios delantero/trasero para análisis BI."""
    bests_cache: dict[tuple[str, str], dict[str, Any]] = {}
    enriched: list[dict[str, Any]] = []

    for r in rows:
        key = (str(r.get("track_name") or ""), str(r.get("car_name") or ""))
        if key not in bests_cache:
            bests_cache[key] = db.get_best_sectors(key[0], key[1])
        bests = bests_cache[key]

        lt = r.get("lap_time_s")
        s1 = r.get("s1_s")
        s2 = r.get("s2_s")
        s3 = r.get("s3_s")

        enriched.append(
            {
                **r,
                "delta_to_pb_s": round(float(lt) - bests["pb_lap_s"], 3)
                if lt is not None and bests["pb_lap_s"] is not None
                else None,
                "delta_s1_s": round(float(s1) - bests["best_s1_s"], 3)
                if s1 is not None and bests["best_s1_s"] is not None
                else None,
                "delta_s2_s": round(float(s2) - bests["best_s2_s"], 3)
                if s2 is not None and bests["best_s2_s"] is not None
                else None,
                "delta_s3_s": round(float(s3) - bests["best_s3_s"], 3)
                if s3 is not None and bests["best_s3_s"] is not None
                else None,
                "front_wear_avg_pct": _avg_two(r.get("fl_wear_pct"), r.get("fr_wear_pct")),
                "rear_wear_avg_pct": _avg_two(r.get("rl_wear_pct"), r.get("rr_wear_pct")),
                "front_temp_avg_c": _avg_two(r.get("fl_temp_c"), r.get("fr_temp_c")),
                "rear_temp_avg_c": _avg_two(r.get("rl_temp_c"), r.get("rr_temp_c")),
            }
        )
    return enriched


def export_to_csv_bytes(
    db: TelemetryDB,
    *,
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = None,
    valid_only: bool = False,
) -> bytes:
    """Genera CSV (UTF-8 con BOM para Excel / Power BI / Looker Studio)."""
    raw_rows = db.get_laps_export_rows(
        track_name=track_name,
        car_name=car_name,
        session_id=session_id,
        valid_only=valid_only,
    )
    rows = enrich_lap_rows(db, raw_rows)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=LAPS_EXPORT_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


# --- Generador OOXML (.xlsx) nativo sin dependencias externas ---
def _col_letter(idx_1based: int) -> str:
    letters = []
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def _build_sheet_xml(columns: list[str], rows: list[dict[str, Any]]) -> str:
    xml_rows: list[str] = []

    # Fila 1: encabezados
    header_cells = []
    for c_idx, col_name in enumerate(columns, start=1):
        ref = f"{_col_letter(c_idx)}1"
        header_cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(col_name))}</t></is></c>')
    xml_rows.append(f'<row r="1">{"".join(header_cells)}</row>')

    # Filas de datos
    for r_idx, row in enumerate(rows, start=2):
        cells = []
        for c_idx, col_name in enumerate(columns, start=1):
            val = row.get(col_name)
            if val is None:
                continue
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if isinstance(val, bool):
                cells.append(f'<c r="{ref}" t="n"><v>{1 if val else 0}</v></c>')
            elif isinstance(val, (int, float)):
                cells.append(f'<c r="{ref}" t="n"><v>{val}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(val))}</t></is></c>')
        xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(xml_rows)}</sheetData>'
        "</worksheet>"
    )


def build_xlsx_workbook_bytes(sheets: list[tuple[str, list[str], list[dict[str, Any]]]]) -> bytes:
    """Construye un archivo .xlsx OOXML válido multi-hoja compatible con Excel, Power BI y Looker Studio."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        content_types_sheets = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{content_types_sheets}"
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            "</Relationships>",
        )

        wb_sheets = "".join(
            f'<sheet name="{xml_escape(name[:31])}" sheetId="{i}" r:id="rId{i}"/>'
            for i, (name, _, _) in enumerate(sheets, start=1)
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb_sheets}</sheets>"
            "</workbook>",
        )

        wb_rels = "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{wb_rels}"
            "</Relationships>",
        )

        for i, (_, cols, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _build_sheet_xml(cols, rows))

    return out.getvalue()


def export_minisectors_csv_bytes(
    db: TelemetryDB,
    *,
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = None,
) -> bytes:
    """Genera CSV (UTF-8 BOM) de mini-sectores/curvas vs rival y PB para SQL / Power BI / Looker Studio."""
    rows = db.get_minisectors_export_rows(
        track_name=track_name,
        car_name=car_name,
        session_id=session_id,
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=MINISECTORS_EXPORT_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def export_to_xlsx_bytes(
    db: TelemetryDB,
    *,
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = None,
    valid_only: bool = False,
) -> bytes:
    """Genera un libro Excel .xlsx con modelo estrella: Laps_Fact, Sessions_Dim, Track_Car_Summary y MiniSectors_Fact."""
    raw_laps = db.get_laps_export_rows(
        track_name=track_name,
        car_name=car_name,
        session_id=session_id,
        valid_only=valid_only,
    )
    laps_fact = enrich_lap_rows(db, raw_laps)
    sessions_dim = db.list_sessions(limit=500)
    summary_rows = db.get_track_car_summary_rows()
    minisectors_fact = db.get_minisectors_export_rows(
        track_name=track_name,
        car_name=car_name,
        session_id=session_id,
    )

    return build_xlsx_workbook_bytes(
        [
            ("Laps_Fact", LAPS_EXPORT_COLUMNS, laps_fact),
            ("Sessions_Dim", SESSIONS_EXPORT_COLUMNS, sessions_dim),
            ("Track_Car_Summary", SUMMARY_EXPORT_COLUMNS, summary_rows),
            ("MiniSectors_Fact", MINISECTORS_EXPORT_COLUMNS, minisectors_fact),
        ]
    )


def export_files(
    db_path: str | Path = DEFAULT_DB_PATH,
    out_dir: str | Path = "data/exports",
    fmt: str = "both",
    *,
    track_name: str | None = None,
    car_name: str | None = None,
    session_id: int | None = None,
    valid_only: bool = False,
) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    db = TelemetryDB(db_path)
    created: list[Path] = []
    try:
        if fmt in ("csv", "both"):
            csv_file = out_path / "telemetry_laps.csv"
            csv_file.write_bytes(
                export_to_csv_bytes(
                    db,
                    track_name=track_name,
                    car_name=car_name,
                    session_id=session_id,
                    valid_only=valid_only,
                )
            )
            created.append(csv_file)
            ms_csv_file = out_path / "telemetry_minisectors.csv"
            ms_csv_file.write_bytes(
                export_minisectors_csv_bytes(
                    db,
                    track_name=track_name,
                    car_name=car_name,
                    session_id=session_id,
                )
            )
            created.append(ms_csv_file)
        if fmt in ("xlsx", "both"):
            xlsx_file = out_path / "telemetry_report.xlsx"
            xlsx_file.write_bytes(
                export_to_xlsx_bytes(
                    db,
                    track_name=track_name,
                    car_name=car_name,
                    session_id=session_id,
                    valid_only=valid_only,
                )
            )
            created.append(xlsx_file)
    finally:
        db.close()
    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exporta data/telemetry.db a CSV y/o Excel (.xlsx) para SQL, Looker Studio y Power BI."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Ruta a telemetry.db")
    parser.add_argument("--out-dir", default="data/exports", help="Carpeta de salida")
    parser.add_argument("--format", choices=("csv", "xlsx", "both"), default="both")
    parser.add_argument("--track", default=None, help="Filtrar por circuito")
    parser.add_argument("--car", default=None, help="Filtrar por auto")
    parser.add_argument("--session-id", type=int, default=None, help="Filtrar por ID de sesión")
    parser.add_argument("--valid-only", action="store_true", help="Solo vueltas limpias/válidas")
    args = parser.parse_args(argv)

    files = export_files(
        db_path=args.db,
        out_dir=args.out_dir,
        fmt=args.format,
        track_name=args.track,
        car_name=args.car,
        session_id=args.session_id,
        valid_only=args.valid_only,
    )
    for f in files:
        print(f"[Export OK] {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
