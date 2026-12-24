"""Overlay visual transparente de Rival adelante y Mini-sectores en vivo (PyQt6).

Muestra en tiempo real:
- Piloto rival de la misma clase adelante, gap y ganancia/pérdida por vuelta.
- Deltas por sector (S1 / S2 / S3) contra el rival.
- Barra de 12 mini-sectores (tramos/curvas) coloreados verde/amarillo/rojo contra el rival o tu PB,
  resaltando el tramo actual en pista.
- Peor tramo actual con pérdida en segundos y diferencia de velocidad mínima en vértice (Vmin).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
)

from src.overlay_layout import (
    DEFAULT_LAYOUT_PATH,
    MovableOverlayWindow,
    OverlayEditController,
)
from src.tire_monitor import TelemetrySnapshot, TireMonitor

COLOR_GREEN = "#22c55e"
COLOR_YELLOW = "#facc15"
COLOR_RED = "#ef4444"
COLOR_NEUTRAL = "#64748b"
COLOR_MUTED = "#94a3b8"
COLOR_EMPTY_BG = "rgba(30, 41, 59, 175)"

NUM_MINISECTORS = 12


def format_lap_time_short(seconds: float | None) -> str:
    if seconds is None or seconds <= 0.0:
        return "--:--.--"
    mins = int(seconds // 60)
    rem = seconds - (mins * 60)
    return f"{mins}:{rem:05.2f}"


def format_signed_delta(delta_s: float | None) -> str:
    if delta_s is None:
        return "--"
    sign = "+" if delta_s >= 0.0 else ""
    return f"{sign}{delta_s:.2f}s"


def classify_minisector_delta(delta_s: float | None) -> tuple[str, str]:
    """Devuelve (color_fondo, color_texto) según ganancia/pérdida en el mini-sector."""
    if delta_s is None:
        return COLOR_EMPTY_BG, COLOR_MUTED
    if delta_s <= -0.03:
        return COLOR_GREEN, "#0f172a"
    if delta_s <= 0.03:
        return COLOR_NEUTRAL, "#f8fafc"
    if delta_s <= 0.12:
        return COLOR_YELLOW, "#0f172a"
    return COLOR_RED, "#ffffff"


def delta_text_color(delta_s: float | None, threshold: float = 0.03) -> str:
    if delta_s is None:
        return COLOR_MUTED
    if delta_s <= -threshold:
        return COLOR_GREEN
    if delta_s >= threshold:
        return COLOR_RED
    return "#e2e8f0"


class RivalOverlayWindow(MovableOverlayWindow):
    """Overlay compacto de comparación contra rival adelante y barra en vivo de 12 mini-sectores."""

    CARD_OBJECT_NAME = "rivalOverlayCard"

    def __init__(
        self,
        monitor: TireMonitor | None = None,
        *,
        poll_monitor: bool = False,
        refresh_ms: int = 350,
        position: tuple[int, int] | None = None,
        layout_path: Path | str = DEFAULT_LAYOUT_PATH,
        locked: bool = True,
    ) -> None:
        super().__init__(
            overlay_key="rival",
            position=position,
            layout_path=layout_path,
            locked=locked,
        )
        self.monitor = monitor
        self.poll_monitor = poll_monitor

        self.setWindowTitle("LMU Rival & Mini-Sectors Overlay")
        self._build_ui()
        self.move(self._initial_position[0], self._initial_position[1])
        self.adjustSize()

        if self.monitor is not None:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self.refresh)
            self._timer.start(refresh_ms)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setObjectName(self.CARD_OBJECT_NAME)
        outer.addWidget(card)
        drag_hint = self._register_card(card)

        root = QVBoxLayout(card)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        root.addWidget(drag_hint)

        # Cabecera: Badge RIVAL / VS PB + nombre/gap
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.lbl_badge = QLabel(" VS PB ")
        self.lbl_badge.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        self.lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_badge.setFixedHeight(20)
        self._apply_badge("IDLE")

        self.lbl_rival = QLabel("ESPERANDO LMU")
        self.lbl_rival.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_rival.setStyleSheet("color: #cbd5e1; background: transparent;")
        self.lbl_rival.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        header.addWidget(self.lbl_badge)
        header.addStretch()
        header.addWidget(self.lbl_rival)
        root.addLayout(header)

        # Fila de ritmo por vuelta y sectores S1 / S2 / S3
        sector_row = QHBoxLayout()
        sector_row.setContentsMargins(0, 0, 0, 0)
        sector_row.setSpacing(5)

        self.lbl_pace = QLabel("ΔV: --")
        self.lbl_pace.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self.lbl_pace.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
        sector_row.addWidget(self.lbl_pace)
        sector_row.addStretch()

        self.sector_labels: dict[str, QLabel] = {}
        for sec in ("S1", "S2", "S3"):
            lbl = QLabel(f"{sec} --")
            lbl.setFont(QFont("Consolas", 8, QFont.Weight.DemiBold))
            lbl.setStyleSheet(
                f"""
                QLabel {{
                    color: {COLOR_MUTED};
                    background-color: {COLOR_EMPTY_BG};
                    border: 1px solid rgba(148, 163, 184, 70);
                    border-radius: 4px;
                    padding: 1px 4px;
                }}
                """
            )
            self.sector_labels[sec] = lbl
            sector_row.addWidget(lbl)
        root.addLayout(sector_row)

        # Barra de 12 mini-sectores (tramos/curvas)
        ms_frame = QFrame()
        ms_frame.setObjectName("minisectorStrip")
        ms_frame.setStyleSheet(
            """
            QFrame#minisectorStrip {
                background-color: rgba(15, 23, 42, 160);
                border: 1px solid rgba(148, 163, 184, 65);
                border-radius: 6px;
            }
            """
        )
        ms_layout = QHBoxLayout(ms_frame)
        ms_layout.setContentsMargins(4, 4, 4, 4)
        ms_layout.setSpacing(2)

        self.ms_cells: dict[int, QLabel] = {}
        for idx in range(1, NUM_MINISECTORS + 1):
            cell = QLabel(str(idx))
            cell.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
            cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell.setFixedSize(19, 20)
            self._style_ms_cell(cell, COLOR_EMPTY_BG, COLOR_MUTED, active=False)
            self.ms_cells[idx] = cell
            ms_layout.addWidget(cell)
        root.addWidget(ms_frame)

        # Pie: peor tramo y diferencia de Vmin
        self.lbl_footer = QLabel("Completá 1 vuelta para ver mini-sectores")
        self.lbl_footer.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_footer.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
        root.addWidget(self.lbl_footer)

    def _apply_badge(self, mode: str) -> None:
        styles = {
            "RIVAL": ("#0ea5e9", "#0f172a", "RIVAL"),
            "PB": ("#10b981", "#0f172a", "VS PB"),
            "IDLE": ("#475569", "#f8fafc", "TRAMOS"),
        }
        bg, fg, text = styles.get(mode, styles["IDLE"])
        self.lbl_badge.setText(f" {text} ")
        self.lbl_badge.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg};
                color: {fg};
                border-radius: 4px;
                padding: 1px 6px;
            }}
            """
        )

    @staticmethod
    def _style_ms_cell(cell: QLabel, bg: str, fg: str, *, active: bool) -> None:
        border = "2px solid #f8fafc" if active else "1px solid rgba(148, 163, 184, 55)"
        cell.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg};
                color: {fg};
                border: {border};
                border-radius: 3px;
            }}
            """
        )

    def _update_sector_label(self, sec: str, delta_s: float | None) -> None:
        lbl = self.sector_labels[sec]
        color = delta_text_color(delta_s)
        txt = f"{sec} {format_signed_delta(delta_s)}" if delta_s is not None else f"{sec} --"
        lbl.setText(txt)
        lbl.setStyleSheet(
            f"""
            QLabel {{
                color: {color};
                background-color: {COLOR_EMPTY_BG};
                border: 1px solid rgba(148, 163, 184, 70);
                border-radius: 4px;
                padding: 1px 4px;
            }}
            """
        )

    def apply_snapshot(self, snap: TelemetrySnapshot | None) -> None:
        if snap is None or not snap.connected:
            self._apply_badge("IDLE")
            self.lbl_rival.setText("ESPERANDO LMU")
            self.lbl_pace.setText("ΔV: --")
            self.lbl_pace.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            for sec in ("S1", "S2", "S3"):
                self._update_sector_label(sec, None)
            for cell in self.ms_cells.values():
                self._style_ms_cell(cell, COLOR_EMPTY_BG, COLOR_MUTED, active=False)
            self.lbl_footer.setText("Sin telemetría activa")
            self.lbl_footer.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            return

        has_rival = bool(snap.rival_ahead_name)
        if has_rival:
            self._apply_badge("RIVAL")
            rname = str(snap.rival_ahead_name or "")
            short_name = rname if len(rname) <= 13 else rname[:12] + "…"
            if snap.in_pits_ahead:
                self.lbl_rival.setText(f"{short_name} · PIT")
            elif snap.gap_ahead_s is not None:
                self.lbl_rival.setText(f"{short_name} · +{snap.gap_ahead_s:.2f}s")
            else:
                self.lbl_rival.setText(short_name)
        else:
            self._apply_badge("PB")
            if snap.best_lap_time and snap.best_lap_time > 10.0:
                self.lbl_rival.setText(f"SOLO · PB {format_lap_time_short(snap.best_lap_time)}")
            else:
                self.lbl_rival.setText(f"SOLO · V{snap.lap_number}")

        # Ritmo última vuelta vs rival o vs PB
        lap_delta: float | None = None
        pace_prefix = "ΔV"
        if (
            has_rival
            and snap.last_lap_time > 10.0
            and snap.last_lap_ahead_s is not None
            and snap.last_lap_ahead_s > 10.0
        ):
            lap_delta = round(snap.last_lap_time - snap.last_lap_ahead_s, 2)
            pace_prefix = "vsR"
        elif (
            snap.last_lap_time > 10.0
            and snap.best_lap_time is not None
            and snap.best_lap_time > 10.0
        ):
            lap_delta = round(snap.last_lap_time - snap.best_lap_time, 2)
            pace_prefix = "vsPB"

        self.lbl_pace.setText(f"{pace_prefix}: {format_signed_delta(lap_delta)}")
        self.lbl_pace.setStyleSheet(
            f"color: {delta_text_color(lap_delta)}; background: transparent;"
        )

        # Sectores S1 / S2 / S3 vs rival
        sec_deltas = snap.sector_delta_ahead or {}
        for sec in ("S1", "S2", "S3"):
            val = sec_deltas.get(sec)
            self._update_sector_label(sec, float(val) if val is not None else None)

        # Barra de 12 mini-sectores (en vivo o última vuelta completada)
        records = snap.live_minisectors or snap.last_lap_minisectors
        rec_by_idx: dict[int, dict[str, Any]] = {}
        for rec in records:
            idx = rec.get("minisector_idx")
            if isinstance(idx, int):
                rec_by_idx[idx] = rec  # type: ignore[assignment]

        use_rival_ref = has_rival and any(
            r.get("delta_vs_rival_s") is not None for r in rec_by_idx.values()
        )
        delta_key = "delta_vs_rival_s" if use_rival_ref else "delta_vs_pb_s"

        worst_rec: dict[str, Any] | None = None
        worst_delta: float = -999.0
        any_measured = False

        for idx in range(1, NUM_MINISECTORS + 1):
            rec = rec_by_idx.get(idx)
            delta_val: float | None = None
            if rec is not None:
                raw_d = rec.get(delta_key)
                if raw_d is not None:
                    delta_val = float(raw_d)
                    any_measured = True
                    if delta_val > worst_delta:
                        worst_delta = delta_val
                        worst_rec = rec
            bg, fg = classify_minisector_delta(delta_val)
            self._style_ms_cell(
                self.ms_cells[idx],
                bg,
                fg,
                active=(snap.current_minisector_idx == idx),
            )

        # Pie de diagnóstico
        if not any_measured:
            if has_rival:
                self.lbl_footer.setText("Midiendo mini-sectores vs rival...")
            else:
                self.lbl_footer.setText("Completá 1 vuelta para comparar vs PB")
            self.lbl_footer.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
        elif worst_rec is not None and worst_delta > 0.03:
            idx = int(worst_rec["minisector_idx"])
            ref_lbl = "rival" if use_rival_ref else "PB"
            vmin_txt = ""
            if use_rival_ref and worst_rec.get("vmin_diff_vs_rival_kmh") is not None:
                vdiff = float(worst_rec["vmin_diff_vs_rival_kmh"])
                sign = "+" if vdiff >= 0 else ""
                vmin_txt = f" · Vmin {sign}{vdiff:.0f} km/h"
            elif worst_rec.get("player_vmin_kmh") is not None:
                vmin_txt = f" · Vmin {float(worst_rec['player_vmin_kmh']):.0f} km/h"
            self.lbl_footer.setText(f"Peor T{idx}: +{worst_delta:.2f}s vs {ref_lbl}{vmin_txt}")
            self.lbl_footer.setStyleSheet(
                f"color: {COLOR_RED if worst_delta > 0.12 else COLOR_YELLOW}; background: transparent;"
            )
        else:
            ref_lbl = "rival" if use_rival_ref else "PB"
            self.lbl_footer.setText(f"Ritmo sólido vs {ref_lbl} · sin pérdidas")
            self.lbl_footer.setStyleSheet(f"color: {COLOR_GREEN}; background: transparent;")

    def refresh(self) -> None:
        if self.monitor is None:
            return
        snap = self.monitor.poll() if self.poll_monitor else self.monitor.get_latest_snapshot()
        self.apply_snapshot(snap)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overlay transparente de Rival adelante y 12 Mini-sectores en vivo."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Muestra el overlay con datos simulados sin necesidad de abrir LMU.",
    )
    parser.add_argument(
        "--unlocked",
        action="store_true",
        help="Inicia el overlay desbloqueado para poder arrastrarlo de inmediato.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv)

    if args.demo:
        window = RivalOverlayWindow(monitor=None, locked=not args.unlocked)
        demo_ms = tuple(
            {
                "minisector_idx": i,
                "delta_vs_rival_s": d,
                "delta_vs_pb_s": d,
                "player_vmin_kmh": 92.0,
                "vmin_diff_vs_rival_kmh": -6.0 if d > 0.12 else 1.5,
            }
            for i, d in enumerate(
                [-0.08, -0.02, 0.06, 0.24, -0.05, 0.01, 0.15, -0.11, 0.04, -0.04, 0.09, -0.01],
                start=1,
            )
        )
        demo_snap = TelemetrySnapshot(
            timestamp=0.0,
            connected=True,
            driver_name="Demo",
            vehicle_name="Porsche 911 GT3 R",
            lap_number=4,
            in_pits=False,
            last_lap_time=138.42,
            gap_ahead=1.35,
            fuel_liters=45.0,
            compound="Medium",
            rival_ahead_name="M. Verstappen",
            gap_ahead_s=1.35,
            last_lap_ahead_s=138.18,
            sector_delta_ahead={"S1": -0.06, "S2": 0.24, "S3": 0.06},
            live_minisectors=demo_ms,
            current_minisector_idx=7,
        )
        window.apply_snapshot(demo_snap)
        controller = OverlayEditController([window])
        window.show()
        _ = controller
        return int(app.exec())

    monitor = TireMonitor()
    window = RivalOverlayWindow(monitor=monitor, poll_monitor=True, locked=not args.unlocked)
    controller = OverlayEditController([window])
    window.show()
    _ = controller
    try:
        return int(app.exec())
    finally:
        monitor.close()


if __name__ == "__main__":
    raise SystemExit(main())
