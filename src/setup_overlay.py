"""Overlay visual transparente de Setup recomendado (Qualy / Carrera) en tiempo real (PyQt6).

Comparte el mismo estilo que src/tire_overlay.py (siempre encima del juego, semitransparente
y click-through) y muestra de un vistazo qué ajustar en Electrónica y Aerodinámica.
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
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from src.fuelcalculator import calculate_recommended_fuel_load
from src.overlay_layout import (
    DEFAULT_LAYOUT_PATH,
    MovableOverlayWindow,
    OverlayEditController,
)
from src.setup_advisor import generate_setup_advice
from src.tire_monitor import TelemetrySnapshot, TireMonitor

COLOR_OK = "#22c55e"
COLOR_WARN = "#facc15"
COLOR_ALERT = "#ef4444"
COLOR_MUTED = "#94a3b8"

LEVEL_COLORS: dict[str, str] = {
    "ok": COLOR_OK,
    "warn": COLOR_WARN,
    "alert": COLOR_ALERT,
}

MODE_STYLES: dict[str, tuple[str, str]] = {
    "PRACTICE": ("#10b981", "#0f172a"),
    "QUALY": ("#a855f7", "#ffffff"),
    "WARMUP": ("#f59e0b", "#0f172a"),
    "RACE": ("#0ea5e9", "#0f172a"),
    "AUTO": ("#475569", "#f8fafc"),
}

MODE_LABELS: dict[str, str] = {
    "PRACTICE": "PRÁCTICA",
    "QUALY": "QUALY",
    "WARMUP": "WARMUP",
    "RACE": "CARRERA",
    "AUTO": "AUTO",
}


class SetupTile(QFrame):
    """Tarjeta compacta para un parámetro de setup (TC, ABS/BB, Engine Map o Ala Trasera)."""

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("setupTile")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)

        self.lbl_title = QLabel(title)
        self.lbl_title.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        self.lbl_title.setStyleSheet("color: #94a3b8; background: transparent;")

        self.lbl_value = QLabel("--")
        self.lbl_value.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        self.lbl_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_value.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_value)

        self._apply_border(COLOR_MUTED, alert=False)

    def _apply_border(self, color_hex: str, alert: bool) -> None:
        bg = "rgba(127, 29, 29, 145)" if alert else "rgba(30, 41, 59, 175)"
        self.setStyleSheet(
            f"""
            QFrame#setupTile {{
                background-color: {bg};
                border: 1.5px solid {color_hex};
                border-radius: 6px;
            }}
            """
        )

    def update_card(self, label: str, value: str, level: str = "ok") -> None:
        color = LEVEL_COLORS.get(level, COLOR_MUTED)
        self.lbl_title.setText(label)
        self.lbl_value.setText(value)
        self.lbl_value.setStyleSheet(f"color: {color}; background: transparent;")
        self._apply_border(color, alert=(level == "alert"))


class SetupOverlayWindow(MovableOverlayWindow):
    """Ventana overlay compacta con recomendaciones de Setup para Qualy o Carrera."""

    CARD_OBJECT_NAME = "setupOverlayCard"

    def __init__(
        self,
        monitor: TireMonitor | None = None,
        *,
        poll_monitor: bool = False,
        session_mode: str = "AUTO",
        default_track: str = "Unknown",
        refresh_ms: int = 500,
        position: tuple[int, int] | None = None,
        layout_path: Path | str = DEFAULT_LAYOUT_PATH,
        locked: bool = True,
    ):
        super().__init__(
            overlay_key="setup",
            position=position,
            layout_path=layout_path,
            locked=locked,
        )
        self.monitor = monitor
        self.poll_monitor = poll_monitor
        norm_mode = (session_mode or "AUTO").strip().upper()
        self.session_mode = (
            norm_mode if norm_mode in ("AUTO", "PRACTICE", "QUALY", "WARMUP", "RACE") else "AUTO"
        )
        self.default_track = default_track
        self._fuel_used_per_lap_l: float | None = None
        self._fuel_margin_laps: float | None = None
        self._can_save_a_stop: bool = False
        self.last_fuel_summary: dict[str, Any] | None = None

        self.setWindowTitle("LMU Setup Advisor Overlay")

        self._build_ui()
        self.move(self._initial_position[0], self._initial_position[1])
        self.adjustSize()

        if self.monitor is not None:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self.refresh)
            self._timer.start(refresh_ms)

    def set_session_mode(self, mode: str) -> None:
        norm = (mode or "AUTO").strip().upper()
        self.session_mode = (
            norm if norm in ("AUTO", "PRACTICE", "QUALY", "WARMUP", "RACE") else "AUTO"
        )
        self._apply_mode_badge(self.session_mode)

    def set_fuel_context(
        self,
        *,
        fuel_used_per_lap_l: float | None = None,
        fuel_margin_laps: float | None = None,
        can_save_a_stop: bool = False,
    ) -> None:
        self._fuel_used_per_lap_l = fuel_used_per_lap_l
        self._fuel_margin_laps = fuel_margin_laps
        self._can_save_a_stop = can_save_a_stop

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

        # Cabecera: Badge QUALY / CARRERA + Circuito / Perfil Aero
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.lbl_mode = QLabel("CARRERA")
        self.lbl_mode.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        self.lbl_mode.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_mode.setFixedHeight(20)
        self._apply_mode_badge(self.session_mode)

        self.lbl_track = QLabel("SETUP · ESPERANDO")
        self.lbl_track.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_track.setStyleSheet("color: #cbd5e1; background: transparent;")
        self.lbl_track.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        header.addWidget(self.lbl_mode)
        header.addStretch()
        header.addWidget(self.lbl_track)
        root.addLayout(header)

        # Grilla 2x2: TC/SLIP, ABS/BB, ENGINE MAP, ALA TRAS.
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        self.tiles: dict[str, SetupTile] = {}
        tile_specs = [
            ("TC", "TC / SLIP", 0, 0),
            ("ABS_BB", "ABS / BB", 0, 1),
            ("MAP", "ENGINE MAP", 1, 0),
            ("WING", "ALA TRAS.", 1, 1),
        ]
        for key, title, row, col in tile_specs:
            tile = SetupTile(title)
            tile.setFixedSize(122, 48)
            self.tiles[key] = tile
            grid.addWidget(tile, row, col)
        root.addLayout(grid)

        # Franja de combustible en vivo: L/vuelta, vueltas restantes y litros recomendados a cargar
        fuel_box = QFrame()
        fuel_box.setObjectName("fuelStrip")
        fuel_box.setStyleSheet(
            """
            QFrame#fuelStrip {
                background-color: rgba(30, 41, 59, 175);
                border: 1px solid rgba(148, 163, 184, 80);
                border-radius: 6px;
            }
            """
        )
        fuel_layout = QVBoxLayout(fuel_box)
        fuel_layout.setContentsMargins(8, 4, 8, 4)
        fuel_layout.setSpacing(1)

        self.lbl_fuel_info = QLabel("FUEL: esperando consumo...")
        self.lbl_fuel_info.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        self.lbl_fuel_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_fuel_info.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
        fuel_layout.addWidget(self.lbl_fuel_info)

        self.lbl_fuel_load = QLabel("Cargar: -- L (+1v margen)")
        self.lbl_fuel_load.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_fuel_load.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_fuel_load.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
        fuel_layout.addWidget(self.lbl_fuel_load)

        root.addWidget(fuel_box)

        # Pie: diagnóstico de balance
        self.lbl_footer = QLabel("Balance: esperando telemetría...")
        self.lbl_footer.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_footer.setStyleSheet("color: #cbd5e1; background: transparent;")
        root.addWidget(self.lbl_footer)

    def _apply_mode_badge(self, mode: str) -> None:
        norm = (mode or "AUTO").strip().upper()
        bg, fg = MODE_STYLES.get(norm, MODE_STYLES["AUTO"])
        label = MODE_LABELS.get(norm, norm)
        self.lbl_mode.setText(f" {label} ")
        self.lbl_mode.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg};
                color: {fg};
                border-radius: 4px;
                padding: 1px 6px;
            }}
            """
        )

    def apply_advice(self, advice: dict[str, Any]) -> None:
        mode = advice.get("session_mode", self.session_mode)
        self._apply_mode_badge(mode)

        track = advice.get("track_name", "Unknown")
        aero = str(advice.get("aero_profile", "media")).upper()
        cond = str(advice.get("track_condition", "SECA")).upper()
        cond_tag = f" · {cond}" if cond in ("HÚMEDA", "MOJADA") else ""
        short_track = track if len(track) <= 16 else track[:14] + "…"
        self.lbl_track.setText(f"{short_track} · AERO {aero}{cond_tag}")

        cards = advice.get("overlay_cards", {})
        for key, tile in self.tiles.items():
            card_data = cards.get(key)
            if card_data:
                tile.update_card(
                    card_data.get("label", key),
                    card_data.get("value", "--"),
                    card_data.get("level", "ok"),
                )

        diag = advice.get("balance_diagnosis", "Balance equilibrado")
        if len(diag) > 42:
            diag = diag[:40] + "…"
        self.lbl_footer.setText(diag)

    def _update_fuel_panel(
        self,
        snap: TelemetrySnapshot | None,
        *,
        effective_mode: str = "RACE",
    ) -> dict[str, Any] | None:
        if snap is None or not snap.connected:
            self.last_fuel_summary = None
            self.lbl_fuel_info.setText("FUEL: -- L/v · -- v. rest.")
            self.lbl_fuel_info.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            self.lbl_fuel_load.setText("Cargar: -- L")
            self.lbl_fuel_load.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            return None

        effective_fpl = (
            self._fuel_used_per_lap_l
            if self._fuel_used_per_lap_l is not None
            else snap.avg_fuel_per_lap_l
        )
        avg_lap_time = snap.avg_lap_time_s or (
            snap.last_lap_time if snap.last_lap_time > 10.0 else None
        )
        fuel_info = calculate_recommended_fuel_load(
            fuel_remaining_liters=snap.fuel_liters,
            fuel_per_lap_liters=effective_fpl,
            tank_capacity_liters=snap.fuel_capacity_liters,
            avg_lap_time_sec=avg_lap_time,
            session_time_remaining_s=snap.session_time_remaining_s,
            session_laps_remaining=snap.session_laps_remaining,
            session_type=effective_mode,
            safety_margin_laps=1.0,
        )
        self.last_fuel_summary = fuel_info

        fpl = fuel_info["fuel_per_lap_liters"]
        laps_rem = fuel_info["laps_remaining_in_tank"]
        rec_total = fuel_info["recommended_total_fuel_liters"]
        to_add = fuel_info["fuel_to_add_liters"]

        if fpl is None or laps_rem is None or rec_total is None:
            self.lbl_fuel_info.setText(f"FUEL: {snap.fuel_liters:.1f}L · midiendo L/v")
            self.lbl_fuel_info.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            self.lbl_fuel_load.setText(fuel_info["overlay_label"])
            self.lbl_fuel_load.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            return fuel_info

        if laps_rem <= 2.0:
            info_color = COLOR_ALERT
        elif laps_rem <= 4.0:
            info_color = COLOR_WARN
        else:
            info_color = COLOR_OK

        self.lbl_fuel_info.setText(f"FUEL: {fpl:.2f} L/v · ~{laps_rem:.1f} v. rest.")
        self.lbl_fuel_info.setStyleSheet(f"color: {info_color}; background: transparent;")

        self.lbl_fuel_load.setText(fuel_info["overlay_label"])
        if fuel_info["session_type"] in ("PRACTICE", "WARMUP"):
            load_color = "#cbd5e1"
        elif to_add is not None and to_add > 0.0:
            load_color = COLOR_WARN
        else:
            load_color = COLOR_OK
        self.lbl_fuel_load.setStyleSheet(f"color: {load_color}; background: transparent;")

        return fuel_info

    def apply_snapshot(self, snap: TelemetrySnapshot | None) -> None:
        if snap is None or not snap.connected:
            self._apply_mode_badge(self.session_mode)
            self.lbl_track.setText("SETUP · ESPERANDO LMU")
            for key, tile in self.tiles.items():
                tile.update_card(tile.lbl_title.text(), "--", "muted")
            self._update_fuel_panel(None)
            self.lbl_footer.setText("Sin telemetría activa")
            return

        if self.session_mode == "AUTO":
            effective_mode = (
                snap.session_type if snap.session_type != "UNKNOWN" else "RACE"
            )
        else:
            effective_mode = self.session_mode

        fuel_info = self._update_fuel_panel(snap, effective_mode=effective_mode)
        effective_fpl = (
            self._fuel_used_per_lap_l
            if self._fuel_used_per_lap_l is not None
            else snap.avg_fuel_per_lap_l
        )
        effective_margin = (
            self._fuel_margin_laps
            if self._fuel_margin_laps is not None
            else (fuel_info["laps_remaining_in_tank"] if fuel_info else None)
        )

        wear_by_wheel = {
            w: snap.wheels[w].wear_pct if w in snap.wheels else None
            for w in ("FL", "FR", "RL", "RR")
        }
        temp_by_wheel = {
            w: snap.wheels[w].temp_c if w in snap.wheels else None
            for w in ("FL", "FR", "RL", "RR")
        }
        track = snap.track_name if snap.track_name != "Unknown" else self.default_track

        advice = generate_setup_advice(
            track_name=track,
            car_name=snap.vehicle_name or None,
            wear_by_wheel=wear_by_wheel,
            temp_by_wheel=temp_by_wheel,
            fuel_used_per_lap_l=effective_fpl,
            fuel_margin_laps=effective_margin,
            can_save_a_stop=self._can_save_a_stop,
            session_mode=effective_mode,
        )
        advice["track_condition"] = snap.track_condition
        self.apply_advice(advice)

    def refresh(self) -> None:
        if self.monitor is None:
            return
        snap = self.monitor.poll() if self.poll_monitor else self.monitor.get_latest_snapshot()
        self.apply_snapshot(snap)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay transparente de Setup recomendado (Qualy / Carrera).")
    parser.add_argument(
        "--mode",
        choices=("auto", "practice", "qualy", "warmup", "race"),
        default="auto",
        help="Modo de sesión (por defecto 'auto', detectado desde LMU; o override manual).",
    )
    parser.add_argument(
        "--track",
        default="Spa",
        help="Circuito por defecto si aún no llegó por telemetría (o para --demo).",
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
        window = SetupOverlayWindow(
            monitor=None,
            session_mode=args.mode.upper(),
            default_track=args.track,
            locked=not args.unlocked,
        )
        demo_advice = generate_setup_advice(
            track_name=args.track,
            car_name="Ferrari 499P",
            wear_by_wheel={"FL": 84.0, "FR": 82.0, "RL": 70.0, "RR": 68.0},
            temp_by_wheel={"FL": 89.0, "FR": 90.0, "RL": 103.0, "RR": 102.0},
            fuel_used_per_lap_l=2.85,
            fuel_margin_laps=1.2 if args.mode == "race" else None,
            session_mode=args.mode.upper(),
        )
        window.apply_advice(demo_advice)
        controller = OverlayEditController([window])
        window.show()
        _ = controller
        return int(app.exec())

    monitor = TireMonitor()
    window = SetupOverlayWindow(
        monitor=monitor,
        poll_monitor=True,
        session_mode=args.mode.upper(),
        default_track=args.track,
        locked=not args.unlocked,
    )
    controller = OverlayEditController([window])
    window.show()
    _ = controller
    try:
        return int(app.exec())
    finally:
        monitor.close()


if __name__ == "__main__":
    raise SystemExit(main())
