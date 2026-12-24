"""Overlay visual transparente de neumáticos en tiempo real (PyQt6).

Se muestra siempre encima del juego sin capturar clics ni foco. Puede consumir
el TireMonitor compartido desde src/race_engineer.py (sin duplicar la lectura
de LMU_Data) o ejecutarse de forma independiente con `python -m src.tire_overlay`.
"""

from __future__ import annotations

from pathlib import Path
import sys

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

from src.overlay_layout import (
    DEFAULT_LAYOUT_PATH,
    MovableOverlayWindow,
    OverlayEditController,
)
from src.tire_monitor import (
    WHEEL_NAMES,
    TelemetrySnapshot,
    TireMonitor,
    WheelState,
    is_valid_wear_pct,
)

COLOR_GREEN = "#22c55e"
COLOR_YELLOW = "#facc15"
COLOR_RED = "#ef4444"
COLOR_MUTED = "#94a3b8"

COMPOUND_STYLES: dict[str, tuple[str, str]] = {
    "Soft": ("#ef4444", "#ffffff"),
    "Medium": ("#facc15", "#0f172a"),
    "Hard": ("#f8fafc", "#0f172a"),
    "Wet": ("#38bdf8", "#0f172a"),
    "Unknown": ("#475569", "#f8fafc"),
}


def wear_color(wear_pct: float | None) -> str:
    """Código de color dinámico: verde > 70%, amarillo 45-70%, rojo < 45%."""
    if not is_valid_wear_pct(wear_pct, allow_zero=True):
        return COLOR_MUTED
    assert wear_pct is not None
    if wear_pct > 70.0:
        return COLOR_GREEN
    if wear_pct >= 45.0:
        return COLOR_YELLOW
    return COLOR_RED


class WheelTile(QFrame):
    """Tarjeta compacta para una rueda (etiqueta, % vida útil y °C)."""

    def __init__(self, wheel_name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.wheel_name = wheel_name
        self.setObjectName("wheelTile")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(4)

        self.lbl_name = QLabel(wheel_name)
        self.lbl_name.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        self.lbl_name.setStyleSheet("color: #cbd5e1; background: transparent;")

        self.lbl_temp = QLabel("--°C")
        self.lbl_temp.setFont(QFont("Consolas", 8, QFont.Weight.DemiBold))
        self.lbl_temp.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_temp.setStyleSheet("color: #e2e8f0; background: transparent;")

        top_row.addWidget(self.lbl_name)
        top_row.addStretch()
        top_row.addWidget(self.lbl_temp)

        self.lbl_wear = QLabel("--%")
        self.lbl_wear.setFont(QFont("Consolas", 13, QFont.Weight.Bold))
        self.lbl_wear.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_wear.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")

        layout.addLayout(top_row)
        layout.addWidget(self.lbl_wear)

        self._apply_border(COLOR_MUTED, overheating=False)

    def _apply_border(self, color_hex: str, overheating: bool) -> None:
        bg = "rgba(127, 29, 29, 150)" if overheating else "rgba(30, 41, 59, 175)"
        self.setStyleSheet(
            f"""
            QFrame#wheelTile {{
                background-color: {bg};
                border: 1.5px solid {color_hex};
                border-radius: 6px;
            }}
            """
        )

    def update_state(self, state: WheelState | None) -> None:
        if state is None:
            self.lbl_wear.setText("--%")
            self.lbl_wear.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            self.lbl_temp.setText("--°C")
            self.lbl_temp.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            self._apply_border(COLOR_MUTED, overheating=False)
            return

        has_valid_wear = is_valid_wear_pct(state.wear_pct, allow_zero=state.flat)
        color = wear_color(state.wear_pct) if has_valid_wear else COLOR_MUTED
        wear_txt = f"{state.wear_pct:.0f}%" if has_valid_wear and state.wear_pct is not None else "--%"
        self.lbl_wear.setText(wear_txt)
        self.lbl_wear.setStyleSheet(f"color: {color}; background: transparent;")

        if state.temp_c is not None:
            temp_txt = f"{state.temp_c:.0f}°C"
            temp_color = COLOR_RED if state.overheating else "#e2e8f0"
        else:
            temp_txt = "--°C"
            temp_color = COLOR_MUTED

        self.lbl_temp.setText(temp_txt)
        self.lbl_temp.setStyleSheet(f"color: {temp_color}; background: transparent;")
        self._apply_border(COLOR_RED if state.overheating else color, overheating=state.overheating)


class TireOverlayWindow(MovableOverlayWindow):
    """Ventana overlay compacta, semitransparente, click-through y arrastrable con Ctrl+Alt+M."""

    CARD_OBJECT_NAME = "overlayCard"

    def __init__(
        self,
        monitor: TireMonitor,
        poll_monitor: bool = False,
        refresh_ms: int = 250,
        position: tuple[int, int] | None = None,
        *,
        layout_path: Path | str = DEFAULT_LAYOUT_PATH,
        locked: bool = True,
    ):
        super().__init__(
            overlay_key="tire",
            position=position,
            layout_path=layout_path,
            locked=locked,
        )
        self.monitor = monitor
        self.poll_monitor = poll_monitor

        self.setWindowTitle("LMU Tire Monitor Overlay")

        self._build_ui()
        self.move(self._initial_position[0], self._initial_position[1])
        self.adjustSize()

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

        # Cabecera: Compuesto activo + vuelta actual
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        self.lbl_compound = QLabel("UNKNOWN")
        self.lbl_compound.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        self.lbl_compound.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_compound.setFixedHeight(20)
        self._apply_compound_badge("Unknown")

        self.lbl_lap = QLabel("ESPERANDO LMU")
        self.lbl_lap.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_lap.setStyleSheet("color: #cbd5e1; background: transparent;")
        self.lbl_lap.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        header.addWidget(self.lbl_compound)
        header.addStretch()
        header.addWidget(self.lbl_lap)
        root.addLayout(header)

        # Grilla 2x2: FL, FR, RL, RR
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        self.tiles: dict[str, WheelTile] = {}
        positions = {"FL": (0, 0), "FR": (0, 1), "RL": (1, 0), "RR": (1, 1)}
        for w_name in WHEEL_NAMES:
            tile = WheelTile(w_name)
            tile.setFixedSize(96, 52)
            self.tiles[w_name] = tile
            row, col = positions[w_name]
            grid.addWidget(tile, row, col)
        root.addLayout(grid)

        # Pie: rueda crítica y vueltas estimadas restantes
        self.lbl_footer = QLabel("Crítica: -- · Calculando...")
        self.lbl_footer.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        self.lbl_footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_footer.setStyleSheet("color: #cbd5e1; background: transparent;")
        root.addWidget(self.lbl_footer)

    def _apply_compound_badge(self, compound: str) -> None:
        bg, fg = COMPOUND_STYLES.get(compound, COMPOUND_STYLES["Unknown"])
        label = compound.upper() if compound != "Unknown" else "N/A"
        self.lbl_compound.setText(f" {label} ")
        self.lbl_compound.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg};
                color: {fg};
                border-radius: 4px;
                padding: 1px 6px;
            }}
            """
        )

    def apply_snapshot(self, snap: TelemetrySnapshot | None) -> None:
        if snap is None or not snap.connected:
            self._apply_compound_badge("Unknown")
            self.lbl_lap.setText("ESPERANDO LMU")
            for tile in self.tiles.values():
                tile.update_state(None)
            self.lbl_footer.setText("Sin telemetría activa")
            self.lbl_footer.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")
            return

        self._apply_compound_badge(snap.compound)
        pit_tag = " · PIT" if snap.in_pits else ""
        self.lbl_lap.setText(f"V{snap.lap_number}{pit_tag}")

        for w_name in WHEEL_NAMES:
            self.tiles[w_name].update_state(snap.wheels.get(w_name))

        crit_ws = snap.wheels.get(snap.critical_wheel) if snap.critical_wheel is not None else None
        allow_zero_crit = bool(
            crit_ws is not None
            and crit_ws.flat
            and (snap.clean_laps_recorded > 0 or snap.lap_number > 0)
        )
        has_valid_crit = (
            snap.critical_wheel is not None
            and is_valid_wear_pct(snap.critical_wear_pct, allow_zero=allow_zero_crit)
        )

        if has_valid_crit and snap.critical_wheel is not None:
            crit_color = wear_color(snap.critical_wear_pct)
            laps_rem = snap.critical_laps_remaining
            if laps_rem is None and crit_ws is not None:
                laps_rem = crit_ws.laps_remaining

            if laps_rem is not None:
                est_txt = f"~{laps_rem:.1f} v. rest."
            elif snap.critical_wear_pct is not None:
                est_txt = f"{snap.critical_wear_pct:.0f}% (midiendo vuelta)"
            else:
                est_txt = "midiendo..."
            self.lbl_footer.setText(f"Crítica {snap.critical_wheel}: {est_txt}")
            self.lbl_footer.setStyleSheet(f"color: {crit_color}; background: transparent;")
        else:
            self.lbl_footer.setText("Desgaste: sin lectura válida")
            self.lbl_footer.setStyleSheet(f"color: {COLOR_MUTED}; background: transparent;")

    def refresh(self) -> None:
        snap = self.monitor.poll() if self.poll_monitor else self.monitor.get_latest_snapshot()
        self.apply_snapshot(snap)


def run_overlay_app(
    monitor: TireMonitor | None = None,
    poll_monitor: bool = False,
    refresh_ms: int = 250,
    position: tuple[int, int] | None = None,
    *,
    show_setup_overlay: bool = False,
    show_rival_overlay: bool = False,
    session_mode: str = "AUTO",
    layout_path: Path | str = DEFAULT_LAYOUT_PATH,
    locked: bool = True,
) -> int:
    """Inicia el bucle Qt en el hilo principal con los overlays (neumáticos, setup y rival/mini-sectores)."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    active_monitor = monitor if monitor is not None else TireMonitor()
    should_poll = poll_monitor if monitor is not None else True

    window = TireOverlayWindow(
        monitor=active_monitor,
        poll_monitor=should_poll,
        refresh_ms=refresh_ms,
        position=position,
        layout_path=layout_path,
        locked=locked,
    )
    window.show()
    windows: list[MovableOverlayWindow] = [window]

    setup_window = None
    if show_setup_overlay:
        from src.setup_overlay import SetupOverlayWindow

        setup_pos = (position[0], position[1] + 190) if position is not None else None
        setup_window = SetupOverlayWindow(
            monitor=active_monitor,
            poll_monitor=False,
            session_mode=session_mode,
            position=setup_pos,
            layout_path=layout_path,
            locked=locked,
        )
        setup_window.show()
        windows.append(setup_window)

    rival_window = None
    if show_rival_overlay:
        from src.rival_overlay import RivalOverlayWindow

        rival_pos = (position[0], position[1] + 410) if position is not None else None
        rival_window = RivalOverlayWindow(
            monitor=active_monitor,
            poll_monitor=False,
            position=rival_pos,
            layout_path=layout_path,
            locked=locked,
        )
        rival_window.show()
        windows.append(rival_window)

    edit_controller = OverlayEditController(windows)
    _ = edit_controller

    try:
        return int(app.exec())
    finally:
        if rival_window is not None:
            rival_window.close()
        if setup_window is not None:
            setup_window.close()
        if monitor is None:
            active_monitor.close()


if __name__ == "__main__":
    raise SystemExit(run_overlay_app())
