"""Utilidades compartidas para overlays PyQt6: arrastre, bloqueo click-through y persistencia de posición."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys
from typing import Iterable

from PyQt6.QtCore import QObject, QPoint, Qt, QTimer
from PyQt6.QtGui import QFont, QMouseEvent
from PyQt6.QtWidgets import QFrame, QLabel, QWidget

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAYOUT_PATH = PROJECT_ROOT / "data" / "overlay_layout.json"

DEFAULT_OVERLAY_POSITIONS: dict[str, tuple[int, int]] = {
    "tire": (24, 24),
    "setup": (24, 214),
    "rival": (24, 434),
}

# Códigos virtuales de Windows para Ctrl + Alt + M
_VK_CONTROL = 0x11
_VK_MENU = 0x12  # Alt
_VK_M = 0x4D


def load_overlay_positions(
    path: Path | str = DEFAULT_LAYOUT_PATH,
) -> dict[str, tuple[int, int]]:
    """Carga posiciones guardadas de overlays; cae en valores por defecto si el archivo no existe."""
    positions = dict(DEFAULT_OVERLAY_POSITIONS)
    layout_path = Path(path)
    if not layout_path.exists():
        return positions
    try:
        raw = json.loads(layout_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key, coords in raw.items():
                if (
                    isinstance(key, str)
                    and isinstance(coords, (list, tuple))
                    and len(coords) == 2
                    and isinstance(coords[0], (int, float))
                    and isinstance(coords[1], (int, float))
                ):
                    positions[key] = (int(coords[0]), int(coords[1]))
    except (OSError, ValueError, TypeError):
        pass
    return positions


def save_overlay_position(
    overlay_key: str,
    x: int,
    y: int,
    path: Path | str = DEFAULT_LAYOUT_PATH,
) -> None:
    """Guarda la posición (x, y) de un overlay en JSON conservando las demás claves."""
    layout_path = Path(path)
    current: dict[str, list[int]] = {}
    if layout_path.exists():
        try:
            raw = json.loads(layout_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(k, str) and isinstance(v, (list, tuple)) and len(v) == 2:
                        current[k] = [int(v[0]), int(v[1])]
        except (OSError, ValueError, TypeError):
            current = {}

    current[str(overlay_key)] = [int(x), int(y)]
    try:
        layout_path.parent.mkdir(parents=True, exist_ok=True)
        layout_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    except OSError:
        pass


class MovableOverlayWindow(QWidget):
    """Ventana overlay base con modo bloqueado (click-through) y modo mover (arrastrable)."""

    CARD_OBJECT_NAME = "overlayCard"

    def __init__(
        self,
        *,
        overlay_key: str,
        position: tuple[int, int] | None = None,
        layout_path: Path | str = DEFAULT_LAYOUT_PATH,
        locked: bool = True,
    ) -> None:
        super().__init__()
        self.overlay_key = overlay_key
        self.layout_path = Path(layout_path)
        self._locked: bool = bool(locked)
        self._drag_offset: QPoint | None = None
        self._card_frame: QFrame | None = None
        self._drag_hint_label: QLabel | None = None

        saved = load_overlay_positions(self.layout_path)
        self._initial_position = (
            position
            if position is not None
            else saved.get(overlay_key, DEFAULT_OVERLAY_POSITIONS.get(overlay_key, (24, 24)))
        )

        self._apply_window_flags(locked=self._locked, reshow=False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    @property
    def is_locked(self) -> bool:
        return self._locked

    def _apply_window_flags(self, *, locked: bool, reshow: bool) -> None:
        was_visible = self.isVisible()
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if locked:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        if reshow and was_visible:
            self.show()

    def _register_card(self, card: QFrame) -> QLabel:
        """Registra la tarjeta principal y crea el aviso visual de modo edición (oculto al bloquear)."""
        self._card_frame = card
        hint = QLabel("✥ ARRASTRAR · Ctrl+Alt+M bloquear")
        hint.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet(
            "color: #0f172a; background-color: #38bdf8; border-radius: 4px; padding: 1px 4px;"
        )
        hint.setVisible(not self._locked)
        self._drag_hint_label = hint
        self._apply_card_style()
        return hint

    def _apply_card_style(self) -> None:
        if self._card_frame is None:
            return
        name = self._card_frame.objectName() or self.CARD_OBJECT_NAME
        if self._locked:
            border = "1px solid rgba(148, 163, 184, 90)"
        else:
            border = "2px dashed #38bdf8"
        self._card_frame.setStyleSheet(
            f"""
            QFrame#{name} {{
                background-color: rgba(13, 17, 23, 212);
                border: {border};
                border-radius: 10px;
            }}
            """
        )

    def set_edit_mode(self, unlocked: bool) -> None:
        """Alterna entre modo edición (arrastrable) y modo conducción (click-through)."""
        new_locked = not bool(unlocked)
        if new_locked == self._locked:
            return
        self._locked = new_locked
        self._drag_offset = None
        self._apply_window_flags(locked=self._locked, reshow=True)
        self.setCursor(
            Qt.CursorShape.ArrowCursor if self._locked else Qt.CursorShape.OpenHandCursor
        )
        if self._drag_hint_label is not None:
            self._drag_hint_label.setVisible(not self._locked)
        self._apply_card_style()
        self.adjustSize()
        if self._locked:
            save_overlay_position(self.overlay_key, self.x(), self.y(), path=self.layout_path)

    def toggle_edit_mode(self) -> bool:
        """Invierte el estado de bloqueo y devuelve True si quedó desbloqueado (modo mover)."""
        self.set_edit_mode(unlocked=self._locked)
        return not self._locked

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._locked and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            not self._locked
            and self._drag_offset is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            target = event.globalPosition().toPoint() - self._drag_offset
            self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._locked and event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            save_overlay_position(self.overlay_key, self.x(), self.y(), path=self.layout_path)
            event.accept()
            return
        super().mouseReleaseEvent(event)


def _is_ctrl_alt_m_pressed() -> bool:
    """Detecta Ctrl + Alt + M a nivel global en Windows sin requerir foco ni librerías externas."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        ctrl = bool(user32.GetAsyncKeyState(_VK_CONTROL) & 0x8000)
        alt = bool(user32.GetAsyncKeyState(_VK_MENU) & 0x8000)
        key_m = bool(user32.GetAsyncKeyState(_VK_M) & 0x8000)
        return ctrl and alt and key_m
    except Exception:
        return False


class OverlayEditController(QObject):
    """Coordina el atajo global Ctrl+Alt+M para desbloquear y mover todos los overlays a la vez."""

    def __init__(
        self,
        windows: Iterable[MovableOverlayWindow],
        *,
        poll_ms: int = 120,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._windows: list[MovableOverlayWindow] = list(windows)
        self._unlocked: bool = any(not w.is_locked for w in self._windows)
        self._combo_was_down: bool = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll_hotkey)
        self._timer.start(poll_ms)

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked

    def set_unlocked(self, unlocked: bool) -> None:
        self._unlocked = bool(unlocked)
        for win in self._windows:
            win.set_edit_mode(self._unlocked)
        if self._unlocked:
            print("[Overlays] MODO MOVER ACTIVO: arrastrá los paneles y pulsá Ctrl+Alt+M para bloquear.")
        else:
            print("[Overlays] Overlays bloqueados (click-through activo y posiciones guardadas).")

    def toggle(self) -> bool:
        self.set_unlocked(not self._unlocked)
        return self._unlocked

    def _poll_hotkey(self) -> None:
        is_down = _is_ctrl_alt_m_pressed()
        if is_down and not self._combo_was_down:
            self.toggle()
        self._combo_was_down = is_down
