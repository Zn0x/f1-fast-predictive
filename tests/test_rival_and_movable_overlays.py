from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from src.minisector_analyzer import MiniSectorAnalyzer
from src.overlay_layout import (
    OverlayEditController,
    load_overlay_positions,
    save_overlay_position,
)
from src.rival_overlay import (
    COLOR_GREEN,
    COLOR_RED,
    COLOR_YELLOW,
    RivalOverlayWindow,
    classify_minisector_delta,
)
from src.setup_overlay import SetupOverlayWindow
from src.tire_monitor import TelemetrySnapshot


class RivalAndMovableOverlaysTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_minisector_live_records_update_mid_lap(self) -> None:
        analyzer = MiniSectorAnalyzer(num_sectors=12, track_length_m=6000.0)
        # Tramo 1 (0..500m) y paso a tramo 2 (500..1000m)
        analyzer.update(
            track_length_m=6000.0,
            player_lap_dist_m=100.0,
            player_time_into_lap_s=2.0,
            player_speed_kmh=180.0,
            rival_id=7,
            rival_lap_dist_m=100.0,
            rival_time_into_lap_s=2.0,
            rival_speed_kmh=190.0,
        )
        analyzer.update(
            track_length_m=6000.0,
            player_lap_dist_m=550.0,
            player_time_into_lap_s=10.5,
            player_speed_kmh=120.0,
            rival_id=7,
            rival_lap_dist_m=550.0,
            rival_time_into_lap_s=10.2,
            rival_speed_kmh=130.0,
        )
        self.assertEqual(analyzer.current_player_sector_idx, 2)
        live = analyzer.build_live_records()
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]["minisector_idx"], 1)
        self.assertTrue(live[0]["is_current_lap"])
        self.assertAlmostEqual(live[0]["delta_vs_rival_s"], 0.3, places=2)

    def test_overlay_positions_persist_to_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            layout_file = Path(tmp) / "overlay_layout.json"
            save_overlay_position("tire", 100, 120, path=layout_file)
            save_overlay_position("rival", 320, 480, path=layout_file)

            loaded = load_overlay_positions(layout_file)
            self.assertEqual(loaded["tire"], (100, 120))
            self.assertEqual(loaded["rival"], (320, 480))
            self.assertIn("setup", loaded)

    def test_movable_overlay_toggles_click_through_and_saves_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            layout_file = Path(tmp) / "overlay_layout.json"
            rival_win = RivalOverlayWindow(monitor=None, layout_path=layout_file, locked=True)
            setup_win = SetupOverlayWindow(monitor=None, layout_path=layout_file, locked=True)
            try:
                self.assertTrue(rival_win.is_locked)
                self.assertTrue(bool(rival_win.windowFlags() & Qt.WindowType.WindowTransparentForInput))

                controller = OverlayEditController([rival_win, setup_win], poll_ms=60000)
                unlocked = controller.toggle()
                self.assertTrue(unlocked)
                self.assertFalse(rival_win.is_locked)
                self.assertFalse(setup_win.is_locked)
                self.assertFalse(bool(rival_win.windowFlags() & Qt.WindowType.WindowTransparentForInput))

                rival_win.move(410, 260)
                setup_win.move(410, 40)
                unlocked = controller.toggle()
                self.assertFalse(unlocked)
                self.assertTrue(rival_win.is_locked)
                self.assertTrue(bool(rival_win.windowFlags() & Qt.WindowType.WindowTransparentForInput))

                saved = load_overlay_positions(layout_file)
                self.assertEqual(saved["rival"], (410, 260))
                self.assertEqual(saved["setup"], (410, 40))
            finally:
                rival_win.close()
                setup_win.close()

    def test_rival_overlay_renders_rival_gap_sectors_and_worst_minisector(self) -> None:
        bg_fast, _ = classify_minisector_delta(-0.08)
        bg_warn, _ = classify_minisector_delta(0.08)
        bg_loss, _ = classify_minisector_delta(0.22)
        self.assertEqual(bg_fast, COLOR_GREEN)
        self.assertEqual(bg_warn, COLOR_YELLOW)
        self.assertEqual(bg_loss, COLOR_RED)

        win = RivalOverlayWindow(monitor=None)
        try:
            # 1) Solo en vuelta 1
            solo_snap = TelemetrySnapshot(
                timestamp=0.0,
                connected=True,
                driver_name="Romero",
                vehicle_name="Porsche 911 GT3 R",
                lap_number=0,
                in_pits=False,
                last_lap_time=0.0,
                gap_ahead=0.0,
                fuel_liters=87.5,
                compound="Medium",
            )
            win.apply_snapshot(solo_snap)
            self.assertIn("VS PB", win.lbl_badge.text())
            self.assertIn("SOLO", win.lbl_rival.text())
            self.assertIn("1 vuelta", win.lbl_footer.text())

            # 2) Con rival adelante y mini-sectores en vivo
            rival_snap = TelemetrySnapshot(
                timestamp=1.0,
                connected=True,
                driver_name="Romero",
                vehicle_name="Porsche 911 GT3 R",
                lap_number=3,
                in_pits=False,
                last_lap_time=138.60,
                gap_ahead=1.42,
                fuel_liters=78.0,
                compound="Medium",
                rival_ahead_name="L. Hamilton",
                gap_ahead_s=1.42,
                last_lap_ahead_s=138.30,
                sector_delta_ahead={"S1": -0.05, "S2": 0.25, "S3": 0.10},
                live_minisectors=(
                    {
                        "minisector_idx": 1,
                        "delta_vs_rival_s": -0.06,
                        "delta_vs_pb_s": -0.02,
                        "player_vmin_kmh": 110.0,
                        "vmin_diff_vs_rival_kmh": 2.0,
                    },
                    {
                        "minisector_idx": 7,
                        "delta_vs_rival_s": 0.24,
                        "delta_vs_pb_s": 0.18,
                        "player_vmin_kmh": 84.0,
                        "vmin_diff_vs_rival_kmh": -6.0,
                    },
                ),
                current_minisector_idx=7,
            )
            win.apply_snapshot(rival_snap)
            self.assertIn("RIVAL", win.lbl_badge.text())
            self.assertIn("L. Hamilton", win.lbl_rival.text())
            self.assertIn("+1.42s", win.lbl_rival.text())
            self.assertIn("+0.30s", win.lbl_pace.text())
            self.assertIn("+0.25s", win.sector_labels["S2"].text())
            self.assertIn("Peor T7", win.lbl_footer.text())
            self.assertIn("+0.24s", win.lbl_footer.text())
            self.assertIn("-6 km/h", win.lbl_footer.text())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
