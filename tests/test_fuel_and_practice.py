import os
import unittest

from src.fuelcalculator import calculate_recommended_fuel_load
from src.race_engineer import PracticeVoiceAdvisor, build_fuel_load_radio_call
from src.tire_monitor import TelemetrySnapshot, WheelState


def _make_snapshot(
    *,
    session_type: str = "PRACTICE",
    fuel_liters: float = 20.0,
    fuel_capacity_liters: float = 90.0,
    avg_fuel_per_lap_l: float | None = 2.5,
    avg_lap_time_s: float | None = 100.0,
    session_time_remaining_s: float | None = 1000.0,
    session_laps_remaining: int | None = None,
    best_lap_time: float | None = 99.5,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp=1.0,
        connected=True,
        driver_name="Sebas",
        vehicle_name="Ferrari 499P #51",
        lap_number=3,
        in_pits=False,
        last_lap_time=100.0,
        gap_ahead=0.0,
        fuel_liters=fuel_liters,
        compound="Medium",
        wheels={
            "FL": WheelState("FL", 88.0, 90.0, "óptima", False, 2.0, 44.0),
            "FR": WheelState("FR", 86.0, 91.0, "óptima", False, 2.1, 41.0),
            "RL": WheelState("RL", 82.0, 95.0, "óptima", False, 2.4, 34.0),
            "RR": WheelState("RR", 81.0, 96.0, "óptima", False, 2.5, 32.0),
        },
        critical_wheel="RR",
        critical_wear_pct=81.0,
        critical_laps_remaining=32.0,
        clean_laps_recorded=2,
        track_name="Spa-Francorchamps",
        fuel_capacity_liters=fuel_capacity_liters,
        session_type=session_type,
        best_lap_time=best_lap_time,
        session_time_remaining_s=session_time_remaining_s,
        session_laps_remaining=session_laps_remaining,
        avg_fuel_per_lap_l=avg_fuel_per_lap_l,
        fuel_clean_laps_used=2,
        avg_lap_time_s=avg_lap_time_s,
    )


class TestFuelOverlayAndPracticeFeedback(unittest.TestCase):
    def test_recommended_fuel_load_by_session_type(self):
        # 1. QUALY: 2.5 * 2.6 = 6.5 L -> "Qualy (2.5v): 6.5 L"
        q = calculate_recommended_fuel_load(
            fuel_remaining_liters=10.0,
            fuel_per_lap_liters=2.6,
            tank_capacity_liters=90.0,
            session_type="QUALY",
        )
        self.assertEqual(q["target_source"], "qualy")
        self.assertAlmostEqual(q["recommended_total_fuel_liters"], 6.5, places=1)
        self.assertEqual(q["overlay_label"], "Qualy (2.5v): 6.5 L")

        # 2. PRACTICE sin duración de sesión: Qualy (2.5v) + Stint 10v
        p_stint = calculate_recommended_fuel_load(
            fuel_remaining_liters=20.0,
            fuel_per_lap_liters=2.5,
            tank_capacity_liters=90.0,
            session_type="PRACTICE",
            session_time_remaining_s=None,
            session_laps_remaining=None,
        )
        self.assertEqual(p_stint["target_source"], "practice_stint")
        self.assertAlmostEqual(p_stint["qualy_fuel_liters"], 6.2, places=1)
        self.assertAlmostEqual(p_stint["stint_ref_fuel_liters"], 25.0, places=1)
        self.assertEqual(p_stint["overlay_label"], "Qualy (2.5v): 6.2 L · Stint 10v: 25.0 L")

        # 3. RACE con tiempo restante: 1000s / 100s = 10v + 1.0v margen = 11v * 2.5 = 27.5 L
        r = calculate_recommended_fuel_load(
            fuel_remaining_liters=20.0,
            fuel_per_lap_liters=2.5,
            tank_capacity_liters=90.0,
            avg_lap_time_sec=100.0,
            session_time_remaining_s=1000.0,
            session_type="RACE",
            safety_margin_laps=1.0,
        )
        self.assertEqual(r["target_source"], "session_time")
        self.assertEqual(r["target_laps"], 10)
        self.assertAlmostEqual(r["laps_remaining_in_tank"], 8.0, places=1)
        self.assertAlmostEqual(r["recommended_total_fuel_liters"], 27.5, places=1)
        self.assertAlmostEqual(r["fuel_to_add_liters"], 7.5, places=1)
        self.assertIn("Fuel to finish: 27.5 L", r["overlay_label"])

    def test_setup_overlay_differentiates_fuel_line_for_qualy_practice_and_race(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from src.setup_overlay import SetupOverlayWindow

        app = QApplication.instance() or QApplication([])
        window = SetupOverlayWindow(monitor=None, session_mode="AUTO")
        try:
            # QUALY
            snap_q = _make_snapshot(session_type="QUALY", fuel_liters=10.0, avg_fuel_per_lap_l=2.6)
            window.apply_snapshot(snap_q)
            self.assertIn("2.60 L/v", window.lbl_fuel_info.text())
            self.assertEqual(window.lbl_fuel_load.text(), "Qualy (2.5v): 6.5 L")

            # PRACTICE sin duración restante -> muestra Qualy (2.5v) y Stint 10v
            snap_p = _make_snapshot(
                session_type="PRACTICE",
                fuel_liters=20.0,
                avg_fuel_per_lap_l=2.5,
                session_time_remaining_s=None,
            )
            window.apply_snapshot(snap_p)
            self.assertIn("2.50 L/v", window.lbl_fuel_info.text())
            self.assertEqual(window.lbl_fuel_load.text(), "Qualy (2.5v): 6.2 L · Stint 10v: 25.0 L")

            # RACE con tiempo restante -> Fuel to finish con +1.0v margen
            snap_r = _make_snapshot(
                session_type="RACE",
                fuel_liters=20.0,
                avg_fuel_per_lap_l=2.5,
                avg_lap_time_s=100.0,
                session_time_remaining_s=1000.0,
            )
            window.apply_snapshot(snap_r)
            self.assertIn("2.50 L/v", window.lbl_fuel_info.text())
            self.assertIn("8.0 v. rest.", window.lbl_fuel_info.text())
            self.assertIn("Fuel to finish: 27.5 L (+7.5L)", window.lbl_fuel_load.text())
        finally:
            window.close()
            app.processEvents()

    def test_practice_voice_advisor_and_session_fuel_radio_calls(self):
        advisor = PracticeVoiceAdvisor(cooldown_laps=1)
        snap_p = _make_snapshot(session_type="PRACTICE", best_lap_time=100.0, session_time_remaining_s=None)

        res1 = advisor.evaluate_clean_lap(
            snap_p,
            lap_number=2,
            lap_time_s=99.4,
            avg_fuel_per_lap_l=2.5,
            is_clean_lap=True,
        )
        self.assertIsNotNone(res1)
        assert res1 is not None
        msg1, ctx1 = res1
        self.assertIn("99.4", msg1)
        self.assertIn("2.50 litros por vuelta", msg1)
        self.assertEqual(ctx1["mode"], "PRACTICE")
        self.assertAlmostEqual(ctx1["delta_to_best_s"], -0.6, places=2)

        # Misma vuelta repetida no vuelve a disparar
        self.assertIsNone(
            advisor.evaluate_clean_lap(
                snap_p,
                lap_number=2,
                lap_time_s=99.4,
                avg_fuel_per_lap_l=2.5,
                is_clean_lap=True,
            )
        )

        # Radio en QUALY vs RACE
        snap_q = _make_snapshot(session_type="QUALY", avg_fuel_per_lap_l=2.6)
        q_call = build_fuel_load_radio_call(snap_q, avg_fuel_per_lap_l=2.6, session_type="QUALY")
        assert q_call is not None
        self.assertIn("Qualy de 2.5 vueltas", q_call[0])
        self.assertIn("6.5 litros", q_call[0])

        snap_r = _make_snapshot(session_type="RACE", fuel_liters=20.0, avg_fuel_per_lap_l=2.5)
        r_call = build_fuel_load_radio_call(snap_r, avg_fuel_per_lap_l=2.5, avg_lap_time_s=100.0, session_type="RACE")
        assert r_call is not None
        self.assertIn("27.5 litros", r_call[0])
        self.assertAlmostEqual(r_call[1]["fuel_to_add_l"], 7.5, places=1)


if __name__ == "__main__":
    unittest.main()
