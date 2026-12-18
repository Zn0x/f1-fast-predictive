import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import src.api as api_module
from src.database import TelemetryDB
from src.setup_advisor import classify_track_aero, generate_setup_advice


class TestSetupAdvisor(unittest.TestCase):
    def test_track_aero_classification(self):
        self.assertEqual(classify_track_aero("Circuit de la Sarthe - Le Mans")["aero_profile"], "baja")
        self.assertEqual(classify_track_aero("Monza")["aero_profile"], "baja")
        self.assertEqual(classify_track_aero("Spa-Francorchamps")["aero_profile"], "media")
        self.assertEqual(classify_track_aero("Imola")["aero_profile"], "alta")
        self.assertEqual(classify_track_aero("Interlagos")["aero_profile"], "alta")

    def test_rear_overheating_recommends_more_tc_and_more_rear_wing(self):
        advice = generate_setup_advice(
            track_name="Bahrain",
            car_name="Ferrari 499P",
            wear_by_wheel={"FL": 84.0, "FR": 82.0, "RL": 68.0, "RR": 66.0},
            temp_by_wheel={"FL": 89.0, "FR": 90.0, "RL": 105.0, "RR": 104.0},
            fuel_used_per_lap_l=2.95,
            fuel_margin_laps=3.5,
            laps_analyzed=8,
        )

        self.assertIn("eje trasero", advice["balance_diagnosis"].lower())
        elec_actions = " ".join(item["action"] for item in advice["electronics"])
        aero_actions = " ".join(item["action"] for item in advice["aerodynamics"])

        self.assertIn("TC", elec_actions)
        self.assertIn("Subir 1 click de ala trasera", aero_actions)
        self.assertNotIn("Brake Bias", elec_actions)

    def test_front_heavy_wear_recommends_abs_rearward_brake_bias_and_less_rear_wing(self):
        advice = generate_setup_advice(
            track_name="Imola",
            car_name="Porsche 963",
            wear_by_wheel={"FL": 63.0, "FR": 65.0, "RL": 82.0, "RR": 84.0},
            temp_by_wheel={"FL": 104.0, "FR": 102.0, "RL": 88.0, "RR": 87.0},
            fuel_used_per_lap_l=2.60,
            fuel_margin_laps=4.0,
            laps_analyzed=10,
        )

        self.assertEqual(advice["aero_profile"], "alta")
        self.assertIn("eje delantero", advice["balance_diagnosis"].lower())
        elec_actions = " ".join(item["action"] for item in advice["electronics"])
        aero_actions = " ".join(item["action"] for item in advice["aerodynamics"])

        self.assertIn("ABS", elec_actions)
        self.assertIn("Brake Bias hacia atrás", elec_actions)
        self.assertIn("Bajar 1 click de ala trasera", aero_actions)

    def test_tight_fuel_margin_recommends_saving_engine_map(self):
        advice = generate_setup_advice(
            track_name="Le Mans",
            car_name="Toyota GR010",
            wear_by_wheel={"FL": 85.0, "FR": 84.0, "RL": 84.0, "RR": 83.0},
            temp_by_wheel={"FL": 88.0, "FR": 89.0, "RL": 90.0, "RR": 89.0},
            fuel_used_per_lap_l=4.10,
            fuel_margin_laps=0.8,
            laps_analyzed=6,
        )

        self.assertEqual(advice["aero_profile"], "baja")
        elec_actions = " ".join(item["action"] for item in advice["electronics"])
        self.assertIn("Engine Map de ahorro", elec_actions)

    def test_api_setup_advice_endpoint_reads_sqlite_per_wheel_and_sectors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = TelemetryDB(Path(tmpdir) / "setup_api.db")
            api_module.set_database(db)
            client = TestClient(api_module.app)

            try:
                client.post(
                    "/reset",
                    json={
                        "sim": "LMU",
                        "track_name": "Spa",
                        "car_name": "Ferrari 296 GT3",
                        "compound": "MEDIUM",
                        "track_temp": 31.0,
                    },
                )

                # Simular 3 vueltas limpias con fuerte castigo en traseras y pérdida en S2
                laps = [
                    (1, 138.0, 41.0, 58.0, 39.0, 70.0, 92.0, 91.0, 82.0, 81.0, 87.0, 88.0, 102.0, 103.0),
                    (2, 137.4, 40.8, 57.6, 39.0, 66.8, 89.0, 88.0, 76.0, 75.0, 88.0, 89.0, 105.0, 106.0),
                    (3, 138.1, 40.9, 58.3, 38.9, 63.6, 86.0, 85.0, 70.0, 69.0, 89.0, 89.0, 107.0, 106.0),
                ]
                for (
                    lap_n, lt, s1, s2, s3, fuel_l,
                    fl_w, fr_w, rl_w, rr_w,
                    fl_t, fr_t, rl_t, rr_t,
                ) in laps:
                    r = client.post(
                        "/lap",
                        json={
                            "lap_number": lap_n,
                            "total_laps": 25,
                            "lap_time_seconds": lt,
                            "compound": "MEDIUM",
                            "tyre_life": lap_n,
                            "stint": 1,
                            "track_temp": 31.0,
                            "air_temp": 22.0,
                            "fuel_remaining_liters": fuel_l,
                            "sim": "LMU",
                            "track_name": "Spa",
                            "car_name": "Ferrari 296 GT3",
                            "s1_seconds": s1,
                            "s2_seconds": s2,
                            "s3_seconds": s3,
                            "fl_wear_pct": fl_w,
                            "fr_wear_pct": fr_w,
                            "rl_wear_pct": rl_w,
                            "rr_wear_pct": rr_w,
                            "fl_temp_c": fl_t,
                            "fr_temp_c": fr_t,
                            "rl_temp_c": rl_t,
                            "rr_temp_c": rr_t,
                        },
                    )
                    self.assertEqual(r.status_code, 200)

                resp = client.get(
                    "/setup-advice/Spa",
                    params={"car_name": "Ferrari 296 GT3", "fuel_margin_laps": 1.0},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()

                self.assertEqual(body["laps_analyzed"], 3)
                self.assertEqual(body["aero_profile"], "media")
                elec_actions = " ".join(item["action"] for item in body["electronics"])
                aero_actions = " ".join(item["action"] for item in body["aerodynamics"])
                self.assertIn("TC", elec_actions)
                self.assertIn("Engine Map de ahorro", elec_actions)
                self.assertIn("Subir 1 click de ala trasera", aero_actions)
                self.assertIsNotNone(body["sector_focus"])
                self.assertIn("S2", body["sector_focus"])
            finally:
                db.close()

    def test_setup_overlay_window_qualy_and_race_modes(self):
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from src.setup_overlay import SetupOverlayWindow

        app = QApplication.instance() or QApplication([])
        window = SetupOverlayWindow(monitor=None, session_mode="QUALY", default_track="Monza")
        try:
            qualy_advice = generate_setup_advice(
                track_name="Monza",
                wear_by_wheel={"FL": 96.0, "FR": 96.0, "RL": 95.0, "RR": 95.0},
                temp_by_wheel={"FL": 85.0, "FR": 85.0, "RL": 86.0, "RR": 86.0},
                fuel_used_per_lap_l=2.7,
                session_mode="QUALY",
            )
            window.apply_advice(qualy_advice)
            self.assertIn("QUALY", window.lbl_mode.text())
            self.assertIn("AERO BAJA", window.lbl_track.text())
            self.assertEqual(window.tiles["TC"].lbl_value.text(), "-1 (PUSH)")
            self.assertEqual(window.tiles["MAP"].lbl_value.text(), "MAX PUSH")

            race_advice = generate_setup_advice(
                track_name="Imola",
                wear_by_wheel={"FL": 62.0, "FR": 64.0, "RL": 82.0, "RR": 84.0},
                temp_by_wheel={"FL": 103.0, "FR": 102.0, "RL": 88.0, "RR": 87.0},
                fuel_used_per_lap_l=2.8,
                fuel_margin_laps=1.0,
                session_mode="RACE",
            )
            window.apply_advice(race_advice)
            self.assertIn("CARRERA", window.lbl_mode.text())
            self.assertIn("AERO ALTA", window.lbl_track.text())
            self.assertIn("ABS", window.tiles["ABS_BB"].lbl_value.text())
            self.assertIn("AHORRO", window.tiles["MAP"].lbl_value.text())
            self.assertIn("-1 CLICK", window.tiles["WING"].lbl_value.text())
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
