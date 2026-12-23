import csv
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from fastapi.testclient import TestClient

import src.api as api_module
from src.database import TelemetryDB
from src.minisector_analyzer import MiniSectorAnalyzer
from src.tactical_advisor import TacticalVoiceAdvisor
from src.tire_monitor import TelemetrySnapshot, WheelState


class TestMiniSectorsAndRivalCornerLoss(unittest.TestCase):
    def test_minisector_analyzer_identifies_worst_corner_and_apex_speed_loss_vs_rival(self):
        analyzer = MiniSectorAnalyzer(num_sectors=10, track_length_m=5000.0)

        # Simular vuelta completa para Jugador y Rival (cada tramo = 500m)
        # En el tramo 6 (2500-3000m), el rival hace 7.0s con Vmin=112 km/h y el jugador 7.45s con Vmin=102 km/h (+0.45s pérdida)
        p_t = 0.0
        r_t = 0.0
        for seg in range(1, 11):
            p_dt = 7.45 if seg == 6 else 7.00
            r_dt = 7.00
            p_vmin = 102.0 if seg == 6 else 115.0
            r_vmin = 112.0 if seg == 6 else 115.0

            start_dist = (seg - 1) * 500.0 + 10.0
            mid_dist = (seg - 1) * 500.0 + 250.0

            analyzer.update(
                track_length_m=5000.0,
                player_lap_dist_m=start_dist,
                player_time_into_lap_s=p_t,
                player_speed_kmh=210.0,
                rival_id=7,
                rival_lap_dist_m=start_dist,
                rival_time_into_lap_s=r_t,
                rival_speed_kmh=210.0,
            )
            analyzer.update(
                track_length_m=5000.0,
                player_lap_dist_m=mid_dist,
                player_time_into_lap_s=p_t + p_dt * 0.5,
                player_speed_kmh=p_vmin,
                rival_id=7,
                rival_lap_dist_m=mid_dist,
                rival_time_into_lap_s=r_t + r_dt * 0.5,
                rival_speed_kmh=r_vmin,
            )
            p_t += p_dt
            r_t += r_dt

        analyzer.rival.finish_lap(r_t)
        records = analyzer.on_player_lap_completed(p_t)
        self.assertEqual(len(records), 10)

        summary = analyzer.get_summary()
        worst = summary["worst_vs_rival"]
        assert worst is not None
        self.assertEqual(worst["minisector_idx"], 6)
        self.assertAlmostEqual(worst["delta_vs_rival_s"], 0.45, places=2)
        self.assertAlmostEqual(worst["vmin_diff_vs_rival_kmh"], -10.0, places=1)

    def test_tactical_advisor_announces_rival_sector_and_corner_loss_with_cooldown(self):
        advisor = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)
        wheels = {
            w: WheelState(w, 82.0, 88.0, "óptima", False)
            for w in ("FL", "FR", "RL", "RR")
        }
        snap = TelemetrySnapshot(
            timestamp=100.0,
            connected=True,
            driver_name="Sebas",
            vehicle_name="Ferrari 499P",
            lap_number=5,
            in_pits=False,
            last_lap_time=95.5,
            gap_ahead=2.8,
            fuel_liters=40.0,
            compound="Medium",
            wheels=wheels,
            gap_ahead_s=2.8,
            last_lap_ahead_s=95.1,
            sector_delta_ahead={"S1": 0.02, "S2": 0.36, "S3": 0.02},
            worst_minisector_vs_rival={
                "minisector_idx": 6,
                "delta_vs_rival_s": 0.28,
                "vmin_diff_vs_rival_kmh": -8.0,
            },
        )
        calls = advisor.evaluate_lap(snap, now=100.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].category, "rival_sector_loss")
        self.assertIn("sector 2", calls[0].message.lower())
        self.assertIn("tramo 6", calls[0].message.lower())
        self.assertIn("8 kilómetros por hora", calls[0].message.lower())

        # Dentro de cooldown no repite
        self.assertEqual(advisor.evaluate_lap(snap, now=140.0), [])

    def test_api_persists_minisectors_and_exports_csv_and_xlsx_sheet4(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = TelemetryDB(Path(tmpdir) / "ms_test.db")
            api_module.set_database(db)
            client = TestClient(api_module.app)
            try:
                client.post(
                    "/reset",
                    json={"sim": "LMU", "track_name": "Imola", "car_name": "Porsche 963"},
                )
                r = client.post(
                    "/lap",
                    json={
                        "lap_number": 2,
                        "total_laps": 30,
                        "lap_time_seconds": 93.4,
                        "compound": "MEDIUM",
                        "tyre_life": 2,
                        "stint": 1,
                        "track_temp": 30.0,
                        "air_temp": 21.0,
                        "sim": "LMU",
                        "track_name": "Imola",
                        "car_name": "Porsche 963",
                        "minisectors": [
                            {
                                "minisector_idx": 1,
                                "dist_start_m": 0.0,
                                "dist_end_m": 490.0,
                                "player_dt_s": 8.1,
                                "player_vmin_kmh": 140.0,
                                "player_vmax_kmh": 270.0,
                                "rival_dt_s": 8.05,
                                "rival_vmin_kmh": 142.0,
                                "delta_vs_rival_s": 0.05,
                                "delta_vs_pb_s": 0.0,
                                "vmin_diff_vs_rival_kmh": -2.0,
                            },
                            {
                                "minisector_idx": 6,
                                "dist_start_m": 2450.0,
                                "dist_end_m": 2940.0,
                                "player_dt_s": 9.45,
                                "player_vmin_kmh": 82.0,
                                "player_vmax_kmh": 190.0,
                                "rival_dt_s": 9.10,
                                "rival_vmin_kmh": 90.0,
                                "delta_vs_rival_s": 0.35,
                                "delta_vs_pb_s": 0.20,
                                "vmin_diff_vs_rival_kmh": -8.0,
                            },
                        ],
                    },
                )
                self.assertEqual(r.status_code, 200)

                ms_resp = client.get("/minisectors/Imola", params={"car_name": "Porsche 963"})
                self.assertEqual(ms_resp.status_code, 200)
                ms_body = ms_resp.json()
                self.assertEqual(len(ms_body["minisectors"]), 2)
                self.assertEqual(ms_body["worst_vs_rival"]["minisector_idx"], 6)

                csv_resp = client.get("/export/minisectors-csv")
                self.assertEqual(csv_resp.status_code, 200)
                csv_rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
                self.assertEqual(len(csv_rows), 2)
                self.assertEqual(csv_rows[1]["minisector_idx"], "6")

                xlsx_resp = client.get("/export/xlsx")
                self.assertEqual(xlsx_resp.status_code, 200)
                with zipfile.ZipFile(io.BytesIO(xlsx_resp.content), "r") as zf:
                    wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
                    self.assertIn("MiniSectors_Fact", wb_xml)
                    self.assertIn("xl/worksheets/sheet4.xml", zf.namelist())
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
