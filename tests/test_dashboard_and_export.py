import csv
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from fastapi.testclient import TestClient

import src.api as api_module
from src.database import TelemetryDB
from src.export_data import export_files


class TestDashboardAndBIExport(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "bi_test.db"
        self.db = TelemetryDB(self.db_path)
        api_module.set_database(self.db)
        self.client = TestClient(api_module.app)

        sid = self.db.create_session(
            sim="LMU",
            track_name="Spa",
            car_name="Ferrari 499P",
            compound="MEDIUM",
            track_temp=31.0,
        )
        self.db.record_lap(
            sid, 1, 136.0,
            s1_s=41.0, s2_s=56.0, s3_s=39.0,
            fuel_used_l=3.2, tyre_wear_avg=92.0,
            fl_wear_pct=93.0, fr_wear_pct=92.0, rl_wear_pct=91.0, rr_wear_pct=90.0,
            fl_temp_c=88.0, fr_temp_c=89.0, rl_temp_c=95.0, rr_temp_c=94.0,
        )
        self.db.record_lap(
            sid, 2, 135.2,
            s1_s=40.7, s2_s=55.7, s3_s=38.8,
            fuel_used_l=3.15, tyre_wear_avg=87.0,
            fl_wear_pct=89.0, fr_wear_pct=88.0, rl_wear_pct=85.0, rr_wear_pct=84.0,
            fl_temp_c=89.0, fr_temp_c=90.0, rl_temp_c=99.0, rr_temp_c=98.0,
        )

    def tearDown(self):
        self.db.close()
        self._tmpdir.cleanup()

    def test_dashboard_html_and_data_endpoints(self):
        html_resp = self.client.get("/dashboard")
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("Predictive Telemetry Dashboard", html_resp.text)
        self.assertIn("/export/csv", html_resp.text)
        self.assertIn("/export/xlsx", html_resp.text)

        sess_resp = self.client.get("/sessions")
        self.assertEqual(sess_resp.status_code, 200)
        self.assertEqual(len(sess_resp.json()["sessions"]), 1)

        data_resp = self.client.get("/dashboard/data", params={"session_mode": "RACE"})
        self.assertEqual(data_resp.status_code, 200)
        body = data_resp.json()
        self.assertEqual(body["selected_track"], "Spa")
        self.assertEqual(len(body["laps"]), 2)
        self.assertAlmostEqual(body["sector_deltas"]["pb_lap_s"], 135.2, places=3)
        self.assertIn("overlay_cards", body["setup_advice"])

    def test_csv_and_xlsx_export_endpoints_and_cli_files(self):
        csv_resp = self.client.get("/export/csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("telemetry_laps.csv", csv_resp.headers["content-disposition"])

        rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 2)
        self.assertIn("delta_to_pb_s", rows[0])
        self.assertIn("delta_s1_s", rows[0])
        self.assertIn("front_wear_avg_pct", rows[0])
        self.assertAlmostEqual(float(rows[0]["delta_to_pb_s"]), 0.8, places=3)
        self.assertAlmostEqual(float(rows[1]["delta_to_pb_s"]), 0.0, places=3)

        xlsx_resp = self.client.get("/export/xlsx")
        self.assertEqual(xlsx_resp.status_code, 200)
        self.assertIn("telemetry_report.xlsx", xlsx_resp.headers["content-disposition"])

        with zipfile.ZipFile(io.BytesIO(xlsx_resp.content), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("xl/workbook.xml", names)
            self.assertIn("xl/worksheets/sheet1.xml", names)
            self.assertIn("xl/worksheets/sheet2.xml", names)
            self.assertIn("xl/worksheets/sheet3.xml", names)
            wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
            self.assertIn("Laps_Fact", wb_xml)
            self.assertIn("Sessions_Dim", wb_xml)
            self.assertIn("Track_Car_Summary", wb_xml)
            sheet1_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            self.assertIn("Ferrari 499P", sheet1_xml)

        # Verificar también exportación a disco desde export_files (CLI: laps CSV, minisectors CSV y XLSX)
        out_dir = Path(self._tmpdir.name) / "exports"
        created = export_files(db_path=self.db_path, out_dir=out_dir, fmt="both")
        self.assertEqual(len(created), 3)
        for p in created:
            self.assertTrue(p.exists())
            self.assertGreater(p.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()
