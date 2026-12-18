import tempfile
import threading
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import src.api as api_module
from src.database import TelemetryDB


class TestPredictiveAPI(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "api_test.db"
        self.db = TelemetryDB(self.db_path)
        api_module.set_database(self.db)
        self.client = TestClient(api_module.app)

    def tearDown(self):
        self.db.close()
        self._tmpdir.cleanup()

    def test_health_and_validation_errors(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")

        # total_laps = 0 debe dar 422 en vez de ZeroDivisionError (500)
        bad = self.client.post(
            "/lap",
            json={
                "lap_number": 1,
                "total_laps": 0,
                "lap_time_seconds": 90.0,
                "compound": "MEDIUM",
                "tyre_life": 1,
                "stint": 1,
                "track_temp": 30.0,
                "air_temp": 22.0,
            },
        )
        self.assertEqual(bad.status_code, 422)

    def test_lap_persistence_fuel_units_and_sector_deltas_endpoint(self):
        reset_res = self.client.post(
            "/reset",
            json={
                "sim": "LMU",
                "track_name": "Spa",
                "car_name": "Porsche 963",
                "compound": "MEDIUM",
                "track_temp": 29.0,
            },
        )
        self.assertEqual(reset_res.status_code, 200)

        # Arranca con 60 L (45 kg) -> NO debe inventar 50 kg quemados en vuelta 1
        laps = [
            (1, 136.0, 41.0, 56.0, 39.0, 60.0),
            (2, 135.2, 40.6, 55.8, 38.8, 56.8),
            (3, 135.6, 40.7, 56.3, 38.6, 53.6),
        ]
        last_body = None
        for lap_num, lt, s1, s2, s3, fuel_l in laps:
            r = self.client.post(
                "/lap",
                json={
                    "lap_number": lap_num,
                    "total_laps": 30,
                    "lap_time_seconds": lt,
                    "compound": "MEDIUM",
                    "tyre_life": lap_num,
                    "stint": 1,
                    "track_temp": 29.0,
                    "air_temp": 21.0,
                    "fuel_remaining_liters": fuel_l,
                    "sim": "LMU",
                    "track_name": "Spa",
                    "car_name": "Porsche 963",
                    "s1_seconds": s1,
                    "s2_seconds": s2,
                    "s3_seconds": s3,
                },
            )
            self.assertEqual(r.status_code, 200)
            last_body = r.json()

        assert last_body is not None
        # Consumo limpio calculado automáticamente desde fuel_remaining_liters: 3.2 L/v
        self.assertAlmostEqual(last_body["fuel_consumption"]["fuel_per_lap_liters"], 3.2, places=2)
        # Base pace no debe tener +1.65s artificiales por haber arrancado con 60L
        self.assertLess(last_body["base_pace_seconds"], 136.0)

        # Consultar GET /delta/Spa
        delta_res = self.client.get("/delta/Spa", params={"car_name": "Porsche 963"})
        self.assertEqual(delta_res.status_code, 200)
        delta = delta_res.json()
        self.assertEqual(delta["total_valid_laps"], 3)
        self.assertAlmostEqual(delta["pb_lap_s"], 135.2, places=3)
        # Best S1=40.6, S2=55.8, S3=38.6 -> teórica = 135.0
        self.assertAlmostEqual(delta["theoretical_best_s"], 135.0, places=3)
        self.assertAlmostEqual(delta["potential_gain_s"], 0.2, places=3)
        # En vuelta 3 perdió +0.5s en S2
        self.assertEqual(delta["worst_sector"], "S2")
        self.assertAlmostEqual(delta["sector_deltas_s"]["S2"], 0.5, places=3)

    def test_concurrent_lap_posts_thread_safe(self):
        self.client.post("/reset")
        errors = []

        def send_laps(start: int):
            try:
                for i in range(start, start + 5):
                    res = self.client.post(
                        "/lap",
                        json={
                            "lap_number": i,
                            "total_laps": 50,
                            "lap_time_seconds": 85.0 + (i * 0.05),
                            "compound": "MEDIUM",
                            "tyre_life": i,
                            "stint": 1,
                            "track_temp": 33.0,
                            "air_temp": 24.0,
                            "track_name": "Imola",
                            "car_name": "GT3",
                        },
                    )
                    if res.status_code != 200:
                        errors.append(f"HTTP {res.status_code}")
            except Exception as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=send_laps, args=(1 + idx * 5,)) for idx in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        delta = self.client.get("/delta/Imola", params={"car_name": "GT3"}).json()
        self.assertEqual(delta["total_valid_laps"], 15)


if __name__ == "__main__":
    unittest.main()
