import tempfile
import threading
import unittest
from pathlib import Path

from src.database import TelemetryDB


class TestTelemetryDB(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_telemetry.db"
        self.db = TelemetryDB(self.db_path)

    def tearDown(self):
        self.db.close()
        self._tmpdir.cleanup()

    def test_pb_theoretical_best_and_sector_deltas(self):
        sid = self.db.create_session(
            sim="LMU",
            track_name="Monza",
            car_name="Ferrari 499P",
            compound="Medium",
            track_temp=32.5,
        )

        # Vuelta 1: mejor S1
        self.db.record_lap(sid, 1, 95.500, s1_s=28.100, s2_s=34.200, s3_s=33.200, fuel_used_l=2.8)
        # Vuelta 2: mejor S2 y mejor vuelta total (PB = 95.100)
        self.db.record_lap(sid, 2, 95.100, s1_s=28.300, s2_s=33.800, s3_s=33.000, fuel_used_l=2.75)
        # Vuelta 3: mejor S3, pero pierde mucho en S2
        self.db.record_lap(sid, 3, 95.400, s1_s=28.250, s2_s=34.350, s3_s=32.800, fuel_used_l=2.70)

        # Vueltas sucias que NO deben contar para PB ni mejores sectores
        self.db.record_lap(sid, 4, 80.000, s1_s=20.000, s2_s=30.000, s3_s=30.000, is_valid=False)
        self.db.record_lap(sid, 5, 92.000, s1_s=25.000, s2_s=33.000, s3_s=34.000, is_in_lap=True)
        self.db.record_lap(sid, 6, 91.000, s1_s=25.000, s2_s=33.000, s3_s=33.000, is_out_lap=True)
        self.db.record_lap(sid, 7, 90.000, s1_s=25.000, s2_s=32.000, s3_s=33.000, is_fcy_sc=True)

        summary = self.db.compute_sector_deltas("Monza", "Ferrari 499P")
        self.assertEqual(summary["total_valid_laps"], 3)
        self.assertAlmostEqual(summary["pb_lap_s"], 95.100, places=3)
        self.assertAlmostEqual(summary["best_s1_s"], 28.100, places=3)
        self.assertAlmostEqual(summary["best_s2_s"], 33.800, places=3)
        self.assertAlmostEqual(summary["best_s3_s"], 32.800, places=3)
        # Teórica = 28.100 + 33.800 + 32.800 = 94.700
        self.assertAlmostEqual(summary["theoretical_best_s"], 94.700, places=3)
        self.assertAlmostEqual(summary["potential_gain_s"], 0.400, places=3)

        # Última vuelta válida fue la vuelta 3: S1 +0.150, S2 +0.550, S3 0.000
        self.assertAlmostEqual(summary["sector_deltas_s"]["S1"], 0.150, places=3)
        self.assertAlmostEqual(summary["sector_deltas_s"]["S2"], 0.550, places=3)
        self.assertAlmostEqual(summary["sector_deltas_s"]["S3"], 0.000, places=3)
        self.assertEqual(summary["worst_sector"], "S2")
        self.assertAlmostEqual(summary["worst_sector_loss_s"], 0.550, places=3)

        # Consulta de delta en vivo pasando sectores puntuales
        live = self.db.compute_sector_deltas(
            "Monza",
            "Ferrari 499P",
            s1_s=28.200,
            s2_s=33.900,
            s3_s=33.500,
            lap_time_s=95.600,
        )
        self.assertEqual(live["worst_sector"], "S3")
        self.assertAlmostEqual(live["sector_deltas_s"]["S3"], 0.700, places=3)

    def test_thread_safe_concurrent_inserts(self):
        sid = self.db.create_session("F1", "Silverstone", "Ferrari")
        errors = []

        def worker(offset: int):
            try:
                for i in range(1, 16):
                    self.db.record_lap(
                        sid,
                        lap_number=offset * 20 + i,
                        lap_time_s=89.0 + (i * 0.05),
                        s1_s=28.0 + (i * 0.01),
                        s2_s=35.0 + (i * 0.02),
                        s3_s=26.0 + (i * 0.02),
                    )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        summary = self.db.get_best_sectors("Silverstone", "Ferrari")
        self.assertEqual(summary["total_valid_laps"], 60)


if __name__ == "__main__":
    unittest.main()
