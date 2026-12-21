from pathlib import Path
import tempfile
import unittest

from src.calibrate_lmu_model import calibrate_lmu_model
from src.database import TelemetryDB


class TestLMUNativeCalibration(unittest.TestCase):
    def test_insufficient_data_returns_clean_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "small.db"
            db = TelemetryDB(db_path)
            sid = db.create_session("LMU", "Spa", "Ferrari 499P", "Medium", 30.0)
            for lap in range(1, 6):
                db.record_lap(
                    sid, lap, 135.0 + lap * 0.1,
                    fl_wear_pct=98.0 - lap * 2.0,
                    fr_wear_pct=98.0 - lap * 2.0,
                    rl_wear_pct=97.0 - lap * 2.2,
                    rr_wear_pct=97.0 - lap * 2.2,
                    fl_temp_c=88.0, fr_temp_c=89.0, rl_temp_c=92.0, rr_temp_c=91.0,
                )
            db.close()

            res = calibrate_lmu_model(db_path=db_path, model_dir=Path(tmpdir) / "models", min_rows=80)
            self.assertEqual(res["status"], "insufficient_data")
            self.assertEqual(res["rows_available"], 2)  # 5 vueltas -> 2 pares alineados a +3

    def test_trains_native_lmu_model_when_enough_sessions_and_laps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "lmu_full.db"
            model_dir = Path(tmpdir) / "models"
            db = TelemetryDB(db_path)
            for s_idx in range(3):
                sid = db.create_session("LMU", "Monza", "Ferrari 499P", "Medium", 28.0 + s_idx * 3.0)
                for lap in range(1, 16):
                    wear_drop = lap * (2.5 + s_idx * 0.3)
                    deg_s = (lap ** 1.35) * 0.04
                    db.record_lap(
                        sid, lap, 94.0 + deg_s,
                        fl_wear_pct=max(10.0, 100.0 - wear_drop),
                        fr_wear_pct=max(10.0, 100.0 - wear_drop),
                        rl_wear_pct=max(10.0, 100.0 - wear_drop * 1.1),
                        rr_wear_pct=max(10.0, 100.0 - wear_drop * 1.1),
                        fl_temp_c=86.0 + lap * 0.6,
                        fr_temp_c=87.0 + lap * 0.6,
                        rl_temp_c=89.0 + lap * 0.8,
                        rr_temp_c=89.0 + lap * 0.8,
                    )
            db.close()

            res = calibrate_lmu_model(db_path=db_path, model_dir=model_dir, min_rows=20)
            self.assertEqual(res["status"], "trained")
            self.assertEqual(res["sessions_used"], 3)
            self.assertTrue((model_dir / "xgb_lmu_native_v1.json").exists())
            self.assertTrue((model_dir / "lmu_model_metadata.json").exists())
            self.assertLess(res["loso_cv_mae_seconds"], 1.0)


if __name__ == "__main__":
    unittest.main()
