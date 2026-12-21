import json
import os
import unittest

import pandas as pd

from src.features import FEATURES_V3, _compute_causal_base_pace
from src.strategy import evaluate_pit_strategy, load_trained_model, predict_future_delta


class TestMLv3Pipeline(unittest.TestCase):
    def test_causal_base_pace_has_zero_future_leakage(self):
        laps = pd.Series([1, 2, 3, 4, 5, 6])
        times_a = pd.Series([95.0, 91.0, 90.8, 91.2, 91.5, 92.0])
        # Cambiar drásticamente las vueltas futuras (5 y 6) NO debe alterar el base pace de las vueltas 1..4
        times_b = pd.Series([95.0, 91.0, 90.8, 91.2, 80.0, 79.0])

        bp_a = _compute_causal_base_pace(times_a, laps)
        bp_b = _compute_causal_base_pace(times_b, laps)

        for idx in range(4):
            self.assertAlmostEqual(bp_a.iloc[idx], bp_b.iloc[idx], places=6)
        # En vueltas 5 y 6 sí debe reflejar la nueva historia pasada
        self.assertLess(bp_b.iloc[5], bp_a.iloc[5])

    def test_v3_model_metadata_and_incremental_inference(self):
        meta_path = os.path.join("models", "model_metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.assertEqual(meta["model_version"], "v3")
        self.assertEqual(meta["target_mode"], "incremental")
        self.assertEqual(meta["features"], FEATURES_V3)
        self.assertIn("logo_cv", meta)
        self.assertGreaterEqual(len(meta["logo_cv"]["gps_evaluated"]), 5)

        model = load_trained_model()
        self.assertEqual(getattr(model, "_target_mode", None), "incremental")
        self.assertEqual(getattr(model, "_feature_names", None), FEATURES_V3)

        state = {
            "CompoundHardness": 2,
            "TyreLife": 12,
            "Stint": 1,
            "RaceProgress": 0.25,
            "TrackTemp": 35.0,
            "TempDelta": 11.0,
            "ThermalStress": (35.0 * 12) / 2,
            "Rolling3LapDelta": 0.45,
            "StintDeltaSlope": 0.08,
            "StintDeltaAccel": 0.02,
        }
        pred = predict_future_delta(model, state)
        self.assertGreater(pred, -1.0)
        self.assertLess(pred, 4.0)

        res = evaluate_pit_strategy(
            model=model,
            current_lap=20,
            total_laps=53,
            compound="HARD",
            tyre_life=10,
            stint=2,
            track_temp=36.0,
            air_temp=26.0,
            rolling_3lap_delta=0.35,
            stint_slope=0.02,
            stint_acceleration=0.0,
        )
        self.assertIn("Decision", res)
        self.assertIn("PredictedDelta_Plus3", res)


if __name__ == "__main__":
    unittest.main()
