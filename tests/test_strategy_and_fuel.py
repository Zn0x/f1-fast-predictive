import unittest

from src.fuelcalculator import (
    calculate_clean_fuel_consumption,
    calculate_fuel_strategy,
    calculate_trimmed_lap_average,
    kg_to_liters,
    liters_to_kg,
)
from src.strategy import (
    compare_stop_strategies,
    detect_tire_cliff,
    evaluate_pit_strategy,
    evaluate_undercut,
    load_trained_model,
    normalize_dry_compound,
)


class TestFuelCalculator(unittest.TestCase):
    def test_unit_conversions(self):
        self.assertAlmostEqual(liters_to_kg(100.0), 75.0, places=3)
        self.assertAlmostEqual(kg_to_liters(75.0), 100.0, places=3)

    def test_clean_fuel_consumption_discards_dirty_laps_and_uses_rolling_window(self):
        records = [
            {"fuel_used_l": 1.40, "lap_time_s": 118.0, "is_out_lap": True},
            {"fuel_used_l": 2.60, "lap_time_s": 90.2},
            {"fuel_used_l": 2.62, "lap_time_s": 90.0},
            {"fuel_used_l": 1.35, "lap_time_s": 122.0, "is_fcy_sc": True},
            {"fuel_used_l": 2.10, "lap_time_s": 105.0, "is_in_lap": True},
            # Vuelta lenta no marcada explícitamente como SC (> 107% de la mediana ~90s)
            {"fuel_used_l": 1.80, "lap_time_s": 102.0},
            # Últimas 5 vueltas limpias (ritmo más agresivo -> 2.80 L/v)
            {"fuel_used_l": 2.78, "lap_time_s": 89.8},
            {"fuel_used_l": 2.80, "lap_time_s": 89.7},
            {"fuel_used_l": 2.82, "lap_time_s": 89.9},
            {"fuel_used_l": 2.79, "lap_time_s": 89.8},
            {"fuel_used_l": 2.81, "lap_time_s": 89.9},
        ]
        res = calculate_clean_fuel_consumption(records, window=5)
        self.assertEqual(res["clean_laps_used"], 5)
        self.assertEqual(res["total_clean_laps"], 7)
        self.assertEqual(res["discarded_laps"], 4)
        self.assertAlmostEqual(res["fuel_per_lap_liters"], 2.800, places=3)
        self.assertAlmostEqual(res["max_clean_fuel_per_lap"], 2.820, places=3)

    def test_fuel_strategy_evaluates_net_gain_of_saving_stop(self):
        # 45 min @ 90s = 30 vueltas; +2 margen = 32 vueltas * 3.2L = 102.4L (> 100L -> 1 stop push)
        # Save -6% = 96.3L (<= 100L -> 0 stops save). Pit loss 25s vs 30 * 0.35s = 10.5s -> conviene ahorrar!
        plan = calculate_fuel_strategy(
            avg_lap_time_sec=90.0,
            fuel_per_lap_liters=3.2,
            race_minutes=45,
            tank_capacity_liters=100.0,
            pit_loss_seconds=25.0,
            lift_and_coast_time_loss_s=0.35,
        )
        self.assertEqual(plan["pit_stops_push"], 1)
        self.assertEqual(plan["pit_stops_save"], 0)
        self.assertTrue(plan["can_save_a_stop"])
        self.assertTrue(plan["recommend_fuel_save"])
        self.assertGreater(plan["net_time_gain_saving_stop_s"], 0.0)

    def test_trimmed_lap_average(self):
        stats = calculate_trimmed_lap_average([89.0, 90.0, 90.2, 90.4, 99.0], trim_n=1)
        self.assertEqual(stats["used_laps"], 3)
        self.assertAlmostEqual(stats["average_lap_time"], 90.2, places=3)


class TestStrategyEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_trained_model()

    def test_compound_fallback_never_raises_keyerror(self):
        comp, hardness, is_fb = normalize_dry_compound("WET")
        self.assertEqual((comp, hardness, is_fb), ("MEDIUM", 2, True))

        res = evaluate_pit_strategy(
            model=self.model,
            current_lap=12,
            total_laps=50,
            compound="INTERMEDIATE",
            tyre_life=10,
            stint=1,
            track_temp=22.0,
            air_temp=18.0,
            rolling_3lap_delta=0.4,
            stint_slope=0.05,
        )
        self.assertIn("CompoundWarning", res)

    def test_compare_stop_strategies_recommends_pit_before_cliff_over_full_race(self):
        # Soft con 17 vueltas y 25 vueltas restantes en pista caliente -> 0 paradas pierde muchísimo más que 1 parada
        comp = compare_stop_strategies(
            current_lap=18,
            total_laps=43,
            compound="SOFT",
            tyre_life=17,
            rolling_3lap_delta=1.0,
            predicted_delta_plus3=1.5,
            track_temp=42.0,
            pit_loss_seconds=21.5,
        )
        self.assertGreaterEqual(comp["recommended_stops"], 1)
        self.assertLess(comp["one_stop_best_loss_s"], comp["zero_stop_loss_s"])
        self.assertIsNotNone(comp["optimal_pit_lap"])
        self.assertIsNotNone(comp["pit_window"])

    def test_detect_tire_cliff_and_undercut(self):
        cliff = detect_tire_cliff(
            rolling_3lap_delta=1.10,
            predicted_delta_plus3=1.55,
            stint_slope=0.30,
            tyre_wear_pct=28.0,
            wear_laps_remaining=2.0,
        )
        self.assertTrue(cliff["cliff_detected"])
        self.assertEqual(cliff["cliff_risk"], "CRITICAL")

        undercut_ok = evaluate_undercut(
            gap_ahead=1.0,
            gap_behind=12.0,
            tyre_life=14,
            rolling_3lap_delta=0.90,
            predicted_delta_plus3=1.20,
            pit_loss_seconds=21.5,
            in_pit_window=True,
        )
        self.assertTrue(undercut_ok["viable"])

        undercut_traffic = evaluate_undercut(
            gap_ahead=1.0,
            gap_behind=1.5,
            tyre_life=14,
            rolling_3lap_delta=0.90,
            predicted_delta_plus3=1.20,
            pit_loss_seconds=21.5,
            in_pit_window=True,
        )
        self.assertFalse(undercut_traffic["viable"])


if __name__ == "__main__":
    unittest.main()
