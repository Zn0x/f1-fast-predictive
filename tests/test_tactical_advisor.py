import struct
import unittest

from src.race_engineer import PriorityVoiceQueue
from src.tactical_advisor import (
    PRIORITY_CRITICAL,
    PRIORITY_NORMAL,
    TacticalVoiceAdvisor,
)
from src.tire_monitor import (
    LMU_MEM_SIZE,
    TELEM_NUM_VEHICLES_OFFSET,
    TELEM_VEHICLE_SIZE,
    TELEM_VEHICLES_OFFSET,
    VEHICLE_SIZE,
    VEHICLES_OFFSET,
    TelemetrySnapshot,
    TireMonitor,
    WheelState,
    rF2VehicleScoring,
    rF2VehicleTelemetry,
)


def _make_snapshot(
    *,
    lap: int,
    last_lap_time: float = 95.0,
    gap_ahead_s: float | None = 1.5,
    last_lap_ahead_s: float | None = 95.4,
    in_pits_ahead: bool = False,
    front_temp: float = 90.0,
    rear_temp: float = 88.0,
    front_wear: float = 82.0,
    rear_wear: float = 80.0,
) -> TelemetrySnapshot:
    wheels = {
        "FL": WheelState("FL", front_wear, front_temp, "óptima", False),
        "FR": WheelState("FR", front_wear, front_temp, "óptima", False),
        "RL": WheelState("RL", rear_wear, rear_temp, "óptima", False),
        "RR": WheelState("RR", rear_wear, rear_temp, "óptima", False),
    }
    crit_wear = min(front_wear, rear_wear)
    crit_wheel = "FL" if front_wear <= rear_wear else "RL"
    return TelemetrySnapshot(
        timestamp=100.0,
        connected=True,
        driver_name="Sebas",
        vehicle_name="Ferrari 499P",
        lap_number=lap,
        in_pits=False,
        last_lap_time=last_lap_time,
        gap_ahead=gap_ahead_s if gap_ahead_s is not None else 0.0,
        fuel_liters=35.0,
        compound="Medium",
        wheels=wheels,
        critical_wheel=crit_wheel,
        critical_wear_pct=crit_wear,
        rival_ahead_name="Rival #7",
        gap_ahead_s=gap_ahead_s,
        last_lap_ahead_s=last_lap_ahead_s,
        in_pits_ahead=in_pits_ahead,
    )


class TestSameClassRivalExtraction(unittest.TestCase):
    def test_extracts_same_class_rival_ahead_and_behind_ignoring_other_class(self):
        buf = bytearray(LMU_MEM_SIZE)

        def _put_scoring(idx: int, v: rF2VehicleScoring):
            off = VEHICLES_OFFSET + idx * VEHICLE_SIZE
            buf[off : off + VEHICLE_SIZE] = bytes(v)

        # P1 Hypercar (líder)
        v1 = rF2VehicleScoring()
        v1.mID = 1
        v1.mDriverName = b"Leader"
        v1.mVehicleClass = b"Hypercar"
        v1.mPlace = 1
        v1.mTimeBehindLeader = 0.0
        _put_scoring(0, v1)

        # P2 Hypercar (rival inmediatamente adelante en nuestra clase!)
        v2 = rF2VehicleScoring()
        v2.mID = 2
        v2.mDriverName = b"Toyota #7"
        v2.mVehicleClass = b"Hypercar"
        v2.mPlace = 2
        v2.mTimeBehindLeader = 4.2
        v2.mLastLapTime = 95.8
        v2.mLastSector1 = 28.6
        v2.mLastSector2 = 63.0  # S2 = 34.4, S3 = 32.8
        v2.mInPits = True
        _put_scoring(1, v2)

        # P3 GT3 (otra clase en el medio -> debe ignorarse)
        v3 = rF2VehicleScoring()
        v3.mID = 3
        v3.mDriverName = b"GT3 Traffic"
        v3.mVehicleClass = b"LMGT3"
        v3.mPlace = 3
        v3.mTimeBehindLeader = 5.0
        v3.mLastLapTime = 104.0
        _put_scoring(2, v3)

        # P4 Hypercar (jugador)
        vp = rF2VehicleScoring()
        vp.mID = 4
        vp.mDriverName = b"Sebas"
        vp.mVehicleName = b"Ferrari 499P #51"
        vp.mVehicleClass = b"Hypercar"
        vp.mIsPlayer = True
        vp.mPlace = 4
        vp.mTotalLaps = 8
        vp.mTimeBehindLeader = 5.6
        vp.mTimeBehindNext = 0.6  # respecto al GT3 en P3
        vp.mLastLapTime = 95.2
        vp.mLastSector1 = 28.4
        vp.mLastSector2 = 62.6  # S2 = 34.2, S3 = 32.6
        _put_scoring(3, vp)

        # P5 Hypercar (rival inmediatamente atrás en nuestra clase)
        v5 = rF2VehicleScoring()
        v5.mID = 5
        v5.mDriverName = b"Porsche #6"
        v5.mVehicleClass = b"Hypercar"
        v5.mPlace = 5
        v5.mTimeBehindLeader = 7.9
        v5.mTimeBehindNext = 2.3
        _put_scoring(4, v5)

        struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, 1)
        tv = rF2VehicleTelemetry()
        tv.mID = 4
        tv.mVehicleName = b"Ferrari 499P #51"
        tv.mTrackName = b"Monza"
        tv.mFuel = 48.0
        tv.mFuelCapacity = 90.0
        tv.mFrontTireCompoundName = b"Medium"
        for i in range(4):
            tv.mWheel[i].mWear = 0.85
            tv.mWheel[i].mTemperature[1] = 88.0 + 273.15
        buf[TELEM_VEHICLES_OFFSET : TELEM_VEHICLES_OFFSET + TELEM_VEHICLE_SIZE] = bytes(tv)

        monitor = TireMonitor()
        snap = monitor.update_from_raw(bytes(buf))
        assert snap is not None

        self.assertEqual(snap.rival_ahead_name, "Toyota #7")
        # Gap contra P2 Hypercar = 5.6 - 4.2 = 1.4s (ignora el 0.6s contra el GT3)
        self.assertAlmostEqual(snap.gap_ahead_s or 0.0, 1.4, places=3)
        self.assertAlmostEqual(snap.last_lap_ahead_s or 0.0, 95.8, places=3)
        self.assertTrue(snap.in_pits_ahead)
        self.assertAlmostEqual(snap.gap_behind_s or 0.0, 2.3, places=3)
        assert snap.sector_delta_ahead is not None
        # Jugador 0.2s más rápido en cada sector -> -0.200
        self.assertAlmostEqual(snap.sector_delta_ahead["S1"] or 0.0, -0.2, places=3)
        self.assertAlmostEqual(snap.sector_delta_ahead["S2"] or 0.0, -0.2, places=3)
        self.assertAlmostEqual(snap.sector_delta_ahead["S3"] or 0.0, -0.2, places=3)


class TestTacticalVoiceAdvisor(unittest.TestCase):
    def test_closing_in_suggests_tc_down_and_respects_cooldown(self):
        advisor = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)

        snap1 = _make_snapshot(
            lap=5,
            last_lap_time=94.8,
            last_lap_ahead_s=95.3,
            gap_ahead_s=1.4,
            rear_wear=82.0,
            rear_temp=89.0,
        )
        calls1 = advisor.evaluate_lap(snap1, now=100.0)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0].category, "closing_in")
        self.assertIn("bajar uno de TC", calls1[0].message)

        # En la vuelta siguiente (dentro de cooldown de 90s y 2 vueltas) NO repite
        snap2 = _make_snapshot(
            lap=6,
            last_lap_time=94.7,
            last_lap_ahead_s=95.2,
            gap_ahead_s=1.1,
            rear_wear=80.0,
            rear_temp=90.0,
        )
        self.assertEqual(advisor.evaluate_lap(snap2, now=140.0), [])

        # Pasado el cooldown (>90s y >=2 vueltas) puede volver a avisar
        snap3 = _make_snapshot(
            lap=8,
            last_lap_time=94.6,
            last_lap_ahead_s=95.1,
            gap_ahead_s=1.2,
            rear_wear=78.0,
            rear_temp=90.0,
        )
        calls3 = advisor.evaluate_lap(snap3, now=210.0)
        self.assertEqual(len(calls3), 1)
        self.assertEqual(calls3[0].category, "closing_in")

    def test_dirty_air_over_two_laps_with_rising_front_temp_suggests_brake_bias(self):
        advisor = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)

        # Vuelta 1 y 2 en aire sucio (< 1.0s): todavía no dispara (> 2 vueltas)
        self.assertEqual(
            advisor.evaluate_lap(
                _make_snapshot(lap=4, gap_ahead_s=0.8, last_lap_ahead_s=95.0, front_temp=92.0),
                now=100.0,
            ),
            [],
        )
        self.assertEqual(
            advisor.evaluate_lap(
                _make_snapshot(lap=5, gap_ahead_s=0.7, last_lap_ahead_s=95.0, front_temp=94.0),
                now=195.0,
            ),
            [],
        )

        # Vuelta 3 consecutiva en aire sucio con delanteras subiendo a 97°C -> dispara Brake Bias -0.5% / undercut
        calls = advisor.evaluate_lap(
            _make_snapshot(lap=6, gap_ahead_s=0.6, last_lap_ahead_s=95.0, front_temp=97.0),
            now=290.0,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].category, "dirty_air")
        self.assertIn("Brake Bias menos 0.5", calls[0].message)
        self.assertIn("undercut", calls[0].message.lower())

    def test_rival_enters_pits_recommends_box_if_worn_or_overcut_if_healthy(self):
        # Caso A: gomas sanas (82%) -> overcut de 2 vueltas
        advisor_healthy = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)
        advisor_healthy.check_live_events(
            _make_snapshot(lap=10, in_pits_ahead=False, front_wear=82.0, rear_wear=80.0),
            tyre_life=6,
            now=100.0,
        )
        calls_overcut = advisor_healthy.check_live_events(
            _make_snapshot(lap=10, in_pits_ahead=True, front_wear=82.0, rear_wear=80.0),
            tyre_life=6,
            now=101.0,
        )
        self.assertEqual(len(calls_overcut), 1)
        self.assertEqual(calls_overcut[0].category, "rival_pitted")
        self.assertEqual(calls_overcut[0].priority, PRIORITY_NORMAL)
        self.assertIn("overcut", calls_overcut[0].message.lower())

        # Sigue en boxes en el tick siguiente -> no repite
        self.assertEqual(
            advisor_healthy.check_live_events(
                _make_snapshot(lap=10, in_pits_ahead=True, front_wear=82.0, rear_wear=80.0),
                tyre_life=6,
                now=102.0,
            ),
            [],
        )

        # Caso B: gomas gastadas (48%) -> box inmediato (PRIORIDAD CRÍTICA)
        advisor_worn = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)
        advisor_worn.check_live_events(
            _make_snapshot(lap=15, in_pits_ahead=False, front_wear=48.0, rear_wear=52.0),
            tyre_life=14,
            now=200.0,
        )
        calls_box = advisor_worn.check_live_events(
            _make_snapshot(lap=15, in_pits_ahead=True, front_wear=48.0, rear_wear=52.0),
            tyre_life=14,
            now=201.0,
        )
        self.assertEqual(len(calls_box), 1)
        self.assertEqual(calls_box[0].priority, PRIORITY_CRITICAL)
        self.assertIn("entrá ahora", calls_box[0].message.lower())

    def test_tight_fuel_margin_suggests_saving_map_and_prioritizes_critical(self):
        advisor = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)
        calls = advisor.evaluate_lap(
            _make_snapshot(lap=20, gap_ahead_s=5.0),
            fuel_margin_laps=0.9,
            now=300.0,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].category, "fuel_saving")
        self.assertEqual(calls[0].priority, PRIORITY_CRITICAL)
        self.assertIn("Engine Map de ahorro", calls[0].message)

        # Verificar que en PriorityVoiceQueue sale antes que un mensaje táctico normal
        vq = PriorityVoiceQueue(maxsize=4)
        vq.put("Recortando al rival", priority=PRIORITY_NORMAL, now=300.0)
        vq.put(calls[0].message, priority=calls[0].priority, now=300.0)
        self.assertEqual(vq.get_next_valid(now=301.0), calls[0].message)


if __name__ == "__main__":
    unittest.main()
