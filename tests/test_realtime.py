import struct
import unittest

import requests

from src.race_engineer import (
    VOICE_PRIORITY_CRITICAL,
    VOICE_PRIORITY_LOW,
    VOICE_PRIORITY_NORMAL,
    PriorityVoiceQueue,
    TireVoiceAdvisor,
    _safe_get,
    _safe_post,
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


def _build_single_car_raw(
    *,
    lap: int,
    last_lap_time: float,
    last_s1: float,
    last_s2_cum: float,
    track_name: str,
    fuel: float,
    fuel_cap: float,
    wear: tuple[float, float, float, float],
    compound: str = "Medium",
    in_pits: bool = False,
) -> bytes:
    buf = bytearray(LMU_MEM_SIZE)

    sv = rF2VehicleScoring()
    sv.mID = 7
    sv.mDriverName = b"Sebas"
    sv.mVehicleName = b"Ferrari 499P #51"
    sv.mIsPlayer = True
    sv.mTotalLaps = lap
    sv.mInPits = in_pits
    sv.mLastLapTime = last_lap_time
    sv.mLastSector1 = last_s1
    sv.mLastSector2 = last_s2_cum
    buf[VEHICLES_OFFSET : VEHICLES_OFFSET + VEHICLE_SIZE] = bytes(sv)

    struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, 1)

    tv = rF2VehicleTelemetry()
    tv.mID = 7
    tv.mElapsedTime = 500.0
    tv.mVehicleName = b"Ferrari 499P #51"
    tv.mTrackName = track_name.encode("utf-8")[:63]
    tv.mFuel = fuel
    tv.mFuelCapacity = fuel_cap
    tv.mFrontTireCompoundName = compound.encode("utf-8")[:17]
    tv.mRearTireCompoundName = compound.encode("utf-8")[:17]
    for idx in range(4):
        tv.mWheel[idx].mWear = wear[idx]
        tv.mWheel[idx].mTemperature[1] = 90.0 + 273.15
    buf[TELEM_VEHICLES_OFFSET : TELEM_VEHICLES_OFFSET + TELEM_VEHICLE_SIZE] = bytes(tv)

    return bytes(buf)


class TestRealtimeModules(unittest.TestCase):
    def test_tire_monitor_extracts_sectors_track_tank_and_tire_only_stint(self):
        monitor = TireMonitor()

        # Vuelta 5: S1=28.5, S2_cum=62.7 (S2=34.2), Lap=95.0 (S3=32.3)
        raw1 = _build_single_car_raw(
            lap=5,
            last_lap_time=95.0,
            last_s1=28.5,
            last_s2_cum=62.7,
            track_name="Monza",
            fuel=45.0,
            fuel_cap=90.0,
            wear=(0.70, 0.72, 0.74, 0.76),
        )
        snap1 = monitor.update_from_raw(raw1)
        assert snap1 is not None
        self.assertEqual(snap1.track_name, "Monza")
        self.assertAlmostEqual(snap1.fuel_capacity_liters, 90.0, places=1)
        self.assertAlmostEqual(snap1.last_s1_s or 0.0, 28.5, places=3)
        self.assertAlmostEqual(snap1.last_s2_s or 0.0, 34.2, places=3)
        self.assertAlmostEqual(snap1.last_s3_s or 0.0, 32.3, places=3)
        self.assertAlmostEqual(snap1.avg_wear_pct or 0.0, 73.0, places=1)
        self.assertEqual(snap1.stint_number, 1)

        # Parada solo de neumáticos (sin recarga de combustible: sigue en 45.0L, pero wear sube a 1.0)
        raw2 = _build_single_car_raw(
            lap=6,
            last_lap_time=112.0,
            last_s1=29.0,
            last_s2_cum=64.0,
            track_name="Monza",
            fuel=45.0,
            fuel_cap=90.0,
            wear=(1.0, 1.0, 1.0, 1.0),
            in_pits=True,
        )
        snap2 = monitor.update_from_raw(raw2)
        assert snap2 is not None
        self.assertEqual(snap2.stint_number, 2)

    def test_priority_voice_queue_orders_critical_first_and_drops_expired(self):
        vq = PriorityVoiceQueue(maxsize=3)
        vq.put("Resumen viejo", priority=VOICE_PRIORITY_LOW, ttl_seconds=5.0, now=100.0)
        vq.put("Ventana abierta", priority=VOICE_PRIORITY_NORMAL, ttl_seconds=20.0, now=100.0)
        vq.put("BOX BOX", priority=VOICE_PRIORITY_CRITICAL, ttl_seconds=20.0, now=100.0)

        # Debe salir primero BOX BOX (prioridad crítica)
        self.assertEqual(vq.get_next_valid(now=102.0), "BOX BOX")
        # Luego Ventana abierta
        self.assertEqual(vq.get_next_valid(now=103.0), "Ventana abierta")
        # En t=110.0 "Resumen viejo" ya venció (TTL 5s), metemos señal de cierre para comprobar que lo saltea
        vq.put(None, priority=VOICE_PRIORITY_LOW, ttl_seconds=0.0, now=110.0)
        self.assertIsNone(vq.get_next_valid(now=110.0))

    def test_tire_voice_advisor_cooldown(self):
        advisor = TireVoiceAdvisor(critical_wear_pct=40.0, cooldown_seconds=60.0)
        snap = TelemetrySnapshot(
            timestamp=1.0,
            connected=True,
            driver_name="Sebas",
            vehicle_name="Ferrari 499P",
            lap_number=10,
            in_pits=False,
            last_lap_time=95.0,
            gap_ahead=1.0,
            fuel_liters=30.0,
            compound="Medium",
            wheels={
                "FL": WheelState("FL", 35.0, 95.0, "óptima", False, 3.0, 11.7),
                "FR": WheelState("FR", 60.0, 90.0, "óptima", False, 2.0, 30.0),
                "RL": WheelState("RL", 65.0, 88.0, "óptima", False, 2.0, 32.5),
                "RR": WheelState("RR", 66.0, 88.0, "óptima", False, 2.0, 33.0),
            },
            critical_wheel="FL",
            critical_wear_pct=35.0,
            critical_laps_remaining=11.7,
        )
        alerts1 = advisor.check_critical_alerts(snap, now=100.0)
        self.assertEqual(len(alerts1), 1)
        # Dentro de cooldown (30s después) -> no repite
        self.assertEqual(advisor.check_critical_alerts(snap, now=130.0), [])
        # Pasado el cooldown (65s después) -> vuelve a avisar
        self.assertEqual(len(advisor.check_critical_alerts(snap, now=165.0)), 1)

    def test_false_zero_nan_and_subnormal_wear_never_trigger_critical_alert(self):
        monitor = TireMonitor()
        # Subnormal (1e-5), 0.0, NaN y 0.0 con temp válida en vuelta 0 -> todos deben quedar en None, sin rueda crítica
        raw = _build_single_car_raw(
            lap=0,
            last_lap_time=0.0,
            last_s1=0.0,
            last_s2_cum=0.0,
            track_name="Monza",
            fuel=50.0,
            fuel_cap=90.0,
            wear=(1e-5, 0.0, float("nan"), 0.0),
        )
        snap = monitor.update_from_raw(raw)
        assert snap is not None
        self.assertIsNone(snap.critical_wheel)
        self.assertIsNone(snap.critical_wear_pct)
        for w in ("FL", "FR", "RL", "RR"):
            self.assertIsNone(snap.wheels[w].wear_pct)
            self.assertIsNotNone(snap.wheels[w].temp_c)

        # Incluso si llega un snapshot sintético con 0.0 / NaN sin vuelta válida ni pinchadura, el asesor de voz NO dispara alerta
        advisor = TireVoiceAdvisor(critical_wear_pct=40.0, cooldown_seconds=60.0)
        synthetic = TelemetrySnapshot(
            timestamp=1.0,
            connected=True,
            driver_name="Sebas",
            vehicle_name="Ferrari 499P",
            lap_number=0,
            in_pits=False,
            last_lap_time=0.0,
            gap_ahead=0.0,
            fuel_liters=50.0,
            compound="Medium",
            wheels={
                "FL": WheelState("FL", 0.0, 58.0, "fría", False),
                "FR": WheelState("FR", float("nan"), 59.0, "fría", False),
                "RL": WheelState("RL", None, 55.0, "fría", False),
                "RR": WheelState("RR", 0.0, 54.0, "fría", False),
            },
            critical_wheel="FL",
            critical_wear_pct=0.0,
            clean_laps_recorded=0,
        )
        self.assertEqual(advisor.check_critical_alerts(synthetic, now=100.0), [])

    def test_safe_http_helpers_never_raise_on_connection_error(self):
        with requests.Session() as s:
            # Puerto cerrado intencionalmente
            self.assertIsNone(_safe_post(s, "http://127.0.0.1:1/lap", json_body={}, timeout=0.2))
            self.assertIsNone(_safe_get(s, "http://127.0.0.1:1/fuel-plan", timeout=0.2))


if __name__ == "__main__":
    unittest.main()
