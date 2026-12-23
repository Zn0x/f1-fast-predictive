import csv
import io
from pathlib import Path
import struct
import tempfile
import unittest

from fastapi.testclient import TestClient

import src.api as api_module
from src.database import TelemetryDB
from src.tactical_advisor import PRIORITY_CRITICAL, PRIORITY_NORMAL, TacticalVoiceAdvisor
from src.tire_monitor import (
    LMU_MEM_SIZE,
    SCORING_INFO_OFFSET,
    SCORING_INFO_SIZE,
    TELEM_NUM_VEHICLES_OFFSET,
    TELEM_VEHICLE_SIZE,
    TELEM_VEHICLES_OFFSET,
    VEHICLE_SIZE,
    VEHICLES_OFFSET,
    TelemetrySnapshot,
    TireMonitor,
    rF2ScoringInfo,
    rF2VehicleScoring,
    rF2VehicleTelemetry,
)


def _make_driving_weather_buf(
    *,
    lap: int,
    throttle: float,
    brake: float,
    brake_temp_c: float,
    speed_ms: float = 50.0,
    rain: float = 0.0,
    wetness: float = 0.0,
    compound: str = "Medium",
) -> bytes:
    buf = bytearray(LMU_MEM_SIZE)
    si = rF2ScoringInfo()
    si.mTrackName = b"Spa-Francorchamps"
    si.mSession = 10
    si.mCurrentET = 200.0
    si.mEndET = 2700.0
    si.mLapDist = 7004.0
    si.mRaining = rain
    si.mAvgPathWetness = wetness
    buf[SCORING_INFO_OFFSET : SCORING_INFO_OFFSET + SCORING_INFO_SIZE] = bytes(si)

    sv = rF2VehicleScoring()
    sv.mID = 5
    sv.mDriverName = b"Sebas"
    sv.mVehicleName = b"Ferrari 499P #51"
    sv.mIsPlayer = True
    sv.mPlace = 1
    sv.mTotalLaps = lap
    sv.mLastLapTime = 135.0
    sv.mLocalVel.z = speed_ms
    buf[VEHICLES_OFFSET : VEHICLES_OFFSET + VEHICLE_SIZE] = bytes(sv)

    struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, 1)
    tv = rF2VehicleTelemetry()
    tv.mID = 5
    tv.mVehicleName = b"Ferrari 499P #51"
    tv.mTrackName = b"Spa-Francorchamps"
    tv.mFuel = 50.0
    tv.mFuelCapacity = 90.0
    tv.mFrontTireCompoundName = compound.encode("utf-8")[:17]
    tv.mFilteredThrottle = throttle
    tv.mFilteredBrake = brake
    for i in range(4):
        tv.mWheel[i].mWear = 0.90
        tv.mWheel[i].mTemperature[1] = 88.0 + 273.15
        tv.mWheel[i].mBrakeTemp = brake_temp_c + 273.15
    buf[TELEM_VEHICLES_OFFSET : TELEM_VEHICLES_OFFSET + TELEM_VEHICLE_SIZE] = bytes(tv)
    return bytes(buf)


class TestWeatherAndDrivingTelemetry(unittest.TestCase):
    def test_tire_monitor_tracks_weather_coasting_full_throttle_and_brake_temps(self):
        monitor = TireMonitor()

        # 4 muestras en vuelta 1: 2 full throttle (50%), 1 coasting (25%), 1 braking (25%) con freno a 720°C
        monitor.update_from_raw(
            _make_driving_weather_buf(lap=1, throttle=1.0, brake=0.0, brake_temp_c=450.0, rain=0.0, wetness=0.0)
        )
        monitor.update_from_raw(
            _make_driving_weather_buf(lap=1, throttle=0.98, brake=0.0, brake_temp_c=460.0, rain=0.15, wetness=0.18)
        )
        monitor.update_from_raw(
            _make_driving_weather_buf(lap=1, throttle=0.01, brake=0.0, brake_temp_c=470.0, rain=0.35, wetness=0.40)
        )
        snap_mid = monitor.update_from_raw(
            _make_driving_weather_buf(lap=1, throttle=0.0, brake=0.90, brake_temp_c=720.0, rain=0.35, wetness=0.40)
        )
        assert snap_mid is not None
        self.assertEqual(snap_mid.track_condition, "MOJADA")
        self.assertAlmostEqual(snap_mid.rain_intensity, 0.35, places=2)
        self.assertAlmostEqual(snap_mid.track_wetness, 0.40, places=2)
        self.assertAlmostEqual(snap_mid.brake_temp_max_c or 0.0, 720.0, places=1)

        # Cruza meta (lap 2) -> cierra métricas de vuelta 1
        snap_lap2 = monitor.update_from_raw(
            _make_driving_weather_buf(lap=2, throttle=1.0, brake=0.0, brake_temp_c=480.0, rain=0.35, wetness=0.40)
        )
        assert snap_lap2 is not None
        self.assertAlmostEqual(snap_lap2.last_lap_coasting_pct or 0.0, 20.0, places=1)  # 1/5 (incluye tick del cruce)
        self.assertAlmostEqual(snap_lap2.last_lap_full_throttle_pct or 0.0, 60.0, places=1)  # 3/5
        self.assertAlmostEqual(snap_lap2.last_lap_max_brake_temp_c or 0.0, 720.0, places=1)

    def test_tactical_advisor_weather_crossover_and_brake_overheat_alerts(self):
        advisor = TacticalVoiceAdvisor(cooldown_seconds=90.0, cooldown_laps=2)

        base = TelemetrySnapshot(
            timestamp=10.0,
            connected=True,
            driver_name="Sebas",
            vehicle_name="Ferrari 499P",
            lap_number=4,
            in_pits=False,
            last_lap_time=135.0,
            gap_ahead=3.0,
            fuel_liters=45.0,
            compound="Medium",
            rain_intensity=0.0,
            track_wetness=0.0,
            track_condition="SECA",
            brake_temp_max_c=500.0,
        )
        self.assertEqual(advisor.check_safety_and_weather_alerts(base, now=10.0), [])

        # Empieza a llover + pista ya mojada al 35% + frenos sobrecalentados a 890°C
        wet_hot = TelemetrySnapshot(
            **{
                **base.__dict__,
                "rain_intensity": 0.25,
                "track_wetness": 0.35,
                "track_condition": "MOJADA",
                "brake_temp_max_c": 890.0,
            }
        )
        calls = advisor.check_safety_and_weather_alerts(wet_hot, now=20.0)
        cats = {c.category: c for c in calls}
        self.assertIn("weather_rain_start", cats)
        self.assertIn("weather_wet_crossover", cats)
        self.assertEqual(cats["weather_wet_crossover"].priority, PRIORITY_CRITICAL)
        self.assertIn("brake_overheat", cats)
        self.assertEqual(cats["brake_overheat"].priority, PRIORITY_CRITICAL)

        # Cooldown evita repeticiones en el siguiente tick
        self.assertEqual(advisor.check_safety_and_weather_alerts(wet_hot, now=25.0), [])

        # Con gomas Wet y pista secándose <= 10% -> crossover a slicks
        drying = TelemetrySnapshot(
            **{
                **base.__dict__,
                "lap_number": 8,
                "compound": "Wet",
                "rain_intensity": 0.0,
                "track_wetness": 0.08,
                "track_condition": "SECA",
                "brake_temp_max_c": 520.0,
            }
        )
        dry_calls = advisor.check_safety_and_weather_alerts(drying, now=200.0)
        self.assertEqual(len(dry_calls), 1)
        self.assertEqual(dry_calls[0].category, "weather_dry_crossover")
        self.assertEqual(dry_calls[0].priority, PRIORITY_NORMAL)

    def test_api_persists_and_exports_driving_and_weather_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = TelemetryDB(Path(tmpdir) / "drive_test.db")
            api_module.set_database(db)
            client = TestClient(api_module.app)
            try:
                client.post("/reset", json={"sim": "LMU", "track_name": "Spa", "car_name": "Ferrari 499P"})
                r = client.post(
                    "/lap",
                    json={
                        "lap_number": 2,
                        "total_laps": 20,
                        "lap_time_seconds": 136.5,
                        "compound": "MEDIUM",
                        "tyre_life": 2,
                        "stint": 1,
                        "track_temp": 26.0,
                        "air_temp": 19.0,
                        "sim": "LMU",
                        "track_name": "Spa",
                        "car_name": "Ferrari 499P",
                        "coasting_pct": 11.4,
                        "full_throttle_pct": 68.2,
                        "max_brake_temp_c": 745.0,
                        "track_wetness": 0.15,
                        "rain_intensity": 0.10,
                    },
                )
                self.assertEqual(r.status_code, 200)

                csv_resp = client.get("/export/csv")
                rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
                self.assertEqual(len(rows), 1)
                self.assertAlmostEqual(float(rows[0]["coasting_pct"]), 11.4, places=1)
                self.assertAlmostEqual(float(rows[0]["full_throttle_pct"]), 68.2, places=1)
                self.assertAlmostEqual(float(rows[0]["max_brake_temp_c"]), 745.0, places=1)
                self.assertAlmostEqual(float(rows[0]["track_wetness"]), 0.15, places=2)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
