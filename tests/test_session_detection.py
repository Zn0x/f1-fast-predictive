import os
import struct
import unittest

from src.race_engineer import parse_args
from src.tire_monitor import (
    LMU_MEM_SIZE,
    SCORING_INFO_OFFSET,
    SCORING_INFO_SIZE,
    TELEM_NUM_VEHICLES_OFFSET,
    TELEM_VEHICLE_SIZE,
    TELEM_VEHICLES_OFFSET,
    VEHICLE_SIZE,
    VEHICLES_OFFSET,
    TireMonitor,
    map_session_type,
    rF2ScoringInfo,
    rF2VehicleScoring,
    rF2VehicleTelemetry,
)


def _build_session_buffer(
    *,
    m_session: int,
    track_name: str = "Spa-Francorchamps",
    scoring_offset: int = SCORING_INFO_OFFSET,
    wear: tuple[float, float, float, float] = (0.90, 0.90, 0.88, 0.88),
    temps: tuple[float, float, float, float] = (88.0, 88.0, 89.0, 89.0),
) -> bytes:
    buf = bytearray(LMU_MEM_SIZE)

    si = rF2ScoringInfo()
    si.mTrackName = track_name.encode("utf-8")[:63]
    si.mSession = m_session
    si.mCurrentET = 120.0
    si.mEndET = 2700.0
    si.mLapDist = 7004.0
    buf[scoring_offset : scoring_offset + SCORING_INFO_SIZE] = bytes(si)

    sv = rF2VehicleScoring()
    sv.mID = 10
    sv.mDriverName = b"Sebas"
    sv.mVehicleName = b"Ferrari 499P #51"
    sv.mIsPlayer = True
    sv.mPlace = 1
    sv.mTotalLaps = 3
    buf[VEHICLES_OFFSET : VEHICLES_OFFSET + VEHICLE_SIZE] = bytes(sv)

    struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, 1)
    tv = rF2VehicleTelemetry()
    tv.mID = 10
    tv.mVehicleName = b"Ferrari 499P #51"
    tv.mTrackName = track_name.encode("utf-8")[:63]
    tv.mFuel = 50.0
    tv.mFuelCapacity = 90.0
    tv.mFrontTireCompoundName = b"Medium"
    for i in range(4):
        tv.mWheel[i].mWear = wear[i]
        tv.mWheel[i].mTemperature[1] = temps[i] + 273.15
    buf[TELEM_VEHICLES_OFFSET : TELEM_VEHICLES_OFFSET + TELEM_VEHICLE_SIZE] = bytes(tv)

    return bytes(buf)


class TestAutomaticSessionDetection(unittest.TestCase):
    def test_map_session_type_ranges(self):
        for s in range(0, 5):
            self.assertEqual(map_session_type(s), "PRACTICE")
        for s in range(5, 9):
            self.assertEqual(map_session_type(s), "QUALY")
        self.assertEqual(map_session_type(9), "WARMUP")
        for s in range(10, 14):
            self.assertEqual(map_session_type(s), "RACE")
        self.assertEqual(map_session_type(-1), "UNKNOWN")
        self.assertEqual(map_session_type(99), "UNKNOWN")

    def test_tire_monitor_reads_msession_standard_and_shifted_offsets(self):
        monitor = TireMonitor()

        snap_prac = monitor.update_from_raw(_build_session_buffer(m_session=1))
        assert snap_prac is not None
        self.assertEqual(snap_prac.session_type, "PRACTICE")

        snap_qualy = monitor.update_from_raw(_build_session_buffer(m_session=5))
        assert snap_qualy is not None
        self.assertEqual(snap_qualy.session_type, "QUALY")

        snap_warmup = monitor.update_from_raw(_build_session_buffer(m_session=9))
        assert snap_warmup is not None
        self.assertEqual(snap_warmup.session_type, "WARMUP")

        snap_race = monitor.update_from_raw(_build_session_buffer(m_session=10))
        assert snap_race is not None
        self.assertEqual(snap_race.session_type, "RACE")

        # Verificar sonda por mTrackName si rF2ScoringInfo estuviera desplazado (ej. offset 512)
        monitor_shifted = TireMonitor()
        snap_shifted = monitor_shifted.update_from_raw(
            _build_session_buffer(m_session=6, scoring_offset=512)
        )
        assert snap_shifted is not None
        self.assertEqual(snap_shifted.session_type, "QUALY")

    def test_setup_overlay_auto_mode_switches_from_practice_to_qualy_to_race(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from src.setup_overlay import SetupOverlayWindow

        app = QApplication.instance() or QApplication([])
        monitor = TireMonitor()
        window = SetupOverlayWindow(monitor=monitor, poll_monitor=False, session_mode="AUTO")
        try:
            # 1. Práctica (mSession = 1)
            snap_p = monitor.update_from_raw(_build_session_buffer(m_session=1))
            window.apply_snapshot(snap_p)
            self.assertIn("PRÁCTICA", window.lbl_mode.text())
            self.assertEqual(window.tiles["MAP"].lbl_value.text(), "BASE (TEST)")

            # 2. Clasificación (mSession = 5) -> cambia solo a QUALY + MAX PUSH + -1 TC
            snap_q = monitor.update_from_raw(_build_session_buffer(m_session=5))
            window.apply_snapshot(snap_q)
            self.assertIn("QUALY", window.lbl_mode.text())
            self.assertEqual(window.tiles["MAP"].lbl_value.text(), "MAX PUSH")
            self.assertEqual(window.tiles["TC"].lbl_value.text(), "-1 (PUSH)")

            # 3. Carrera (mSession = 10) con traseras calientes -> cambia solo a CARRERA + +1 TC
            snap_r = monitor.update_from_raw(
                _build_session_buffer(
                    m_session=10,
                    wear=(0.86, 0.85, 0.70, 0.69),
                    temps=(88.0, 89.0, 104.0, 103.0),
                )
            )
            window.apply_snapshot(snap_r)
            self.assertIn("CARRERA", window.lbl_mode.text())
            self.assertEqual(window.tiles["TC"].lbl_value.text(), "+2 TC")
        finally:
            window.close()
            app.processEvents()

    def test_cli_defaults_to_auto_and_allows_optional_overrides(self):
        self.assertEqual(parse_args([]).mode, "auto")
        self.assertEqual(parse_args(["--overlay"]).mode, "auto")
        self.assertEqual(parse_args(["--race"]).mode, "race")
        self.assertEqual(parse_args(["--qualy"]).mode, "qualy")
        self.assertEqual(parse_args(["--practice"]).mode, "practice")
        self.assertEqual(parse_args(["--mode", "qualy"]).mode, "qualy")

    def test_real_temps_race_duration_and_fcy_latching_from_scoring_info(self):
        from src.race_engineer import build_valid_lap_payload, resolve_race_duration

        def _make_buf(
            *,
            lap: int,
            track_temp: float,
            air_temp: float,
            end_et: float,
            max_laps: int,
            yellow_state: int,
            fuel: float,
            wear: float,
            last_lap_time: float = 95.0,
        ) -> bytes:
            buf = bytearray(LMU_MEM_SIZE)
            si = rF2ScoringInfo()
            si.mTrackName = b"Spa-Francorchamps"
            si.mSession = 10
            si.mCurrentET = 300.0
            si.mEndET = end_et
            si.mMaxLaps = max_laps
            si.mLapDist = 7004.0
            si.mTrackTemp = track_temp
            si.mAmbientTemp = air_temp
            si.mYellowFlagState = yellow_state
            buf[SCORING_INFO_OFFSET : SCORING_INFO_OFFSET + SCORING_INFO_SIZE] = bytes(si)

            sv = rF2VehicleScoring()
            sv.mID = 10
            sv.mDriverName = b"Sebas"
            sv.mVehicleName = b"Ferrari 499P #51"
            sv.mIsPlayer = True
            sv.mPlace = 1
            sv.mTotalLaps = lap
            sv.mLastLapTime = last_lap_time
            buf[VEHICLES_OFFSET : VEHICLES_OFFSET + VEHICLE_SIZE] = bytes(sv)

            struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, 1)
            tv = rF2VehicleTelemetry()
            tv.mID = 10
            tv.mVehicleName = b"Ferrari 499P #51"
            tv.mTrackName = b"Spa-Francorchamps"
            tv.mFuel = fuel
            tv.mFuelCapacity = 90.0
            tv.mFrontTireCompoundName = b"Medium"
            for i in range(4):
                tv.mWheel[i].mWear = wear
                tv.mWheel[i].mTemperature[1] = 88.0 + 273.15
            buf[TELEM_VEHICLES_OFFSET : TELEM_VEHICLES_OFFSET + TELEM_VEHICLE_SIZE] = bytes(tv)
            return bytes(buf)

        monitor = TireMonitor()
        # Vuelta 2 en curso, carrera por tiempo de 20 minutos (mEndET=1200, mMaxLaps=INT_MAX), pista 36.4C, aire 24.2C
        snap1 = monitor.update_from_raw(
            _make_buf(
                lap=2,
                track_temp=36.4,
                air_temp=24.2,
                end_et=1200.0,
                max_laps=2147483647,
                yellow_state=0,
                fuel=50.0,
                wear=0.92,
            )
        )
        assert snap1 is not None
        self.assertAlmostEqual(snap1.track_temp_c or 0.0, 36.4, places=1)
        self.assertAlmostEqual(snap1.air_temp_c or 0.0, 24.2, places=1)
        self.assertIsNone(snap1.max_laps)
        self.assertAlmostEqual(snap1.session_end_et or 0.0, 1200.0, places=1)
        self.assertFalse(snap1.is_fcy_or_yellow)

        mins_timed, laps_timed = resolve_race_duration(snap1, avg_lap_time_s=95.0)
        self.assertEqual(mins_timed, 20)
        self.assertEqual(laps_timed, 13)

        # Durante la vuelta 2 aparece FCY (mYellowFlagState = 2)
        snap_fcy = monitor.update_from_raw(
            _make_buf(
                lap=2,
                track_temp=36.2,
                air_temp=24.0,
                end_et=1200.0,
                max_laps=2147483647,
                yellow_state=2,
                fuel=48.5,
                wear=0.91,
            )
        )
        assert snap_fcy is not None
        self.assertTrue(snap_fcy.is_fcy_or_yellow)

        # Al cruzar meta (lap 3) ya volvió bandera verde, pero last_lap_had_fcy debe quedar en True y NO sumar vuelta limpia
        snap_after = monitor.update_from_raw(
            _make_buf(
                lap=3,
                track_temp=36.2,
                air_temp=24.0,
                end_et=1200.0,
                max_laps=2147483647,
                yellow_state=0,
                fuel=47.5,
                wear=0.90,
                last_lap_time=122.0,
            )
        )
        assert snap_after is not None
        self.assertTrue(snap_after.last_lap_had_fcy)
        self.assertFalse(snap_after.last_lap_was_clean)
        self.assertEqual(snap_after.clean_laps_recorded, 0)

        payload = build_valid_lap_payload(
            snap_after,
            completed_laps=3,
            lap_time=122.0,
            tyre_life=3,
            current_stint=1,
            real_fuel=47.5,
            fuel_used_this_lap=2.5,
            is_pit_lap=False,
            current_track="Spa-Francorchamps",
            current_car="Ferrari 499P #51",
        )
        assert payload is not None
        self.assertEqual(payload["track_temp"], 36.2)
        self.assertEqual(payload["air_temp"], 24.0)
        self.assertTrue(payload["is_fcy_sc"])
        self.assertEqual(payload["total_laps"], 10)  # ceil(1200 / 122) = 10

        # Carrera por vueltas (mMaxLaps = 30)
        snap_laps = monitor.update_from_raw(
            _make_buf(
                lap=4,
                track_temp=35.0,
                air_temp=23.0,
                end_et=0.0,
                max_laps=30,
                yellow_state=0,
                fuel=45.0,
                wear=0.88,
            )
        )
        assert snap_laps is not None
        self.assertEqual(snap_laps.max_laps, 30)
        mins_l, laps_l = resolve_race_duration(snap_laps, avg_lap_time_s=90.0)
        self.assertEqual(laps_l, 30)
        self.assertEqual(mins_l, 45)


if __name__ == "__main__":
    unittest.main()
