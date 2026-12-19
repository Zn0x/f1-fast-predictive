import ctypes
import os
import struct
import unittest

from src.tire_monitor import (
    FUEL_OFFSET,
    LMU_MEM_SIZE,
    TELEM_NUM_VEHICLES_OFFSET,
    TELEM_VEHICLE_SIZE,
    TELEM_VEHICLES_OFFSET,
    VEHICLE_SIZE,
    VEHICLES_OFFSET,
    WHEEL_NAMES,
    TireMonitor,
    get_lmu_fuel,
    get_lmu_num_vehicles,
    get_lmu_player,
    rF2Vec3,
    rF2VehicleScoring,
    rF2VehicleTelemetry,
    rF2WheelTelemetry,
)


def _make_scoring_vehicle(
    *,
    vehicle_id: int,
    driver_name: str,
    vehicle_name: str,
    is_player: bool,
    total_laps: int = 1,
    in_pits: bool = False,
    last_lap_time: float = 95.4,
    time_into_lap: float = 0.0,
    estimated_lap_time: float = 95.0,
) -> rF2VehicleScoring:
    v = rF2VehicleScoring()
    v.mID = vehicle_id
    v.mDriverName = driver_name.encode("utf-8")[:31]
    v.mVehicleName = vehicle_name.encode("utf-8")[:63]
    v.mIsPlayer = is_player
    v.mTotalLaps = total_laps
    v.mInPits = in_pits
    v.mLastLapTime = last_lap_time
    v.mTimeIntoLap = time_into_lap
    v.mEstimatedLapTime = estimated_lap_time
    return v


def _make_telem_vehicle(
    *,
    vehicle_id: int,
    vehicle_name: str,
    fuel_liters: float,
    compound: str,
    wear_by_wheel: tuple[float, float, float, float],
    temp_c_by_wheel: tuple[float, float, float, float],
) -> rF2VehicleTelemetry:
    t = rF2VehicleTelemetry()
    t.mID = vehicle_id
    t.mElapsedTime = 123.45
    t.mVehicleName = vehicle_name.encode("utf-8")[:63]
    t.mFuel = fuel_liters
    t.mFuelCapacity = 100.0
    t.mFrontTireCompoundName = compound.encode("utf-8")[:17]
    t.mRearTireCompoundName = compound.encode("utf-8")[:17]
    for idx in range(4):
        w = t.mWheel[idx]
        w.mWear = wear_by_wheel[idx]
        kelvin = temp_c_by_wheel[idx] + 273.15
        w.mTemperature[0] = kelvin - 1.0
        w.mTemperature[1] = kelvin
        w.mTemperature[2] = kelvin + 1.0
        w.mTireCarcassTemperature = kelvin
    return t


def _build_lmu_buffer(
    scoring_vehicles: list[rF2VehicleScoring],
    telem_vehicles: list[rF2VehicleTelemetry],
    *,
    lmu_native_header: bool = False,
    player_telem_idx: int = 0,
) -> bytes:
    buf = bytearray(LMU_MEM_SIZE)

    for idx, sv in enumerate(scoring_vehicles):
        off = VEHICLES_OFFSET + idx * VEHICLE_SIZE
        buf[off : off + VEHICLE_SIZE] = bytes(sv)

    if lmu_native_header:
        # Formato nativo LMU SharedMemoryTelemetryData: activeVehicles, playerVehicleIdx, playerHasVehicle, pad
        buf[TELEM_NUM_VEHICLES_OFFSET] = len(telem_vehicles)
        buf[TELEM_NUM_VEHICLES_OFFSET + 1] = player_telem_idx
        buf[TELEM_NUM_VEHICLES_OFFSET + 2] = 1
        buf[TELEM_NUM_VEHICLES_OFFSET + 3] = 0
    else:
        struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, len(telem_vehicles))

    for idx, tv in enumerate(telem_vehicles):
        off = TELEM_VEHICLES_OFFSET + idx * TELEM_VEHICLE_SIZE
        buf[off : off + TELEM_VEHICLE_SIZE] = bytes(tv)

    return bytes(buf)


class TestLMUTelemetryLayoutAndLookup(unittest.TestCase):
    def test_struct_alignment_and_offsets(self):
        self.assertEqual(rF2Vec3._pack_, 4)
        self.assertEqual(rF2VehicleScoring._pack_, 4)
        self.assertEqual(rF2WheelTelemetry._pack_, 4)
        self.assertEqual(rF2VehicleTelemetry._pack_, 4)

        self.assertEqual(ctypes.sizeof(rF2Vec3), 24)
        self.assertEqual(ctypes.sizeof(rF2VehicleScoring), 584)
        self.assertEqual(rF2VehicleScoring.mIsPlayer.offset, 196)
        self.assertEqual(rF2VehicleScoring.mInPits.offset, 198)
        self.assertEqual(rF2VehicleScoring.mPlace.offset, 199)
        self.assertEqual(rF2VehicleScoring.mVehicleClass.offset, 200)
        self.assertEqual(ctypes.sizeof(rF2WheelTelemetry), 260)
        self.assertEqual(ctypes.sizeof(rF2VehicleTelemetry), 1888)

        self.assertEqual(rF2VehicleTelemetry.mID.offset, 0)
        self.assertEqual(rF2VehicleTelemetry.mFuel.offset, 524)
        self.assertEqual(rF2VehicleTelemetry.mWheel.offset, 848)
        self.assertEqual(rF2WheelTelemetry.mTemperature.offset, 128)
        self.assertEqual(rF2WheelTelemetry.mWear.offset, 152)
        self.assertEqual(rF2WheelTelemetry.mTireCarcassTemperature.offset, 204)
        self.assertEqual(TELEM_VEHICLES_OFFSET + rF2VehicleTelemetry.mFuel.offset, FUEL_OFFSET)

    def test_player_at_non_zero_index_reads_real_fuel_wear_and_temp(self):
        # El jugador tiene mID=17 y está en el índice 3 del array de telemetría (NO en índice 0)
        scoring = [
            _make_scoring_vehicle(vehicle_id=0, driver_name="AI Uno", vehicle_name="Porsche 963 #5", is_player=False),
            _make_scoring_vehicle(vehicle_id=4, driver_name="AI Dos", vehicle_name="Toyota GR010 #7", is_player=False),
            _make_scoring_vehicle(vehicle_id=9, driver_name="AI Tres", vehicle_name="Cadillac V-Series #2", is_player=False),
            _make_scoring_vehicle(
                vehicle_id=17,
                driver_name="Sebas",
                vehicle_name="Ferrari 499P #51",
                is_player=True,
                total_laps=2,
            ),
        ]
        telem = [
            _make_telem_vehicle(
                vehicle_id=0,
                vehicle_name="Porsche 963 #5",
                fuel_liters=99.9,  # Valor señuelo en índice 0 (FUEL_OFFSET = 128992)
                compound="Hard",
                wear_by_wheel=(0.99, 0.99, 0.99, 0.99),
                temp_c_by_wheel=(60.0, 60.0, 60.0, 60.0),
            ),
            _make_telem_vehicle(
                vehicle_id=4,
                vehicle_name="Toyota GR010 #7",
                fuel_liters=80.0,
                compound="Hard",
                wear_by_wheel=(0.95, 0.95, 0.95, 0.95),
                temp_c_by_wheel=(70.0, 70.0, 70.0, 70.0),
            ),
            _make_telem_vehicle(
                vehicle_id=9,
                vehicle_name="Cadillac V-Series #2",
                fuel_liters=70.0,
                compound="Soft",
                wear_by_wheel=(0.90, 0.90, 0.90, 0.90),
                temp_c_by_wheel=(75.0, 75.0, 75.0, 75.0),
            ),
            _make_telem_vehicle(
                vehicle_id=17,
                vehicle_name="Ferrari 499P #51",
                fuel_liters=42.75,
                compound="Medium",
                wear_by_wheel=(0.82, 0.86, 0.88, 0.90),
                temp_c_by_wheel=(91.5, 89.0, 86.5, 85.0),
            ),
        ]

        raw = _build_lmu_buffer(scoring, telem, lmu_native_header=False)

        player = get_lmu_player(raw)
        self.assertIsNotNone(player)
        assert player is not None
        self.assertEqual(player.mID, 17)
        self.assertEqual(get_lmu_num_vehicles(raw), 4)
        self.assertAlmostEqual(get_lmu_fuel(raw), 42.75, places=3)

        monitor = TireMonitor()
        snap = monitor.update_from_raw(raw)
        self.assertIsNotNone(snap)
        latest = monitor.get_latest_snapshot()
        self.assertEqual(snap, latest)
        assert latest is not None

        self.assertAlmostEqual(latest.fuel_liters, 42.75, places=3)
        self.assertEqual(latest.compound, "Medium")
        self.assertEqual(latest.critical_wheel, "FL")
        self.assertAlmostEqual(latest.critical_wear_pct or 0.0, 82.0, places=1)
        self.assertAlmostEqual(latest.wheels["FL"].wear_pct or 0.0, 82.0, places=1)
        self.assertAlmostEqual(latest.wheels["FR"].wear_pct or 0.0, 86.0, places=1)
        self.assertAlmostEqual(latest.wheels["RL"].wear_pct or 0.0, 88.0, places=1)
        self.assertAlmostEqual(latest.wheels["RR"].wear_pct or 0.0, 90.0, places=1)
        self.assertAlmostEqual(latest.wheels["FL"].temp_c or 0.0, 91.5, places=1)
        self.assertAlmostEqual(latest.wheels["FR"].temp_c or 0.0, 89.0, places=1)
        self.assertAlmostEqual(latest.wheels["RL"].temp_c or 0.0, 86.5, places=1)
        self.assertAlmostEqual(latest.wheels["RR"].temp_c or 0.0, 85.0, places=1)

    def test_native_lmu_header_and_no_fallback_to_slot_zero(self):
        scoring = [
            _make_scoring_vehicle(vehicle_id=23, driver_name="Sebas", vehicle_name="Porsche 963 #6", is_player=True),
        ]
        # Solo hay otro auto en índice 0 (mID=0), el jugador mID=23 todavía no está en telemetría
        telem = [
            _make_telem_vehicle(
                vehicle_id=0,
                vehicle_name="AI Car",
                fuel_liters=88.0,
                compound="Soft",
                wear_by_wheel=(0.75, 0.75, 0.75, 0.75),
                temp_c_by_wheel=(95.0, 95.0, 95.0, 95.0),
            ),
        ]
        raw = _build_lmu_buffer(scoring, telem, lmu_native_header=True, player_telem_idx=3)
        self.assertEqual(get_lmu_num_vehicles(raw), 1)
        self.assertEqual(get_lmu_fuel(raw), 0.0)

        monitor = TireMonitor()
        snap = monitor.update_from_raw(raw)
        assert snap is not None
        self.assertEqual(snap.fuel_liters, 0.0)
        for w in WHEEL_NAMES:
            self.assertIsNone(snap.wheels[w].wear_pct)
            self.assertIsNone(snap.wheels[w].temp_c)

    def test_laps_remaining_clean_lap_and_overlay_update(self):
        monitor = TireMonitor()
        scoring_lap1 = [
            _make_scoring_vehicle(vehicle_id=0, driver_name="AI", vehicle_name="AI", is_player=False),
            _make_scoring_vehicle(
                vehicle_id=12,
                driver_name="Sebas",
                vehicle_name="Ferrari 499P #51",
                is_player=True,
                total_laps=1,
                time_into_lap=5.0,
                estimated_lap_time=100.0,
            ),
        ]
        telem_lap1 = [
            _make_telem_vehicle(
                vehicle_id=0,
                vehicle_name="AI",
                fuel_liters=99.0,
                compound="Hard",
                wear_by_wheel=(1.0, 1.0, 1.0, 1.0),
                temp_c_by_wheel=(50.0, 50.0, 50.0, 50.0),
            ),
            _make_telem_vehicle(
                vehicle_id=12,
                vehicle_name="Ferrari 499P #51",
                fuel_liters=55.0,
                compound="Medium",
                wear_by_wheel=(0.90, 0.92, 0.94, 0.95),
                temp_c_by_wheel=(90.0, 88.0, 85.0, 84.0),
            ),
        ]
        monitor.update_from_raw(_build_lmu_buffer(scoring_lap1, telem_lap1))

        # Completa vuelta 2 limpia con -2.5% de desgaste en FL
        scoring_lap2 = [
            scoring_lap1[0],
            _make_scoring_vehicle(
                vehicle_id=12,
                driver_name="Sebas",
                vehicle_name="Ferrari 499P #51",
                is_player=True,
                total_laps=2,
                time_into_lap=2.0,
                estimated_lap_time=100.0,
            ),
        ]
        telem_lap2 = [
            telem_lap1[0],
            _make_telem_vehicle(
                vehicle_id=12,
                vehicle_name="Ferrari 499P #51",
                fuel_liters=52.3,
                compound="Medium",
                wear_by_wheel=(0.875, 0.90, 0.925, 0.935),
                temp_c_by_wheel=(94.0, 91.0, 88.0, 86.0),
            ),
        ]
        snap = monitor.update_from_raw(_build_lmu_buffer(scoring_lap2, telem_lap2))
        assert snap is not None
        self.assertAlmostEqual(snap.fuel_liters, 52.3, places=2)
        self.assertEqual(snap.critical_wheel, "FL")
        self.assertAlmostEqual(snap.wheels["FL"].laps_remaining or 0.0, 35.0, places=1)
        self.assertAlmostEqual(snap.critical_laps_remaining or 0.0, 35.0, places=1)

        # Verificar actualización del overlay PyQt6 sin quedarse en 'calculando'
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from src.tire_overlay import TireOverlayWindow

        app = QApplication.instance() or QApplication([])
        window = TireOverlayWindow(monitor=monitor, poll_monitor=False)
        try:
            window.refresh()
            self.assertEqual(window.tiles["FL"].lbl_wear.text(), "88%")
            self.assertEqual(window.tiles["FL"].lbl_temp.text(), "94°C")
            self.assertIn("35.0 v. rest.", window.lbl_footer.text())
            self.assertNotIn("calculando", window.lbl_footer.text().lower())
        finally:
            window.close()
            app.processEvents()

    def test_early_in_lap_laps_remaining_before_first_clean_lap(self):
        monitor = TireMonitor()
        # Inicio de vuelta en pista (100% vida)
        scoring_start = [
            _make_scoring_vehicle(
                vehicle_id=5,
                driver_name="Sebas",
                vehicle_name="Porsche 963 #5",
                is_player=True,
                total_laps=0,
                time_into_lap=5.0,
                estimated_lap_time=100.0,
            ),
        ]
        telem_start = [
            _make_telem_vehicle(
                vehicle_id=5,
                vehicle_name="Porsche 963 #5",
                fuel_liters=60.0,
                compound="Soft",
                wear_by_wheel=(1.0, 1.0, 1.0, 1.0),
                temp_c_by_wheel=(80.0, 80.0, 78.0, 78.0),
            ),
        ]
        monitor.update_from_raw(_build_lmu_buffer(scoring_start, telem_start))

        # A mitad de la primera vuelta (50% progreso) con -2.0% de desgaste en FL -> proyecta 4.0%/vuelta -> 24.5 v. rest.
        scoring_mid = [
            _make_scoring_vehicle(
                vehicle_id=5,
                driver_name="Sebas",
                vehicle_name="Porsche 963 #5",
                is_player=True,
                total_laps=0,
                time_into_lap=50.0,
                estimated_lap_time=100.0,
            ),
        ]
        telem_mid = [
            _make_telem_vehicle(
                vehicle_id=5,
                vehicle_name="Porsche 963 #5",
                fuel_liters=58.5,
                compound="Soft",
                wear_by_wheel=(0.98, 0.985, 0.99, 0.99),
                temp_c_by_wheel=(92.0, 90.0, 87.0, 86.0),
            ),
        ]
        snap = monitor.update_from_raw(_build_lmu_buffer(scoring_mid, telem_mid))
        assert snap is not None
        self.assertEqual(snap.critical_wheel, "FL")
        self.assertAlmostEqual(snap.wheels["FL"].laps_remaining or 0.0, 24.5, places=1)
        self.assertAlmostEqual(snap.critical_laps_remaining or 0.0, 24.5, places=1)


if __name__ == "__main__":
    unittest.main()
