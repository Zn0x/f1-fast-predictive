import struct
import unittest

from src.api import LapTelemetry
from src.race_engineer import build_valid_lap_payload, should_trigger_car_change
from src.tactical_advisor import TacticalVoiceAdvisor
from src.tire_monitor import (
    IS_PLAYER_OFFSET,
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
    WheelState,
    get_lmu_player,
    rF2ScoringInfo,
    rF2VehicleScoring,
    rF2VehicleTelemetry,
)


def _make_scoring(
    *,
    vid: int,
    driver: str,
    car: str,
    vclass: str,
    is_player: bool,
    place: int = 1,
    in_pits: bool = False,
    laps: int = 4,
    last_lap: float = 96.5,
) -> rF2VehicleScoring:
    v = rF2VehicleScoring()
    v.mID = vid
    v.mDriverName = driver.encode("utf-8")[:31]
    v.mVehicleName = car.encode("utf-8")[:63]
    v.mVehicleClass = vclass.encode("utf-8")[:31]
    v.mIsPlayer = is_player
    v.mPlace = place
    v.mInPits = in_pits
    v.mTotalLaps = laps
    v.mLastLapTime = last_lap
    return v


def _make_telem(
    *,
    vid: int,
    car: str,
    fuel: float,
    fuel_cap: float = 90.0,
    compound: str = "Medium",
    wear: float = 0.85,
    temp_c: float = 90.0,
    track: str = "Le Mans",
) -> rF2VehicleTelemetry:
    t = rF2VehicleTelemetry()
    t.mID = vid
    t.mElapsedTime = 240.0
    t.mVehicleName = car.encode("utf-8")[:63]
    t.mTrackName = track.encode("utf-8")[:63]
    t.mFuel = fuel
    t.mFuelCapacity = fuel_cap
    t.mFrontTireCompoundName = compound.encode("utf-8")[:17]
    t.mRearTireCompoundName = compound.encode("utf-8")[:17]
    for i in range(4):
        t.mWheel[i].mWear = wear
        t.mWheel[i].mTemperature[1] = temp_c + 273.15
    return t


def _build_grid_buffer(
    scoring: list[rF2VehicleScoring],
    telem: list[rF2VehicleTelemetry],
) -> bytearray:
    buf = bytearray(LMU_MEM_SIZE)
    for idx, sv in enumerate(scoring):
        off = VEHICLES_OFFSET + idx * VEHICLE_SIZE
        buf[off : off + VEHICLE_SIZE] = bytes(sv)
    struct.pack_into("<i", buf, TELEM_NUM_VEHICLES_OFFSET, len(telem))
    for idx, tv in enumerate(telem):
        off = TELEM_VEHICLES_OFFSET + idx * TELEM_VEHICLE_SIZE
        buf[off : off + TELEM_VEHICLE_SIZE] = bytes(tv)
    return buf


class TestStrictPlayerFilteringAndHypercar(unittest.TestCase):
    def test_multi_car_grid_reads_only_player_hypercar_by_mid_not_index(self):
        # Grilla con varios autos IA (mFuel=0.0, mIsPlayer=0, incluyendo nombre genérico 'WEC')
        # y el jugador en Hypercar con mID=23 en distinto índice de Scoring (idx 3) vs Telemetry (idx 1)
        scoring = [
            _make_scoring(vid=0, driver="AI GT3 1", car="WEC", vclass="LMGT3", is_player=False, place=1),
            _make_scoring(vid=5, driver="AI LMP2", car="Oreca 07 #22", vclass="LMP2", is_player=False, place=2),
            _make_scoring(vid=11, driver="AI Hyper", car="Porsche 963 #6", vclass="Hypercar", is_player=False, place=3),
            _make_scoring(
                vid=23,
                driver="Sebas",
                car="Toyota GR010 Hybrid #7",
                vclass="Hypercar",
                is_player=True,
                place=4,
                laps=5,
            ),
        ]
        telem = [
            _make_telem(vid=0, car="WEC", fuel=0.0, fuel_cap=100.0, wear=0.10),
            _make_telem(
                vid=23,
                car="Toyota GR010 Hybrid #7",
                fuel=42.5,
                fuel_cap=68.0,  # Tanque más chico típico de Hypercar / energía virtual
                compound="Soft",
                wear=0.84,
                temp_c=92.0,
            ),
            _make_telem(vid=5, car="Oreca 07 #22", fuel=0.0, fuel_cap=75.0, wear=0.50),
            _make_telem(vid=11, car="Porsche 963 #6", fuel=0.0, fuel_cap=68.0, wear=0.60),
        ]

        monitor = TireMonitor()
        snap = monitor.update_from_raw(bytes(_build_grid_buffer(scoring, telem)))
        self.assertIsNotNone(snap)
        assert snap is not None

        self.assertEqual(snap.player_id, 23)
        self.assertEqual(snap.vehicle_name, "Toyota GR010 Hybrid #7")
        self.assertEqual(snap.vehicle_class, "Hypercar")
        self.assertAlmostEqual(snap.fuel_liters, 42.5, places=1)
        self.assertAlmostEqual(snap.fuel_capacity_liters, 68.0, places=1)
        self.assertEqual(snap.compound, "Soft")
        self.assertTrue(snap.has_telemetry)

    def test_38_car_grid_with_player_at_index_37_and_native_lmu_header(self):
        # Reproduce el layout real de LMU_Data: 38 autos (584 bytes c/u), jugador en índice 37,
        # rF2ScoringInfo en offset 1632 y header nativo [38, 37, 1, 0] en 128464.
        self.assertEqual(VEHICLE_SIZE, 584)
        self.assertEqual(SCORING_INFO_OFFSET, 1632)

        scoring: list[rF2VehicleScoring] = []
        telem: list[rF2VehicleTelemetry] = []
        for idx in range(38):
            if idx == 37:
                scoring.append(
                    _make_scoring(
                        vid=0,
                        driver="Ramiro Klobuchar",
                        car="BMW M Team WRT 2026 #15:LM",
                        vclass="Hyper",
                        is_player=True,
                        place=38,
                        laps=2,
                    )
                )
                telem.append(
                    _make_telem(
                        vid=0,
                        car="BMW M Team WRT 2026 #15:LM",
                        fuel=92.0,
                        fuel_cap=110.0,
                        compound="Medium",
                        wear=0.955,
                        temp_c=88.0,
                        track="Circuit de Spa-Francorchamps",
                    )
                )
            else:
                scoring.append(
                    _make_scoring(
                        vid=idx + 1,
                        driver=f"AI Driver {idx + 1}",
                        car=f"Porsche Penske Motorsport 2025 #{idx + 1}:WEC",
                        vclass="Hyper" if idx < 18 else "LMGT3",
                        is_player=False,
                        place=idx + 1,
                        laps=5,
                    )
                )
                telem.append(
                    _make_telem(
                        vid=idx + 1,
                        car=f"Porsche Penske Motorsport 2025 #{idx + 1}:WEC",
                        fuel=0.0,
                        fuel_cap=100.0,
                        compound="Hard",
                        wear=0.50,
                        temp_c=60.0,
                    )
                )

        buf = _build_grid_buffer(scoring, telem)
        # Escribir rF2ScoringInfo en offset real 1632
        si = rF2ScoringInfo()
        si.mTrackName = b"Circuit de Spa-Francorchamps"
        si.mSession = 1  # PRACTICE
        si.mCurrentET = 300.0
        si.mEndET = 900.0
        si.mNumVehicles = 38
        buf[SCORING_INFO_OFFSET : SCORING_INFO_OFFSET + SCORING_INFO_SIZE] = bytes(si)

        # Header nativo LMU en 128464: [activeVehicles=38, playerVehicleIdx=37, playerHasVehicle=1, pad=0]
        buf[TELEM_NUM_VEHICLES_OFFSET : TELEM_NUM_VEHICLES_OFFSET + 4] = bytes([38, 37, 1, 0])

        monitor = TireMonitor()
        snap = monitor.update_from_raw(bytes(buf))
        self.assertIsNotNone(snap)
        assert snap is not None

        self.assertEqual(snap.session_type, "PRACTICE")
        self.assertEqual(snap.track_name, "Circuit de Spa-Francorchamps")
        self.assertEqual(snap.player_id, 0)
        self.assertEqual(snap.driver_name, "Ramiro Klobuchar")
        self.assertEqual(snap.vehicle_name, "BMW M Team WRT 2026 #15:LM")
        self.assertEqual(snap.vehicle_class, "Hyper")
        self.assertEqual(snap.lap_number, 2)
        self.assertAlmostEqual(snap.fuel_liters, 92.0, places=1)
        self.assertAlmostEqual(snap.fuel_capacity_liters, 110.0, places=1)
        self.assertAlmostEqual(snap.wheels["FL"].wear_pct or 0.0, 95.5, places=1)
        self.assertAlmostEqual(snap.wheels["FL"].temp_c or 0.0, 88.0, places=1)

    def test_tick_without_player_or_corrupt_is_player_byte_is_ignored(self):
        # Ningún auto tiene mIsPlayer == 1 (solo IA con mFuel=0.0)
        scoring = [
            _make_scoring(vid=0, driver="AI 1", car="WEC", vclass="LMGT3", is_player=False),
            _make_scoring(vid=1, driver="Klobuchar AI", car="WEC", vclass="LMGT3", is_player=False),
        ]
        telem = [_make_telem(vid=0, car="WEC", fuel=0.0)]
        buf = _build_grid_buffer(scoring, telem)

        # Ningún mIsPlayer == 1 -> debe devolver None
        self.assertIsNone(get_lmu_player(bytes(buf)))
        monitor = TireMonitor()
        self.assertIsNone(monitor.update_from_raw(bytes(buf)))

        # Byte corrupto (mIsPlayer == 2 en vez de 1) -> tampoco debe matchear
        buf[VEHICLES_OFFSET + IS_PLAYER_OFFSET] = 2
        self.assertIsNone(get_lmu_player(bytes(buf)))
        self.assertIsNone(monitor.update_from_raw(bytes(buf)))

    def test_car_change_guard_rejects_generic_wec_zero_fuel_and_same_mid(self):
        self.assertFalse(
            should_trigger_car_change(
                current_car="Ferrari 499P #51",
                new_car="WEC",
                current_player_id=10,
                new_player_id=11,
                fuel_liters=45.0,
            )
        )
        self.assertFalse(
            should_trigger_car_change(
                current_car="Ferrari 499P #51",
                new_car="Toyota GR010 Hybrid #7",
                current_player_id=10,
                new_player_id=11,
                fuel_liters=0.0,
            )
        )
        self.assertFalse(
            should_trigger_car_change(
                current_car="Ferrari 499P #51",
                new_car="Toyota GR010 Hybrid #7",
                current_player_id=10,
                new_player_id=10,  # Mismo mID
                fuel_liters=45.0,
            )
        )
        self.assertTrue(
            should_trigger_car_change(
                current_car="Ferrari 499P #51",
                new_car="Toyota GR010 Hybrid #7",
                current_player_id=10,
                new_player_id=23,
                fuel_liters=45.0,
            )
        )

    def test_overcut_fires_only_on_false_to_true_transition_and_respects_60s_cooldown(self):
        advisor = TacticalVoiceAdvisor(cooldown_seconds=30.0, cooldown_laps=1)
        # Se garantiza mínimo 60s de cooldown aunque se pase menor
        self.assertGreaterEqual(advisor.cooldown_seconds, 60.0)

        def _snap(in_pits_ahead: bool, lap: int = 8) -> TelemetrySnapshot:
            return TelemetrySnapshot(
                timestamp=1.0,
                connected=True,
                driver_name="Sebas",
                vehicle_name="Toyota GR010 Hybrid #7",
                lap_number=lap,
                in_pits=False,
                last_lap_time=96.0,
                gap_ahead=1.5,
                fuel_liters=40.0,
                compound="Medium",
                wheels={"FL": WheelState("FL", 85.0, 90.0, "óptima", False)},
                critical_wheel="FL",
                critical_wear_pct=85.0,
                in_pits_ahead=in_pits_ahead,
            )

        # Primer tick ya en boxes -> NO debe disparar (no hubo transición False -> True)
        self.assertEqual(advisor.check_live_events(_snap(True), tyre_life=4, now=100.0), [])

        # Rival sale a pista (False) y luego entra a boxes (True) -> dispara UNA vez
        self.assertEqual(advisor.check_live_events(_snap(False), tyre_life=4, now=105.0), [])
        calls = advisor.check_live_events(_snap(True), tyre_life=4, now=110.0)
        self.assertEqual(len(calls), 1)
        self.assertIn("overcut", calls[0].message.lower())

        # Sigue en boxes -> no spamea
        self.assertEqual(advisor.check_live_events(_snap(True), tyre_life=4, now=111.0), [])

        # Parpadeo False -> True dentro de los 60s -> bloqueado por cooldown
        self.assertEqual(advisor.check_live_events(_snap(False, lap=9), tyre_life=5, now=130.0), [])
        self.assertEqual(advisor.check_live_events(_snap(True, lap=9), tyre_life=5, now=140.0), [])

        # Pasados 60s -> puede volver a disparar
        self.assertEqual(advisor.check_live_events(_snap(False, lap=10), tyre_life=6, now=175.0), [])
        calls2 = advisor.check_live_events(_snap(True, lap=10), tyre_life=6, now=180.0)
        self.assertEqual(len(calls2), 1)

    def test_lap_payload_validation_prevents_422_errors(self):
        snap = TelemetrySnapshot(
            timestamp=1.0,
            connected=True,
            driver_name="Sebas",
            vehicle_name="Toyota GR010 Hybrid #7",
            lap_number=3,
            in_pits=False,
            last_lap_time=96.2,
            gap_ahead=-1.5,  # Inválido (< 0) -> debe sanearse a None
            gap_behind_s=-0.2,  # Inválido (< 0) -> debe sanearse a None
            fuel_liters=38.4,
            compound="Medium",
            wheels={"FL": WheelState("FL", 85.0, 999.0, "alta", True)},  # temp > 250 -> None
            last_s1_s=float("nan"),
        )

        # Vuelta inválida (lap 0 o tiempo <= 0) -> retorna None y no envía POST
        self.assertIsNone(
            build_valid_lap_payload(
                snap,
                completed_laps=0,
                lap_time=96.2,
                tyre_life=1,
                current_stint=1,
                real_fuel=38.4,
                fuel_used_this_lap=2.5,
                is_pit_lap=False,
                current_track="Le Mans",
                current_car="Toyota GR010 Hybrid #7",
            )
        )

        payload = build_valid_lap_payload(
            snap,
            completed_laps=3,
            lap_time=96.2,
            tyre_life=3,
            current_stint=1,
            real_fuel=38.4,
            fuel_used_this_lap=-0.5,  # Negativo -> saneado a None
            is_pit_lap=False,
            current_track="Le Mans",
            current_car="Toyota GR010 Hybrid #7",
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        # Debe pasar la validación Pydantic exacta de POST /lap sin 422
        validated = LapTelemetry(**payload)
        self.assertEqual(validated.car_name, "Toyota GR010 Hybrid #7")
        self.assertIsNone(validated.gap_ahead)
        self.assertIsNone(validated.fl_temp_c)
        self.assertIsNone(validated.s1_seconds)


if __name__ == "__main__":
    unittest.main()
