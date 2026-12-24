"""Módulo compartido de lectura de telemetría y neumáticos desde LMU_Data.

Centraliza el acceso a la memoria compartida de Le Mans Ultimate (LMU_Data) para
que tanto el ingeniero de voz (src/race_engineer.py) como el overlay visual
(src/tire_overlay.py) consuman un único flujo de datos sin duplicar lecturas.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import math
import mmap
import os
import struct
import threading
import time
from typing import Any

from src.fuelcalculator import calculate_clean_fuel_consumption
from src.minisector_analyzer import MiniSectorAnalyzer


# --- Constantes de memoria compartida LMU_Data ---
LMU_MEM = "LMU_Data"
LMU_MEM_SIZE = 327680  # 320 KiB: cubre scoring + los 104 slots de rF2VehicleTelemetry
LMU_MEM_FALLBACK_SIZE = 262144
VEHICLES_OFFSET = 2192
VEHICLE_SIZE = 584
MAX_SCORING_VEHICLES = 104
TELEM_VEHICLES_OFFSET = 128468  # Inicio del array rF2VehicleTelemetry[104] en LMU_Data
TELEM_NUM_VEHICLES_OFFSET = TELEM_VEHICLES_OFFSET - 4  # 128464: activeVehicles, playerVehicleIdx, playerHasVehicle
FUEL_OFFSET = 128992  # Legacy: offset de mFuel solo para el índice 0 (128468 + 524)

WHEEL_NAMES: tuple[str, ...] = ("FL", "FR", "RL", "RR")
GENERIC_CAR_NAMES: frozenset[str] = frozenset({"", "wec", "unknown", "auto", "car", "none", "n/a"})


def is_valid_car_name(name: str | None) -> bool:
    """Valida que el nombre de auto no sea vacío ni un placeholder genérico (ej. 'WEC')."""
    if not name:
        return False
    return name.strip().lower() not in GENERIC_CAR_NAMES
WHEEL_LABELS_ES: dict[str, str] = {
    "FL": "delantera izquierda",
    "FR": "delantera derecha",
    "RL": "trasera izquierda",
    "RR": "trasera derecha",
}

# Umbrales térmicos (°C) por compuesto: (fría_max, óptima_max, sobrecalentamiento)
COMPOUND_TEMP_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    "Soft": (70.0, 98.0, 105.0),
    "Medium": (75.0, 102.0, 110.0),
    "Hard": (80.0, 106.0, 115.0),
    "Wet": (45.0, 75.0, 85.0),
    "Unknown": (75.0, 102.0, 110.0),
}


# --- Estructuras ctypes (rFactor 2 / Le Mans Ultimate InternalsPlugin) ---
class rF2Vec3(ctypes.Structure):
    _pack_ = 4
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class rF2ScoringInfo(ctypes.Structure):
    """ScoringInfoV01 (548 bytes, pack=4)."""

    _pack_ = 4
    _fields_ = [
        ("mTrackName", ctypes.c_char * 64),
        ("mSession", ctypes.c_int),
        ("mCurrentET", ctypes.c_double),
        ("mEndET", ctypes.c_double),
        ("mMaxLaps", ctypes.c_int),
        ("mLapDist", ctypes.c_double),
        ("mResultsStreamPointer", ctypes.c_ubyte * 8),
        ("mNumVehicles", ctypes.c_int),
        ("mGamePhase", ctypes.c_ubyte),
        ("mYellowFlagState", ctypes.c_byte),
        ("mSectorFlag", ctypes.c_byte * 3),
        ("mStartLight", ctypes.c_ubyte),
        ("mNumRedLights", ctypes.c_ubyte),
        ("mInRealtime", ctypes.c_bool),
        ("mPlayerName", ctypes.c_char * 32),
        ("mPlrFileName", ctypes.c_char * 64),
        ("mDarkCloud", ctypes.c_double),
        ("mRaining", ctypes.c_double),
        ("mAmbientTemp", ctypes.c_double),
        ("mTrackTemp", ctypes.c_double),
        ("mWind", rF2Vec3),
        ("mMinPathWetness", ctypes.c_double),
        ("mMaxPathWetness", ctypes.c_double),
        ("mGameMode", ctypes.c_ubyte),
        ("mIsPasswordProtected", ctypes.c_bool),
        ("mServerPort", ctypes.c_ushort),
        ("mServerPublicIP", ctypes.c_uint),
        ("mMaxPlayers", ctypes.c_int),
        ("mServerName", ctypes.c_char * 32),
        ("mStartET", ctypes.c_float),
        ("mAvgPathWetness", ctypes.c_double),
        ("mExpansion", ctypes.c_ubyte * 200),
    ]


SCORING_INFO_SIZE = ctypes.sizeof(rF2ScoringInfo)
SCORING_INFO_OFFSET = 1632  # Offset real en LMU_Data (560 bytes antes de vehScoringInfo[0] en 2192)


class rF2VehicleScoring(ctypes.Structure):
    """VehicleScoringInfoV01 oficial de rF2 / LMU (584 bytes exactos, pack=4)."""

    _pack_ = 4
    _fields_ = [
        ("mID", ctypes.c_int),                        # 0
        ("mDriverName", ctypes.c_char * 32),          # 4
        ("mVehicleName", ctypes.c_char * 64),         # 36
        ("mTotalLaps", ctypes.c_short),               # 100
        ("mSector", ctypes.c_byte),                   # 102
        ("mFinishStatus", ctypes.c_byte),             # 103
        ("mLapDist", ctypes.c_double),                # 104
        ("mPathLateral", ctypes.c_double),            # 112
        ("mTrackEdge", ctypes.c_double),              # 120
        ("mBestSector1", ctypes.c_double),            # 128
        ("mBestSector2", ctypes.c_double),            # 136
        ("mBestLapTime", ctypes.c_double),            # 144
        ("mLastSector1", ctypes.c_double),            # 152
        ("mLastSector2", ctypes.c_double),            # 160
        ("mLastLapTime", ctypes.c_double),            # 168
        ("mCurSector1", ctypes.c_double),             # 176
        ("mCurSector2", ctypes.c_double),             # 184
        ("mNumPitstops", ctypes.c_short),             # 192
        ("mNumPenalties", ctypes.c_short),            # 194
        ("mIsPlayer", ctypes.c_bool),                 # 196
        ("mControl", ctypes.c_byte),                  # 197
        ("mInPits", ctypes.c_bool),                   # 198
        ("mPlace", ctypes.c_ubyte),                   # 199
        ("mVehicleClass", ctypes.c_char * 32),        # 200
        ("mTimeBehindNext", ctypes.c_double),         # 232
        ("mLapsBehindNext", ctypes.c_int),            # 240
        ("mTimeBehindLeader", ctypes.c_double),       # 244
        ("mLapsBehindLeader", ctypes.c_int),          # 252
        ("mLapStartET", ctypes.c_double),             # 256
        ("mPos", rF2Vec3),                            # 264
        ("mLocalVel", rF2Vec3),                       # 288
        ("mLocalAccel", rF2Vec3),                     # 312
        ("mOri", rF2Vec3 * 3),                        # 336
        ("mLocalRot", rF2Vec3),                       # 408
        ("mLocalRotAccel", rF2Vec3),                  # 432
        ("mHeadlights", ctypes.c_ubyte),              # 456
        ("mPitState", ctypes.c_ubyte),                # 457
        ("mServerScored", ctypes.c_ubyte),            # 458
        ("mIndividualPhase", ctypes.c_ubyte),         # 459
        ("mQualification", ctypes.c_int),             # 460
        ("mTimeIntoLap", ctypes.c_double),            # 464
        ("mEstimatedLapTime", ctypes.c_double),       # 472
        ("mPitGroup", ctypes.c_char * 24),            # 480
        ("mFlag", ctypes.c_ubyte),                    # 504
        ("mUnderYellow", ctypes.c_bool),              # 505
        ("mCountLapFlag", ctypes.c_ubyte),            # 506
        ("mInGarageStall", ctypes.c_bool),            # 507
        ("mUpgradePack", ctypes.c_ubyte * 16),        # 508
        ("mPitLapDist", ctypes.c_float),              # 524
        ("mBestLapSector1", ctypes.c_float),          # 528
        ("mBestLapSector2", ctypes.c_float),          # 532
        ("mSteamID", ctypes.c_uint64),                # 536
        ("mVehFilename", ctypes.c_char * 32),         # 544
        ("mAttackMode", ctypes.c_short),              # 576
        ("mFuelFraction", ctypes.c_ubyte),            # 578
        ("mDRSState", ctypes.c_bool),                 # 579
        ("mExpansion", ctypes.c_ubyte * 4),           # 580 -> total 584 bytes
    ]


class rF2WheelTelemetry(ctypes.Structure):
    """TelemWheelV01 (260 bytes, pack=4)."""

    _pack_ = 4
    _fields_ = [
        ("mSuspensionDeflection", ctypes.c_double),
        ("mRideHeight", ctypes.c_double),
        ("mSuspForce", ctypes.c_double),
        ("mBrakeTemp", ctypes.c_double),
        ("mBrakePressure", ctypes.c_double),
        ("mRotation", ctypes.c_double),
        ("mLateralPatchVel", ctypes.c_double),
        ("mLongitudinalPatchVel", ctypes.c_double),
        ("mLateralGroundVel", ctypes.c_double),
        ("mLongitudinalGroundVel", ctypes.c_double),
        ("mCamber", ctypes.c_double),
        ("mLateralForce", ctypes.c_double),
        ("mLongitudinalForce", ctypes.c_double),
        ("mTireLoad", ctypes.c_double),
        ("mGripFract", ctypes.c_double),
        ("mPressure", ctypes.c_double),
        ("mTemperature", ctypes.c_double * 3),  # Kelvin: [Left, Center, Right]
        ("mWear", ctypes.c_double),             # 1.0 = nueva, 0.0 = gastada
        ("mTerrainName", ctypes.c_char * 16),
        ("mSurfaceType", ctypes.c_ubyte),
        ("mFlat", ctypes.c_bool),
        ("mDetached", ctypes.c_bool),
        ("mStaticUndeflectedRadius", ctypes.c_ubyte),
        ("mVerticalTireDeflection", ctypes.c_double),
        ("mWheelYLocation", ctypes.c_double),
        ("mToe", ctypes.c_double),
        ("mTireCarcassTemperature", ctypes.c_double),         # Kelvin
        ("mTireInnerLayerTemperature", ctypes.c_double * 3),  # Kelvin
        ("mExpansion", ctypes.c_ubyte * 24),
    ]


class rF2VehicleTelemetry(ctypes.Structure):
    """TelemInfoV01 (1888 bytes, pack=4)."""

    _pack_ = 4
    _fields_ = [
        ("mID", ctypes.c_int),
        ("mDeltaTime", ctypes.c_double),
        ("mElapsedTime", ctypes.c_double),
        ("mLapNumber", ctypes.c_int),
        ("mLapStartET", ctypes.c_double),
        ("mVehicleName", ctypes.c_char * 64),
        ("mTrackName", ctypes.c_char * 64),
        ("mPos", rF2Vec3),
        ("mLocalVel", rF2Vec3),
        ("mLocalAccel", rF2Vec3),
        ("mOri", rF2Vec3 * 3),
        ("mLocalRot", rF2Vec3),
        ("mLocalRotAccel", rF2Vec3),
        ("mGear", ctypes.c_int),
        ("mEngineRPM", ctypes.c_double),
        ("mEngineWaterTemp", ctypes.c_double),
        ("mEngineOilTemp", ctypes.c_double),
        ("mClutchRPM", ctypes.c_double),
        ("mUnfilteredThrottle", ctypes.c_double),
        ("mUnfilteredBrake", ctypes.c_double),
        ("mUnfilteredSteering", ctypes.c_double),
        ("mUnfilteredClutch", ctypes.c_double),
        ("mFilteredThrottle", ctypes.c_double),
        ("mFilteredBrake", ctypes.c_double),
        ("mFilteredSteering", ctypes.c_double),
        ("mFilteredClutch", ctypes.c_double),
        ("mSteeringShaftTorque", ctypes.c_double),
        ("mFront3rdDeflection", ctypes.c_double),
        ("mRear3rdDeflection", ctypes.c_double),
        ("mFrontWingHeight", ctypes.c_double),
        ("mFrontRideHeight", ctypes.c_double),
        ("mRearRideHeight", ctypes.c_double),
        ("mDrag", ctypes.c_double),
        ("mFrontDownforce", ctypes.c_double),
        ("mRearDownforce", ctypes.c_double),
        ("mFuel", ctypes.c_double),  # offset 524 -> 128468 + 524 = 128992
        ("mEngineMaxRPM", ctypes.c_double),
        ("mScheduledStops", ctypes.c_ubyte),
        ("mOverheating", ctypes.c_bool),
        ("mDetached", ctypes.c_bool),
        ("mHeadlights", ctypes.c_bool),
        ("mDentSeverity", ctypes.c_ubyte * 8),
        ("mLastImpactET", ctypes.c_double),
        ("mLastImpactMagnitude", ctypes.c_double),
        ("mLastImpactPos", rF2Vec3),
        ("mEngineTorque", ctypes.c_double),
        ("mCurrentSector", ctypes.c_int),
        ("mSpeedLimiter", ctypes.c_ubyte),
        ("mMaxGears", ctypes.c_ubyte),
        ("mFrontTireCompoundIndex", ctypes.c_ubyte),
        ("mRearTireCompoundIndex", ctypes.c_ubyte),
        ("mFuelCapacity", ctypes.c_double),
        ("mFrontFlapActivated", ctypes.c_ubyte),
        ("mRearFlapActivated", ctypes.c_ubyte),
        ("mRearFlapLegalStatus", ctypes.c_ubyte),
        ("mIgnitionStarter", ctypes.c_ubyte),
        ("mFrontTireCompoundName", ctypes.c_char * 18),
        ("mRearTireCompoundName", ctypes.c_char * 18),
        ("mSpeedLimiterAvailable", ctypes.c_ubyte),
        ("mAntiStallActivated", ctypes.c_ubyte),
        ("mUnused", ctypes.c_ubyte * 2),
        ("mVisualSteeringWheelRange", ctypes.c_float),
        ("mRearBrakeBias", ctypes.c_double),
        ("mTurboBoostPressure", ctypes.c_double),
        ("mPhysicsToGraphicsOffset", ctypes.c_float * 3),
        ("mPhysicalSteeringWheelRange", ctypes.c_float),
        ("mDeltaBest", ctypes.c_double),
        ("mBatteryChargeFraction", ctypes.c_double),
        ("mElectricBoostMotorTorque", ctypes.c_double),
        ("mElectricBoostMotorRPM", ctypes.c_double),
        ("mElectricBoostMotorTemperature", ctypes.c_double),
        ("mElectricBoostMotorWaterTemperature", ctypes.c_double),
        ("mElectricBoostMotorState", ctypes.c_ubyte),
        ("mExpansion", ctypes.c_ubyte * 103),
        ("mWheel", rF2WheelTelemetry * 4),
    ]


TELEM_VEHICLE_SIZE = ctypes.sizeof(rF2VehicleTelemetry)
TELEM_FUEL_FIELD_OFFSET = rF2VehicleTelemetry.mFuel.offset
assert TELEM_VEHICLES_OFFSET + TELEM_FUEL_FIELD_OFFSET == FUEL_OFFSET


# --- Modelos de datos de salida ---
@dataclass(frozen=True)
class WheelState:
    name: str
    wear_pct: float | None
    temp_c: float | None
    temp_status: str
    overheating: bool
    avg_wear_per_lap: float | None = None
    laps_remaining: float | None = None
    flat: bool = False
    detached: bool = False


@dataclass(frozen=True)
class TelemetrySnapshot:
    timestamp: float
    connected: bool
    driver_name: str
    vehicle_name: str
    lap_number: int
    in_pits: bool
    last_lap_time: float
    gap_ahead: float
    fuel_liters: float
    compound: str
    wheels: dict[str, WheelState] = field(default_factory=dict)
    critical_wheel: str | None = None
    critical_wear_pct: float | None = None
    critical_laps_remaining: float | None = None
    clean_laps_recorded: int = 0
    track_name: str = "Unknown"
    fuel_capacity_liters: float = 100.0
    last_s1_s: float | None = None
    last_s2_s: float | None = None
    last_s3_s: float | None = None
    avg_wear_pct: float | None = None
    stint_number: int = 1
    last_lap_was_clean: bool = True
    last_lap_in_pit: bool = False
    rival_ahead_name: str | None = None
    gap_ahead_s: float | None = None
    last_lap_ahead_s: float | None = None
    sector_delta_ahead: dict[str, float | None] | None = None
    in_pits_ahead: bool = False
    gap_behind_s: float | None = None
    session_type: str = "UNKNOWN"
    best_lap_time: float | None = None
    session_time_remaining_s: float | None = None
    session_laps_remaining: int | None = None
    avg_fuel_per_lap_l: float | None = None
    fuel_clean_laps_used: int = 0
    avg_lap_time_s: float | None = None
    player_id: int | None = None
    vehicle_class: str = ""
    has_telemetry: bool = False
    track_temp_c: float | None = None
    air_temp_c: float | None = None
    session_end_et: float | None = None
    max_laps: int | None = None
    is_fcy_or_yellow: bool = False
    last_lap_had_fcy: bool = False
    last_lap_minisectors: tuple[dict[str, object], ...] = ()
    worst_minisector_vs_rival: dict[str, object] | None = None
    live_minisectors: tuple[dict[str, object], ...] = ()
    current_minisector_idx: int | None = None
    rain_intensity: float = 0.0
    dark_cloud: float = 0.0
    track_wetness: float = 0.0
    track_condition: str = "SECA"
    brake_temp_max_c: float | None = None
    last_lap_coasting_pct: float | None = None
    last_lap_full_throttle_pct: float | None = None
    last_lap_max_brake_temp_c: float | None = None


# --- Helpers de normalización y parseo ---
def normalize_compound(front_raw: bytes, rear_raw: bytes = b"") -> str:
    """Normaliza el nombre del compuesto a Soft, Medium, Hard o Wet."""
    for raw_bytes in (front_raw, rear_raw):
        text = raw_bytes.split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()
        if not text:
            continue
        low = text.lower()
        if any(k in low for k in ("wet", "rain", "inter", "lluvia")):
            return "Wet"
        if "soft" in low or "blando" in low:
            return "Soft"
        if "med" in low:
            return "Medium"
        if "hard" in low or "duro" in low:
            return "Hard"
        return text
    return "Unknown"


def get_temp_thresholds(compound: str) -> tuple[float, float, float]:
    return COMPOUND_TEMP_THRESHOLDS.get(compound, COMPOUND_TEMP_THRESHOLDS["Unknown"])


def classify_temperature(temp_c: float | None, compound: str) -> tuple[str, bool]:
    """Devuelve (estado_térmico, está_sobrecalentada)."""
    if temp_c is None:
        return "desconocida", False
    cold_max, opt_max, overheat_min = get_temp_thresholds(compound)
    if temp_c >= overheat_min:
        return "alta", True
    if temp_c > opt_max:
        return "alta", False
    if temp_c < cold_max:
        return "fría", False
    return "óptima", False


def map_session_type(m_session: int) -> str:
    """Mapea rF2ScoringInfo.mSession a PRACTICE / QUALY / WARMUP / RACE."""
    if 0 <= m_session <= 4:
        return "PRACTICE"
    if 5 <= m_session <= 8:
        return "QUALY"
    if m_session == 9:
        return "WARMUP"
    if 10 <= m_session <= 13:
        return "RACE"
    return "UNKNOWN"


def _is_valid_scoring_info(info: rF2ScoringInfo, track_name_hint: bytes = b"") -> bool:
    if not (0 <= int(info.mSession) <= 13):
        return False
    info_track = info.mTrackName.split(b"\x00", 1)[0]
    if track_name_hint and info_track:
        if track_name_hint.lower() not in info_track.lower() and info_track.lower() not in track_name_hint.lower():
            return False
    # Validar que el bloque esté poblado (track name o distancia de vuelta o tiempo > 0)
    has_track = len(info_track) >= 2
    has_lap_dist = 100.0 <= float(info.mLapDist) <= 50000.0
    has_et = 0.0 <= float(info.mCurrentET) <= 1e7 and (float(info.mCurrentET) > 0.0 or float(info.mEndET) > 0.0)
    return has_track or has_lap_dist or has_et


def find_scoring_info(
    raw: bytes,
    track_name_hint: bytes = b"",
    cached_offset: int | None = None,
) -> tuple[rF2ScoringInfo | None, int | None]:
    """Lee rF2ScoringInfo desde LMU_Data (offset estándar + sonda por mTrackName si hay header extra)."""
    raw_len = len(raw)

    def _read_at(offset: int) -> rF2ScoringInfo | None:
        if offset < 0 or offset + SCORING_INFO_SIZE > raw_len:
            return None
        return rF2ScoringInfo.from_buffer_copy(raw[offset : offset + SCORING_INFO_SIZE])

    # 1. Offset cacheado o estándar inmediato antes de VEHICLES_OFFSET
    for cand in (cached_offset, SCORING_INFO_OFFSET, 0):
        if cand is None:
            continue
        info = _read_at(cand)
        if info is not None and _is_valid_scoring_info(info, track_name_hint):
            return info, cand

    # 2. Fallback: buscar mTrackName en la región previa a VEHICLES_OFFSET
    if len(track_name_hint) >= 3:
        search_from = 0
        limit = min(raw_len, VEHICLES_OFFSET)
        while True:
            pos = raw.find(track_name_hint, search_from, limit)
            if pos == -1:
                break
            info = _read_at(pos)
            if info is not None and _is_valid_scoring_info(info, track_name_hint):
                return info, pos
            search_from = pos + 1

    return None, None


def _speed_kmh_from_vec(vec: rF2Vec3) -> float:
    vx, vy, vz = float(vec.x), float(vec.y), float(vec.z)
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
        return 0.0
    return round(math.sqrt(vx * vx + vy * vy + vz * vz) * 3.6, 1)


def _clean_cstr(raw_bytes: bytes) -> str:
    return raw_bytes.split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()


def find_class_rivals(raw: bytes, player: rF2VehicleScoring) -> dict[str, object]:
    """
    Extrae del scoring de LMU/rF2 el rival inmediatamente adelante (y detrás) en la misma clase.
    Devuelve gap_ahead_s, last_lap_ahead_s, sector_delta_ahead, in_pits_ahead y gap_behind_s.
    """
    player_id = int(player.mID)
    player_place = int(player.mPlace)
    player_class = _clean_cstr(player.mVehicleClass).lower()

    rival_ahead: rF2VehicleScoring | None = None
    rival_behind: rF2VehicleScoring | None = None

    if player_place > 0:
        for idx in range(MAX_SCORING_VEHICLES):
            start = VEHICLES_OFFSET + idx * VEHICLE_SIZE
            if start + VEHICLE_SIZE > len(raw):
                break
            v = rF2VehicleScoring.from_buffer_copy(raw[start : start + VEHICLE_SIZE])
            v_place = int(v.mPlace)
            if v_place <= 0 or int(v.mID) == player_id:
                continue
            v_class = _clean_cstr(v.mVehicleClass).lower()
            if player_class and v_class and v_class != player_class:
                continue

            if v_place < player_place:
                if rival_ahead is None or v_place > int(rival_ahead.mPlace):
                    rival_ahead = v
            elif v_place > player_place:
                if rival_behind is None or v_place < int(rival_behind.mPlace):
                    rival_behind = v

    gap_ahead_s: float | None = None
    last_lap_ahead_s: float | None = None
    sector_delta_ahead: dict[str, float | None] | None = None
    in_pits_ahead = False
    rival_ahead_name: str | None = None

    if rival_ahead is not None:
        rival_ahead_name = _clean_cstr(rival_ahead.mDriverName) or None
        in_pits_ahead = bool(rival_ahead.mInPits)

        if int(rival_ahead.mPlace) == player_place - 1 and player.mTimeBehindNext >= 0.0:
            gap_ahead_s = round(float(player.mTimeBehindNext), 3)
        elif player.mTimeBehindLeader >= 0.0 and rival_ahead.mTimeBehindLeader >= 0.0:
            diff = float(player.mTimeBehindLeader) - float(rival_ahead.mTimeBehindLeader)
            if diff >= 0.0:
                gap_ahead_s = round(diff, 3)
        if gap_ahead_s is None and player.mTimeBehindNext > 0.0:
            gap_ahead_s = round(float(player.mTimeBehindNext), 3)

        if rival_ahead.mLastLapTime > 0.0:
            last_lap_ahead_s = round(float(rival_ahead.mLastLapTime), 3)

        p_s1, p_s2, p_s3 = _extract_last_sectors(player)
        r_s1, r_s2, r_s3 = _extract_last_sectors(rival_ahead)
        deltas = {
            "S1": round(p_s1 - r_s1, 3) if p_s1 is not None and r_s1 is not None else None,
            "S2": round(p_s2 - r_s2, 3) if p_s2 is not None and r_s2 is not None else None,
            "S3": round(p_s3 - r_s3, 3) if p_s3 is not None and r_s3 is not None else None,
        }
        if any(v is not None for v in deltas.values()):
            sector_delta_ahead = deltas
    elif player.mTimeBehindNext > 0.0:
        gap_ahead_s = round(float(player.mTimeBehindNext), 3)

    gap_behind_s: float | None = None
    if rival_behind is not None:
        if int(rival_behind.mPlace) == player_place + 1 and rival_behind.mTimeBehindNext >= 0.0:
            gap_behind_s = round(float(rival_behind.mTimeBehindNext), 3)
        elif rival_behind.mTimeBehindLeader >= 0.0 and player.mTimeBehindLeader >= 0.0:
            diff_b = float(rival_behind.mTimeBehindLeader) - float(player.mTimeBehindLeader)
            if diff_b >= 0.0:
                gap_behind_s = round(diff_b, 3)

    return {
        "rival_ahead_id": int(rival_ahead.mID) if rival_ahead is not None else None,
        "rival_ahead_name": rival_ahead_name,
        "gap_ahead_s": gap_ahead_s,
        "last_lap_ahead_s": last_lap_ahead_s,
        "sector_delta_ahead": sector_delta_ahead,
        "in_pits_ahead": in_pits_ahead,
        "rival_lap_dist_m": float(rival_ahead.mLapDist) if rival_ahead is not None else None,
        "rival_time_into_lap_s": float(rival_ahead.mTimeIntoLap) if rival_ahead is not None else None,
        "rival_speed_kmh": _speed_kmh_from_vec(rival_ahead.mLocalVel) if rival_ahead is not None else None,
        "gap_behind_s": gap_behind_s,
    }


IS_PLAYER_OFFSET = rF2VehicleScoring.mIsPlayer.offset


def get_lmu_player(raw: bytes) -> rF2VehicleScoring | None:
    """
    Obtiene estrictamente el struct rF2VehicleScoring del jugador con mIsPlayer == 1.
    Nunca devuelve otro auto de la grilla ni usa fallbacks de nombre/índice.
    Si el jugador no aparece en el tick actual (ej. pantalla de carga), devuelve None.
    """
    raw_len = len(raw)
    for idx in range(MAX_SCORING_VEHICLES):
        start = VEHICLES_OFFSET + idx * VEHICLE_SIZE
        if start + VEHICLE_SIZE > raw_len:
            break
        # Exigir byte exacto == 1 (evita falsos positivos con memoria sin inicializar)
        if raw[start + IS_PLAYER_OFFSET] != 1:
            continue
        v = rF2VehicleScoring.from_buffer_copy(raw[start : start + VEHICLE_SIZE])
        if int(v.mID) < 0:
            continue
        if not _clean_cstr(v.mDriverName) and not _clean_cstr(v.mVehicleName):
            continue
        return v
    return None


def get_lmu_telem_header(raw: bytes) -> tuple[int, int | None, bool]:
    """
    Lee el encabezado nativo de telemetría LMU en TELEM_NUM_VEHICLES_OFFSET:
    (activeVehicles, playerVehicleIdx, playerHasVehicle).
    Si el formato es int32 legado de rF2 (byte2 == 0), devuelve (num_vehicles, None, False).
    """
    max_slots = max(0, (len(raw) - TELEM_VEHICLES_OFFSET) // TELEM_VEHICLE_SIZE)
    if max_slots == 0:
        return 0, None, False
    if 0 <= TELEM_NUM_VEHICLES_OFFSET and TELEM_NUM_VEHICLES_OFFSET + 4 <= len(raw):
        b0, b1, b2, b3 = raw[TELEM_NUM_VEHICLES_OFFSET : TELEM_NUM_VEHICLES_OFFSET + 4]
        if b2 == 1 and b3 == 0 and 1 <= b0 <= MAX_SCORING_VEHICLES and b1 < b0:
            return min(int(b0), max_slots), int(b1), True
        num_i32 = struct.unpack_from("<i", raw, TELEM_NUM_VEHICLES_OFFSET)[0]
        if 1 <= num_i32 <= MAX_SCORING_VEHICLES:
            return min(num_i32, max_slots), None, False
        if 1 <= b0 <= MAX_SCORING_VEHICLES:
            return min(int(b0), max_slots), None, False
    return min(MAX_SCORING_VEHICLES, max_slots), None, False


def get_lmu_num_vehicles(raw: bytes) -> int:
    """Lee mNumVehicles del encabezado de telemetría (int32 rF2 o uint8 activeVehicles LMU)."""
    num_vehicles, _, _ = get_lmu_telem_header(raw)
    return num_vehicles


def _is_telem_populated(telem: rF2VehicleTelemetry) -> bool:
    if telem.mVehicleName.split(b"\x00", 1)[0]:
        return True
    if telem.mElapsedTime > 0.0 or telem.mFuel > 0.0 or telem.mFuelCapacity > 0.0:
        return True
    for idx in range(4):
        w = telem.mWheel[idx]
        if w.mWear > 0.0 or _extract_wheel_temp_c(w) is not None:
            return True
    return False


def _telem_matches_player(
    telem: rF2VehicleTelemetry, player_id: int, veh_name_clean: bytes
) -> bool:
    if int(telem.mID) != player_id:
        return False
    t_name = telem.mVehicleName.split(b"\x00", 1)[0]
    if veh_name_clean and t_name and t_name != veh_name_clean:
        return False
    if player_id == 0 and not t_name and not _is_telem_populated(telem):
        return False
    return True


def find_player_telemetry(
    raw: bytes, player: rF2VehicleScoring | None = None
) -> tuple[rF2VehicleTelemetry | None, int | None]:
    """Busca el struct rF2VehicleTelemetry del jugador iterando mNumVehicles por mID == player_id."""
    if player is None:
        player = get_lmu_player(raw)
    if player is None:
        return None, None

    raw_len = len(raw)
    player_id = int(player.mID)
    veh_name_clean = player.mVehicleName.split(b"\x00", 1)[0]
    max_slots = max(0, (raw_len - TELEM_VEHICLES_OFFSET) // TELEM_VEHICLE_SIZE)
    num_vehicles, player_idx_hint, has_player_hint = get_lmu_telem_header(raw)

    def _read_at(offset: int) -> rF2VehicleTelemetry | None:
        if offset < 0 or offset + TELEM_VEHICLE_SIZE > raw_len:
            return None
        return rF2VehicleTelemetry.from_buffer_copy(
            raw[offset : offset + TELEM_VEHICLE_SIZE]
        )

    # 0. Fast-path usando playerVehicleIdx del header nativo LMU, validando mID exacto
    if has_player_hint and player_idx_hint is not None and player_idx_hint < max_slots:
        hint_offset = TELEM_VEHICLES_OFFSET + player_idx_hint * TELEM_VEHICLE_SIZE
        telem_hint = _read_at(hint_offset)
        if telem_hint is not None and _telem_matches_player(telem_hint, player_id, veh_name_clean):
            return telem_hint, hint_offset

    # 1. Iterar explícitamente por mNumVehicles buscando telemetry.mID == player_id
    for idx in range(num_vehicles):
        offset = TELEM_VEHICLES_OFFSET + idx * TELEM_VEHICLE_SIZE
        telem = _read_at(offset)
        if telem is not None and _telem_matches_player(telem, player_id, veh_name_clean):
            return telem, offset

    # 2. Si mNumVehicles estuviera desactualizado, revisar el resto de slots válidos por mID
    for idx in range(num_vehicles, max_slots):
        offset = TELEM_VEHICLES_OFFSET + idx * TELEM_VEHICLE_SIZE
        telem = _read_at(offset)
        if telem is not None and _telem_matches_player(telem, player_id, veh_name_clean):
            return telem, offset

    return None, None


def get_lmu_fuel(raw: bytes, player: rF2VehicleScoring | None = None) -> float:
    """Lee mFuel (litros) del rF2VehicleTelemetry que matchea el mID del jugador."""
    telem, _ = find_player_telemetry(raw, player)
    if telem is not None and 0.0 <= telem.mFuel <= 300.0:
        return round(float(telem.mFuel), 3)
    return 0.0


def _kelvin_to_celsius(val_k: float) -> float | None:
    if 200.0 <= val_k <= 600.0:
        return val_k - 273.15
    return None


def _brake_kelvin_to_celsius(val_k: float) -> float | None:
    if math.isfinite(val_k) and 250.0 <= val_k <= 1800.0:
        return round(val_k - 273.15, 1)
    return None


def classify_track_condition(track_wetness: float, rain_intensity: float) -> str:
    if track_wetness >= 0.35 or rain_intensity >= 0.45:
        return "MOJADA"
    if track_wetness >= 0.12 or rain_intensity >= 0.08:
        return "HÚMEDA"
    return "SECA"


def _extract_wheel_temp_c(wheel: rF2WheelTelemetry) -> float | None:
    surface_temps = [
        c for k in wheel.mTemperature if (c := _kelvin_to_celsius(k)) is not None
    ]
    if surface_temps:
        return round(sum(surface_temps) / len(surface_temps), 1)
    carcass = _kelvin_to_celsius(wheel.mTireCarcassTemperature)
    if carcass is not None:
        return round(carcass, 1)
    inner_temps = [
        c
        for k in wheel.mTireInnerLayerTemperature
        if (c := _kelvin_to_celsius(k)) is not None
    ]
    if inner_temps:
        return round(sum(inner_temps) / len(inner_temps), 1)
    return None


def is_valid_wear_pct(wear_pct: float | None, *, allow_zero: bool = False) -> bool:
    """Valida que el porcentaje de vida de goma sea finito y confiable (descarta None, NaN y 0.0 falso)."""
    if wear_pct is None or not math.isfinite(wear_pct):
        return False
    if wear_pct < 0.0 or wear_pct > 100.0:
        return False
    if wear_pct == 0.0 and not allow_zero:
        return False
    return True


def _extract_wheel_wear_pct(
    wheel: rF2WheelTelemetry,
    temp_c: float | None,
    *,
    allow_zero_if_flat: bool = False,
) -> float | None:
    wear = float(wheel.mWear)
    if not math.isfinite(wear):
        return None
    # Descarta subnormales/ruido (< 0.005 -> < 0.5%) que antes se redondeaban a 0.0%
    if 0.005 <= wear <= 1.0:
        return round(wear * 100.0, 1)
    # Solo aceptar 0.0% si ya hubo lectura válida previa y la rueda reporta pinchadura real
    if wear == 0.0 and allow_zero_if_flat and temp_c is not None and bool(wheel.mFlat):
        return 0.0
    return None


def _extract_last_sectors(
    player: rF2VehicleScoring,
) -> tuple[float | None, float | None, float | None]:
    """Convierte mLastSector1, mLastSector2 (acumulado S1+S2 en rF2/LMU) y mLastLapTime en (s1, s2, s3)."""
    s1_raw = float(player.mLastSector1)
    s2_cum = float(player.mLastSector2)
    lap_raw = float(player.mLastLapTime)

    s1 = round(s1_raw, 3) if 0.5 < s1_raw < 300.0 else None
    if s1 is not None and s2_cum > s1_raw + 0.5 and s2_cum < 600.0:
        s2 = round(s2_cum - s1_raw, 3)
    else:
        s2 = None

    if s1 is not None and s2 is not None and lap_raw > s2_cum + 0.5 and lap_raw < 900.0:
        s3 = round(lap_raw - s2_cum, 3)
    else:
        s3 = None

    return s1, s2, s3


# --- Monitor compartido thread-safe ---
class TireMonitor:
    """Lector único de LMU_Data y calculador de desgaste promedio por vuelta."""

    def __init__(self, mem_name: str = LMU_MEM, mem_size: int = LMU_MEM_SIZE):
        self.mem_name = mem_name
        self.mem_size = mem_size
        self._mm: mmap.mmap | None = None
        self._mm_lock = threading.Lock()
        self._lock = threading.Lock()
        self._latest: TelemetrySnapshot | None = None
        self._cached_telem_offset: int | None = None
        self._cached_scoring_info_offset: int | None = None

        # Estado de seguimiento de desgaste por stint
        self._last_vehicle: str = ""
        self._last_player_id: int | None = None
        self._last_lap: int | None = None
        self._pit_during_lap: bool = False
        self._lap_start_wear: dict[str, float | None] = {w: None for w in WHEEL_NAMES}
        self._last_valid_wear: dict[str, float | None] = {w: None for w in WHEEL_NAMES}
        self._last_compound: str = "Unknown"
        self._wear_deltas: dict[str, list[float]] = {w: [] for w in WHEEL_NAMES}
        self._clean_laps_recorded: int = 0
        self._stint_number: int = 1
        self._last_lap_was_clean: bool = True
        self._last_lap_in_pit: bool = False
        self._fcy_during_lap: bool = False
        self._last_lap_had_fcy: bool = False
        self._has_seen_positive_wear: bool = False
        self._minisector_analyzer = MiniSectorAnalyzer(num_sectors=12)
        self._last_lap_minisectors: tuple[dict[str, object], ...] = ()
        self._worst_minisector_vs_rival: dict[str, object] | None = None
        self._lap_drive_samples: int = 0
        self._lap_coasting_samples: int = 0
        self._lap_full_throttle_samples: int = 0
        self._lap_max_brake_temp_c: float | None = None
        self._last_lap_coasting_pct: float | None = None
        self._last_lap_full_throttle_pct: float | None = None
        self._last_lap_max_brake_temp_c: float | None = None
        self._last_wear_debug_ts: float = 0.0
        self._logged_offset_probe: bool = False
        self._debug_wear: bool = os.environ.get("LMU_DEBUG_WEAR", "").strip() in ("1", "true", "True")

        # Estado de seguimiento de combustible y ritmo limpio por sesión
        self._fuel_lap_start: float | None = None
        self._fuel_lap_records: list[dict[str, Any]] = []
        self._avg_fuel_per_lap_l: float | None = None
        self._fuel_clean_laps_used: int = 0
        self._clean_lap_times: list[float] = []
        self._avg_lap_time_s: float | None = None

    @property
    def is_connected(self) -> bool:
        with self._mm_lock:
            return self._mm is not None

    def connect(self) -> bool:
        """Intenta enlazar con la memoria compartida LMU_Data."""
        with self._mm_lock:
            if self._mm is not None:
                return True
            sizes_to_try = [self.mem_size]
            if LMU_MEM_FALLBACK_SIZE < self.mem_size:
                sizes_to_try.append(LMU_MEM_FALLBACK_SIZE)

            for size in sizes_to_try:
                try:
                    mm = mmap.mmap(-1, size, tagname=self.mem_name, access=mmap.ACCESS_READ)
                    mm.seek(0)
                    raw = mm.read(size)
                    if get_lmu_player(raw) is not None:
                        self._mm = mm
                        self.mem_size = size
                        return True
                    mm.close()
                except Exception:
                    continue
            return False

    def close(self) -> None:
        with self._mm_lock:
            if self._mm is not None:
                try:
                    self._mm.close()
                except Exception:
                    pass
                self._mm = None
        with self._lock:
            self._cached_telem_offset = None
            if self._latest is not None:
                self._latest = TelemetrySnapshot(
                    timestamp=time.time(),
                    connected=False,
                    driver_name=self._latest.driver_name,
                    vehicle_name=self._latest.vehicle_name,
                    lap_number=self._latest.lap_number,
                    in_pits=self._latest.in_pits,
                    last_lap_time=self._latest.last_lap_time,
                    gap_ahead=self._latest.gap_ahead,
                    fuel_liters=self._latest.fuel_liters,
                    compound=self._latest.compound,
                    wheels=self._latest.wheels,
                    critical_wheel=self._latest.critical_wheel,
                    critical_wear_pct=self._latest.critical_wear_pct,
                    critical_laps_remaining=self._latest.critical_laps_remaining,
                    clean_laps_recorded=self._latest.clean_laps_recorded,
                    track_name=self._latest.track_name,
                    fuel_capacity_liters=self._latest.fuel_capacity_liters,
                    last_s1_s=self._latest.last_s1_s,
                    last_s2_s=self._latest.last_s2_s,
                    last_s3_s=self._latest.last_s3_s,
                    avg_wear_pct=self._latest.avg_wear_pct,
                    stint_number=self._latest.stint_number,
                    last_lap_was_clean=self._latest.last_lap_was_clean,
                    last_lap_in_pit=self._latest.last_lap_in_pit,
                    rival_ahead_name=self._latest.rival_ahead_name,
                    gap_ahead_s=self._latest.gap_ahead_s,
                    last_lap_ahead_s=self._latest.last_lap_ahead_s,
                    sector_delta_ahead=self._latest.sector_delta_ahead,
                    in_pits_ahead=self._latest.in_pits_ahead,
                    gap_behind_s=self._latest.gap_behind_s,
                    session_type=self._latest.session_type,
                    best_lap_time=self._latest.best_lap_time,
                    session_time_remaining_s=self._latest.session_time_remaining_s,
                    session_laps_remaining=self._latest.session_laps_remaining,
                    avg_fuel_per_lap_l=self._latest.avg_fuel_per_lap_l,
                    fuel_clean_laps_used=self._latest.fuel_clean_laps_used,
                    avg_lap_time_s=self._latest.avg_lap_time_s,
                    player_id=self._latest.player_id,
                    vehicle_class=self._latest.vehicle_class,
                    has_telemetry=self._latest.has_telemetry,
                    track_temp_c=self._latest.track_temp_c,
                    air_temp_c=self._latest.air_temp_c,
                    session_end_et=self._latest.session_end_et,
                    max_laps=self._latest.max_laps,
                    is_fcy_or_yellow=self._latest.is_fcy_or_yellow,
                    last_lap_had_fcy=self._latest.last_lap_had_fcy,
                    last_lap_minisectors=self._latest.last_lap_minisectors,
                    worst_minisector_vs_rival=self._latest.worst_minisector_vs_rival,
                    live_minisectors=self._latest.live_minisectors,
                    current_minisector_idx=self._latest.current_minisector_idx,
                    rain_intensity=self._latest.rain_intensity,
                    dark_cloud=self._latest.dark_cloud,
                    track_wetness=self._latest.track_wetness,
                    track_condition=self._latest.track_condition,
                    brake_temp_max_c=self._latest.brake_temp_max_c,
                    last_lap_coasting_pct=self._latest.last_lap_coasting_pct,
                    last_lap_full_throttle_pct=self._latest.last_lap_full_throttle_pct,
                    last_lap_max_brake_temp_c=self._latest.last_lap_max_brake_temp_c,
                )

    def reset_stint(self, current_wear: dict[str, float | None] | None = None) -> None:
        """Reinicia el historial de desgaste tras un cambio de neumáticos."""
        self._wear_deltas = {w: [] for w in WHEEL_NAMES}
        self._clean_laps_recorded = 0
        self._pit_during_lap = False
        self._has_seen_positive_wear = False
        if current_wear is not None:
            self._lap_start_wear = dict(current_wear)
            self._last_valid_wear = dict(current_wear)
            if any(w is not None and w > 0.0 for w in current_wear.values()):
                self._has_seen_positive_wear = True
        else:
            self._lap_start_wear = {w: None for w in WHEEL_NAMES}
            self._last_valid_wear = {w: None for w in WHEEL_NAMES}

    def reset_session(self) -> None:
        """Reinicia todo el estado de sesión y cache de offsets."""
        with self._lock:
            self._cached_telem_offset = None
            self._cached_scoring_info_offset = None
            self._last_player_id = None
            self._last_lap = None
            self._last_compound = "Unknown"
            self._stint_number = 1
            self._last_lap_was_clean = True
            self._last_lap_in_pit = False
            self._fcy_during_lap = False
            self._last_lap_had_fcy = False
            self._minisector_analyzer.reset()
            self._last_lap_minisectors = ()
            self._worst_minisector_vs_rival = None
            self._lap_drive_samples = 0
            self._lap_coasting_samples = 0
            self._lap_full_throttle_samples = 0
            self._lap_max_brake_temp_c = None
            self._last_lap_coasting_pct = None
            self._last_lap_full_throttle_pct = None
            self._last_lap_max_brake_temp_c = None
            self._fuel_lap_start = None
            self._fuel_lap_records.clear()
            self._avg_fuel_per_lap_l = None
            self._fuel_clean_laps_used = 0
            self._clean_lap_times.clear()
            self._avg_lap_time_s = None
            self.reset_stint()

    def get_latest_snapshot(self) -> TelemetrySnapshot | None:
        """Devuelve el último snapshot leído sin tocar mmap (uso seguro desde UI)."""
        with self._lock:
            return self._latest

    def poll(self) -> TelemetrySnapshot | None:
        """Lee LMU_Data una sola vez de forma thread-safe y actualiza el snapshot compartido."""
        if not self.is_connected and not self.connect():
            return None
        with self._mm_lock:
            if self._mm is None:
                return None
            try:
                self._mm.seek(0)
                raw = self._mm.read(self.mem_size)
            except Exception:
                raw = None
        if raw is None:
            self.close()
            return None
        return self.update_from_raw(raw)

    def _find_player_telemetry(
        self, raw: bytes, player: rF2VehicleScoring
    ) -> rF2VehicleTelemetry | None:
        raw_len = len(raw)
        player_id = int(player.mID)
        veh_name_clean = player.mVehicleName.split(b"\x00", 1)[0]

        # 1. Usar offset cacheado si sigue matcheando el mismo player_id
        if self._cached_telem_offset is not None:
            off = self._cached_telem_offset
            if 0 <= off and off + TELEM_VEHICLE_SIZE <= raw_len:
                telem = rF2VehicleTelemetry.from_buffer_copy(
                    raw[off : off + TELEM_VEHICLE_SIZE]
                )
                if _telem_matches_player(telem, player_id, veh_name_clean):
                    return telem
            self._cached_telem_offset = None

        # 2. Buscar iterando por mNumVehicles en TELEM_VEHICLES_OFFSET
        telem, found_offset = find_player_telemetry(raw, player)
        if telem is not None and found_offset is not None:
            self._cached_telem_offset = found_offset
        return telem

    def update_from_raw(self, raw: bytes) -> TelemetrySnapshot | None:
        """Parsea un buffer de LMU_Data, actualiza métricas de desgaste y retorna snapshot."""
        player = get_lmu_player(raw)
        if player is None:
            return None

        player_id = int(player.mID)
        driver = _clean_cstr(player.mDriverName) or "Piloto"
        vehicle = _clean_cstr(player.mVehicleName)
        vehicle_class = _clean_cstr(player.mVehicleClass)
        completed_laps = int(player.mTotalLaps)
        in_pits = bool(player.mInPits)
        last_lap_time = float(player.mLastLapTime)
        rivals = find_class_rivals(raw, player)
        gap_ahead_s = rivals["gap_ahead_s"]  # type: ignore[assignment]
        gap_ahead = float(gap_ahead_s) if gap_ahead_s is not None else float(player.mTimeBehindNext)
        last_s1_s, last_s2_s, last_s3_s = _extract_last_sectors(player)

        telem = self._find_player_telemetry(raw, player)
        if not vehicle and telem is not None:
            vehicle = _clean_cstr(telem.mVehicleName)
        track_hint = (
            telem.mTrackName.split(b"\x00", 1)[0]
            if telem is not None
            else b""
        )
        scoring_info, found_scoring_off = find_scoring_info(
            raw,
            track_name_hint=track_hint,
            cached_offset=self._cached_scoring_info_offset,
        )
        if found_scoring_off is not None:
            self._cached_scoring_info_offset = found_scoring_off
        session_type = (
            map_session_type(int(scoring_info.mSession))
            if scoring_info is not None
            else "UNKNOWN"
        )
        session_time_remaining_s: float | None = None
        session_laps_remaining: int | None = None
        session_end_et: float | None = None
        max_laps: int | None = None
        track_temp_c: float | None = None
        air_temp_c: float | None = None
        is_fcy_or_yellow = False
        rain_intensity = 0.0
        dark_cloud = 0.0
        track_wetness = 0.0
        if scoring_info is not None:
            cur_et = float(scoring_info.mCurrentET)
            end_et = float(scoring_info.mEndET)
            if math.isfinite(end_et) and 0.0 < end_et < 1e7:
                session_end_et = round(end_et, 1)
            if math.isfinite(cur_et) and math.isfinite(end_et) and 0.0 <= cur_et < end_et < 1e7:
                session_time_remaining_s = round(end_et - cur_et, 1)
            raw_max_laps = int(scoring_info.mMaxLaps)
            if 0 < raw_max_laps < 10000:
                max_laps = raw_max_laps
                if raw_max_laps >= completed_laps:
                    session_laps_remaining = raw_max_laps - completed_laps

            raw_tt = float(scoring_info.mTrackTemp)
            raw_at = float(scoring_info.mAmbientTemp)
            if math.isfinite(raw_tt) and -20.0 <= raw_tt <= 100.0 and raw_tt != 0.0:
                track_temp_c = round(raw_tt, 1)
            if math.isfinite(raw_at) and -30.0 <= raw_at <= 70.0 and raw_at != 0.0:
                air_temp_c = round(raw_at, 1)

            raw_rain = float(scoring_info.mRaining)
            raw_cloud = float(scoring_info.mDarkCloud)
            raw_wet = float(scoring_info.mAvgPathWetness)
            if math.isfinite(raw_rain) and 0.0 <= raw_rain <= 1.0:
                rain_intensity = round(raw_rain, 3)
            if math.isfinite(raw_cloud) and 0.0 <= raw_cloud <= 1.0:
                dark_cloud = round(raw_cloud, 3)
            if math.isfinite(raw_wet) and 0.0 <= raw_wet <= 1.0:
                track_wetness = round(raw_wet, 3)

            # rF2 mYellowFlagState: 1..7 indica FCY / Safety Car / Red Flag activo
            yellow_state = int(scoring_info.mYellowFlagState)
            is_fcy_or_yellow = 1 <= yellow_state <= 7
        track_condition = classify_track_condition(track_wetness, rain_intensity)

        best_lap_raw = float(player.mBestLapTime)
        best_lap_time = round(best_lap_raw, 3) if math.isfinite(best_lap_raw) and best_lap_raw > 0.0 else None
        if telem is not None and math.isfinite(telem.mFuel) and 0.0 <= telem.mFuel <= 300.0:
            fuel_liters = round(float(telem.mFuel), 3)
        else:
            fuel_liters = 0.0

        if telem is not None and math.isfinite(telem.mFuelCapacity) and 1.0 <= telem.mFuelCapacity <= 300.0:
            fuel_capacity_liters = round(float(telem.mFuelCapacity), 1)
        else:
            fuel_capacity_liters = 100.0

        brake_temp_max_c: float | None = None
        player_throttle: float | None = None
        player_brake: float | None = None

        if telem is not None:
            raw_thr = float(telem.mFilteredThrottle)
            raw_brk = float(telem.mFilteredBrake)
            if math.isfinite(raw_thr) and 0.0 <= raw_thr <= 1.0:
                player_throttle = raw_thr
            if math.isfinite(raw_brk) and 0.0 <= raw_brk <= 1.0:
                player_brake = raw_brk
            b_temps = [
                bt
                for idx in range(4)
                if (bt := _brake_kelvin_to_celsius(float(telem.mWheel[idx].mBrakeTemp))) is not None
            ]
            if b_temps:
                brake_temp_max_c = max(b_temps)

            track_name = (
                telem.mTrackName.split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()
                or "Unknown"
            )
            compound = normalize_compound(
                telem.mFrontTireCompoundName, telem.mRearTireCompoundName
            )
            allow_zero_flat = self._has_seen_positive_wear and (
                self._clean_laps_recorded > 0 or completed_laps > 0
            )
            raw_wheels: dict[str, tuple[float | None, float | None, bool, bool]] = {}
            raw_mwear_values: list[float] = []
            raw_mflat_values: list[bool] = []
            raw_temp_values: list[float | None] = []
            for idx, w_name in enumerate(WHEEL_NAMES):
                w_struct = telem.mWheel[idx]
                temp_c = _extract_wheel_temp_c(w_struct)
                wear_pct = _extract_wheel_wear_pct(
                    w_struct, temp_c, allow_zero_if_flat=allow_zero_flat
                )
                raw_mwear_values.append(float(w_struct.mWear))
                raw_mflat_values.append(bool(w_struct.mFlat))
                raw_temp_values.append(temp_c)
                raw_wheels[w_name] = (
                    wear_pct,
                    temp_c,
                    bool(w_struct.mFlat),
                    bool(w_struct.mDetached),
                )

            # Log puntual/debug de valores crudos de mWear para diagnosticar lecturas en 0% o --%
            now_mono = time.monotonic()
            all_wear_missing = all(raw_wheels[w][0] is None for w in WHEEL_NAMES)
            any_temp_present = any(t is not None for t in raw_temp_values)
            should_log_debug = (
                self._debug_wear and (now_mono - self._last_wear_debug_ts) >= 2.0
            ) or (
                all_wear_missing
                and any_temp_present
                and (now_mono - self._last_wear_debug_ts) >= 15.0
            )
            if should_log_debug:
                self._last_wear_debug_ts = now_mono
                wear_str = ", ".join(
                    f"{w}={val:.6g}" for w, val in zip(WHEEL_NAMES, raw_mwear_values)
                )
                temp_str = ", ".join(
                    f"{w}={f'{t:.1f}C' if t is not None else 'None'}"
                    for w, t in zip(WHEEL_NAMES, raw_temp_values)
                )
                print(
                    f"[TireMonitor DEBUG] raw mWear: {wear_str} | "
                    f"mFlat: {raw_mflat_values} | temp: {temp_str} | "
                    f"telem_offset={self._cached_telem_offset}"
                )
                # Sonda única de offsets cercanos en mWheel[0] por si LMU desplazó mWear
                if all_wear_missing and not self._logged_offset_probe:
                    self._logged_offset_probe = True
                    w0_bytes = bytes(telem.mWheel[0])
                    candidates: list[str] = []
                    for probe_off in range(0, len(w0_bytes) - 8 + 1, 4):
                        val = struct.unpack_from("<d", w0_bytes, probe_off)[0]
                        if math.isfinite(val) and 0.2 <= val <= 1.0:
                            candidates.append(f"+{probe_off}={val:.4f}")
                    print(
                        f"[TireMonitor DEBUG] mWheel[0] doubles en [0.2..1.0] (mWear esperado en +152): "
                        f"{', '.join(candidates) if candidates else 'ninguno'}"
                    )
        else:
            track_name = "Unknown"
            compound = "Unknown"
            raw_wheels = {w: (None, None, False, False) for w in WHEEL_NAMES}

        curr_wear = {w: raw_wheels[w][0] for w in WHEEL_NAMES}

        with self._lock:
            # Detectar nueva sesión o cambio de auto real (ignora nombres genéricos/vacíos y mismo mID)
            real_car_changed = (
                is_valid_car_name(vehicle)
                and bool(self._last_vehicle)
                and vehicle != self._last_vehicle
                and (self._last_player_id is None or player_id != self._last_player_id)
                and fuel_liters > 0.0
            )
            if (self._last_lap is not None and completed_laps < self._last_lap) or real_car_changed:
                self._cached_telem_offset = None
                self._stint_number = 1
                self._last_lap_was_clean = True
                self._last_lap_in_pit = False
                self._fcy_during_lap = False
                self._last_lap_had_fcy = False
                self._minisector_analyzer.reset()
                self._last_lap_minisectors = ()
                self._worst_minisector_vs_rival = None
                self._lap_drive_samples = 0
                self._lap_coasting_samples = 0
                self._lap_full_throttle_samples = 0
                self._lap_max_brake_temp_c = None
                self._last_lap_coasting_pct = None
                self._last_lap_full_throttle_pct = None
                self._last_lap_max_brake_temp_c = None
                self._fuel_lap_start = fuel_liters if fuel_liters > 0.0 else None
                self._fuel_lap_records.clear()
                self._avg_fuel_per_lap_l = None
                self._fuel_clean_laps_used = 0
                self._clean_lap_times.clear()
                self._avg_lap_time_s = None
                self.reset_stint(curr_wear)
                self._last_lap = completed_laps

            if is_valid_car_name(vehicle):
                self._last_vehicle = vehicle
            self._last_player_id = player_id

            # Detectar cambio de neumáticos en boxes (subida de vida > 2% o cambio de compuesto)
            tire_changed = False
            if (
                compound != "Unknown"
                and self._last_compound != "Unknown"
                and compound != self._last_compound
            ):
                tire_changed = True
            else:
                for w in WHEEL_NAMES:
                    w_now = curr_wear[w]
                    w_prev = self._last_valid_wear[w]
                    if w_now is not None and w_prev is not None and w_now > w_prev + 2.0:
                        tire_changed = True
                        break

            if tire_changed:
                self._stint_number += 1
                self.reset_stint(curr_wear)
                self._last_lap = completed_laps

            if compound != "Unknown":
                self._last_compound = compound

            if in_pits:
                self._pit_during_lap = True
            if is_fcy_or_yellow:
                self._fcy_during_lap = True

            # Inicializar base de vuelta si es la primera lectura válida
            if self._last_lap is None:
                self._last_lap = completed_laps
                self._lap_start_wear = dict(curr_wear)
            else:
                # Completar valores faltantes de inicio de vuelta si recién aparecieron
                for w in WHEEL_NAMES:
                    if self._lap_start_wear[w] is None and curr_wear[w] is not None:
                        self._lap_start_wear[w] = curr_wear[w]

            # Inicializar o actualizar referencia de combustible (recarga en boxes)
            if fuel_liters > 0.0:
                if self._fuel_lap_start is None or fuel_liters > self._fuel_lap_start + 1.0:
                    self._fuel_lap_start = fuel_liters

            # Acumular métricas de conducción de la vuelta en curso (pedales, coasting y temp máx de frenos)
            player_speed_kmh = _speed_kmh_from_vec(player.mLocalVel)
            if not in_pits and player_speed_kmh > 25.0 and player_throttle is not None and player_brake is not None:
                self._lap_drive_samples += 1
                if player_throttle < 0.05 and player_brake < 0.05:
                    self._lap_coasting_samples += 1
                if player_throttle >= 0.95:
                    self._lap_full_throttle_samples += 1
            if not in_pits and brake_temp_max_c is not None:
                if self._lap_max_brake_temp_c is None or brake_temp_max_c > self._lap_max_brake_temp_c:
                    self._lap_max_brake_temp_c = brake_temp_max_c

            # Actualizar rastreador de mini-sectores (jugador + rival de adelante en clase)
            track_len_m = (
                float(scoring_info.mLapDist)
                if scoring_info is not None and 500.0 <= float(scoring_info.mLapDist) <= 50000.0
                else None
            )
            self._minisector_analyzer.update(
                track_length_m=track_len_m,
                player_lap_dist_m=float(player.mLapDist),
                player_time_into_lap_s=float(player.mTimeIntoLap),
                player_speed_kmh=player_speed_kmh,
                player_in_pits=in_pits,
                rival_id=rivals["rival_ahead_id"],  # type: ignore[arg-type]
                rival_lap_dist_m=rivals["rival_lap_dist_m"],  # type: ignore[arg-type]
                rival_time_into_lap_s=rivals["rival_time_into_lap_s"],  # type: ignore[arg-type]
                rival_speed_kmh=rivals["rival_speed_kmh"],  # type: ignore[arg-type]
                rival_in_pits=bool(rivals["in_pits_ahead"]),
            )

            # Al cruzar línea de meta: registrar desgaste y consumo de combustible de vuelta limpia (sin pits ni FCY/SC)
            if completed_laps > self._last_lap:
                if self._lap_drive_samples > 0:
                    self._last_lap_coasting_pct = round(
                        (self._lap_coasting_samples / self._lap_drive_samples) * 100.0, 1
                    )
                    self._last_lap_full_throttle_pct = round(
                        (self._lap_full_throttle_samples / self._lap_drive_samples) * 100.0, 1
                    )
                else:
                    self._last_lap_coasting_pct = None
                    self._last_lap_full_throttle_pct = None
                self._last_lap_max_brake_temp_c = self._lap_max_brake_temp_c
                self._lap_drive_samples = 0
                self._lap_coasting_samples = 0
                self._lap_full_throttle_samples = 0
                self._lap_max_brake_temp_c = None

                lap_minisectors = self._minisector_analyzer.on_player_lap_completed(last_lap_time)
                self._last_lap_minisectors = tuple(lap_minisectors)
                ms_summary = self._minisector_analyzer.get_summary()
                self._worst_minisector_vs_rival = ms_summary["worst_vs_rival"]
                lap_had_fcy = self._fcy_during_lap or is_fcy_or_yellow
                is_clean_lap = not self._pit_during_lap and not in_pits and not lap_had_fcy
                self._last_lap_was_clean = is_clean_lap
                self._last_lap_in_pit = self._pit_during_lap or in_pits
                self._last_lap_had_fcy = lap_had_fcy

                if self._fuel_lap_start is not None and fuel_liters >= 0.0:
                    fuel_used = round(self._fuel_lap_start - fuel_liters, 3)
                    self._fuel_lap_start = fuel_liters
                    self._fuel_lap_records.append(
                        {
                            "fuel_used_l": fuel_used if fuel_used > 0.0 else None,
                            "lap_time_s": last_lap_time if last_lap_time > 0.0 else None,
                            "is_valid": last_lap_time > 0.0,
                            "is_in_lap": self._last_lap_in_pit,
                            "is_out_lap": completed_laps == 1 and self._clean_laps_recorded == 0,
                            "is_fcy_sc": lap_had_fcy,
                        }
                    )
                    fstats = calculate_clean_fuel_consumption(self._fuel_lap_records, window=5)
                    if fstats["fuel_per_lap_liters"] is not None:
                        self._avg_fuel_per_lap_l = float(fstats["fuel_per_lap_liters"])
                        self._fuel_clean_laps_used = int(fstats["clean_laps_used"])

                if is_clean_lap and last_lap_time > 0.0:
                    self._clean_lap_times.append(last_lap_time)
                    if len(self._clean_lap_times) > 10:
                        self._clean_lap_times = self._clean_lap_times[-10:]
                    self._avg_lap_time_s = round(
                        sum(self._clean_lap_times) / len(self._clean_lap_times), 3
                    )

                if is_clean_lap:
                    any_valid_delta = False
                    for w in WHEEL_NAMES:
                        start_w = self._lap_start_wear[w]
                        end_w = curr_wear[w]
                        if (
                            start_w is not None
                            and end_w is not None
                            and start_w > 0.0
                            and end_w > 0.0
                        ):
                            delta = round(start_w - end_w, 4)
                            # Filtrar valores nulos, negativos o saltos irreales
                            if 0.0 < delta <= 40.0:
                                self._wear_deltas[w].append(delta)
                                any_valid_delta = True
                    if any_valid_delta:
                        self._clean_laps_recorded += 1

                self._last_lap = completed_laps
                self._pit_during_lap = in_pits
                self._fcy_during_lap = is_fcy_or_yellow
                self._lap_start_wear = dict(curr_wear)

            for w in WHEEL_NAMES:
                if curr_wear[w] is not None and curr_wear[w] > 0.0:
                    self._last_valid_wear[w] = curr_wear[w]
                    self._has_seen_positive_wear = True

            # Progreso de vuelta actual para estimación temprana en pista si aún no hubo vuelta limpia completa
            time_into_lap = float(player.mTimeIntoLap)
            est_lap_time = float(player.mEstimatedLapTime)
            lap_progress: float | None = None
            if not in_pits and est_lap_time > 10.0 and time_into_lap > 0.0:
                lap_progress = min(1.0, time_into_lap / est_lap_time)

            # Construir estado por rueda y estimaciones de vida útil restante
            wheels_state: dict[str, WheelState] = {}
            for w in WHEEL_NAMES:
                wear_pct, temp_c, is_flat, is_detached = raw_wheels[w]
                temp_status, overheating = classify_temperature(temp_c, compound)
                deltas = self._wear_deltas[w]
                avg_wear = round(sum(deltas) / len(deltas), 3) if deltas else None

                # Estimación preliminar durante la primera vuelta en pista (>= 25% de vuelta)
                if (
                    avg_wear is None
                    and lap_progress is not None
                    and lap_progress >= 0.25
                    and wear_pct is not None
                    and wear_pct > 0.0
                    and self._lap_start_wear[w] is not None
                ):
                    partial_delta = self._lap_start_wear[w] - wear_pct  # type: ignore[operator]
                    if 0.2 <= partial_delta <= 40.0:
                        avg_wear = round(partial_delta / lap_progress, 3)

                if (
                    wear_pct is not None
                    and wear_pct > 0.0
                    and avg_wear is not None
                    and avg_wear > 0.0
                ):
                    laps_rem = round(wear_pct / avg_wear, 1)
                else:
                    laps_rem = None

                wheels_state[w] = WheelState(
                    name=w,
                    wear_pct=wear_pct,
                    temp_c=temp_c,
                    temp_status=temp_status,
                    overheating=overheating,
                    avg_wear_per_lap=avg_wear,
                    laps_remaining=laps_rem,
                    flat=is_flat,
                    detached=is_detached,
                )

            # Identificar rueda más castigada (menor % de vida restante válida; ignora None/NaN/0.0 falso)
            allow_zero_critical = self._has_seen_positive_wear and (
                self._clean_laps_recorded > 0 or completed_laps > 0
            )
            valid_wheels = [
                ws
                for ws in wheels_state.values()
                if is_valid_wear_pct(ws.wear_pct, allow_zero=allow_zero_critical and ws.flat)
            ]
            if valid_wheels:
                crit = min(valid_wheels, key=lambda ws: ws.wear_pct)  # type: ignore[arg-type]
                critical_wheel = crit.name
                critical_wear_pct = crit.wear_pct
                avg_wear_pct = round(
                    sum(ws.wear_pct for ws in valid_wheels if ws.wear_pct is not None) / len(valid_wheels),
                    2,
                )
                if crit.laps_remaining is not None:
                    critical_laps_remaining = crit.laps_remaining
                else:
                    est_list = [
                        ws.laps_remaining
                        for ws in valid_wheels
                        if ws.laps_remaining is not None
                    ]
                    critical_laps_remaining = min(est_list) if est_list else None
            else:
                critical_wheel = None
                critical_wear_pct = None
                critical_laps_remaining = None
                avg_wear_pct = None

            snapshot = TelemetrySnapshot(
                timestamp=time.time(),
                connected=True,
                driver_name=driver,
                vehicle_name=vehicle,
                lap_number=completed_laps,
                in_pits=in_pits,
                last_lap_time=last_lap_time,
                gap_ahead=gap_ahead,
                fuel_liters=fuel_liters,
                compound=compound,
                wheels=wheels_state,
                critical_wheel=critical_wheel,
                critical_wear_pct=critical_wear_pct,
                critical_laps_remaining=critical_laps_remaining,
                clean_laps_recorded=self._clean_laps_recorded,
                track_name=track_name,
                fuel_capacity_liters=fuel_capacity_liters,
                last_s1_s=last_s1_s,
                last_s2_s=last_s2_s,
                last_s3_s=last_s3_s,
                avg_wear_pct=avg_wear_pct,
                stint_number=self._stint_number,
                last_lap_was_clean=self._last_lap_was_clean,
                last_lap_in_pit=self._last_lap_in_pit,
                rival_ahead_name=rivals["rival_ahead_name"],  # type: ignore[arg-type]
                gap_ahead_s=gap_ahead_s,  # type: ignore[arg-type]
                last_lap_ahead_s=rivals["last_lap_ahead_s"],  # type: ignore[arg-type]
                sector_delta_ahead=rivals["sector_delta_ahead"],  # type: ignore[arg-type]
                in_pits_ahead=bool(rivals["in_pits_ahead"]),
                gap_behind_s=rivals["gap_behind_s"],  # type: ignore[arg-type]
                session_type=session_type,
                best_lap_time=best_lap_time,
                session_time_remaining_s=session_time_remaining_s,
                session_laps_remaining=session_laps_remaining,
                avg_fuel_per_lap_l=self._avg_fuel_per_lap_l,
                fuel_clean_laps_used=self._fuel_clean_laps_used,
                avg_lap_time_s=self._avg_lap_time_s,
                player_id=player_id,
                vehicle_class=vehicle_class,
                has_telemetry=(telem is not None),
                track_temp_c=track_temp_c,
                air_temp_c=air_temp_c,
                session_end_et=session_end_et,
                max_laps=max_laps,
                is_fcy_or_yellow=is_fcy_or_yellow,
                last_lap_had_fcy=self._last_lap_had_fcy,
                last_lap_minisectors=self._last_lap_minisectors,
                worst_minisector_vs_rival=self._worst_minisector_vs_rival,
                live_minisectors=tuple(self._minisector_analyzer.build_live_records()),
                current_minisector_idx=self._minisector_analyzer.current_player_sector_idx,
                rain_intensity=rain_intensity,
                dark_cloud=dark_cloud,
                track_wetness=track_wetness,
                track_condition=track_condition,
                brake_temp_max_c=brake_temp_max_c,
                last_lap_coasting_pct=self._last_lap_coasting_pct,
                last_lap_full_throttle_pct=self._last_lap_full_throttle_pct,
                last_lap_max_brake_temp_c=self._last_lap_max_brake_temp_c,
            )
            self._latest = snapshot
            return snapshot
