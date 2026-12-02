import ctypes
import mmap
import time
import requests

API_URL = "http://127.0.0.1:8000"
LMU_MEM = "LMU_Data"
VEHICLES_OFFSET = 2192
VEHICLE_SIZE = 588


class rF2Vec3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class rF2VehicleScoring(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("mID", ctypes.c_int),
        ("mDriverName", ctypes.c_char * 32),
        ("mVehicleName", ctypes.c_char * 64),
        ("mTotalLaps", ctypes.c_short),
        ("mSector", ctypes.c_byte),
        ("mFinishStatus", ctypes.c_byte),
        ("mLapDist", ctypes.c_double),
        ("mPathLateral", ctypes.c_double),
        ("mTrackEdge", ctypes.c_double),
        ("mBestSector1", ctypes.c_double),
        ("mBestSector2", ctypes.c_double),
        ("mBestLapTime", ctypes.c_double),
        ("mLastSector1", ctypes.c_double),
        ("mLastSector2", ctypes.c_double),
        ("mLastLapTime", ctypes.c_double),
        ("mCurSector1", ctypes.c_double),
        ("mCurSector2", ctypes.c_double),
        ("mTimeBehindNext", ctypes.c_double),
        ("mLapsBehindNext", ctypes.c_int),
        ("mTimeBehindLeader", ctypes.c_double),
        ("mLapsBehindLeader", ctypes.c_int),
        ("mLapStartET", ctypes.c_double),
        ("mPos", rF2Vec3),
        ("mLocalVel", rF2Vec3),
        ("mLocalAccel", rF2Vec3),
        ("mOri", rF2Vec3 * 3),
        ("mLocalRot", rF2Vec3),
        ("mLocalRotAccel", rF2Vec3),
        ("mHeadlights", ctypes.c_ubyte),
        ("mPitState", ctypes.c_ubyte),
        ("mServerScored", ctypes.c_ubyte),
        ("mIndividualPhase", ctypes.c_ubyte),
        ("mQualification", ctypes.c_int),
        ("mTimeIntoLap", ctypes.c_double),
        ("mEstimatedLapTime", ctypes.c_double),
        ("mPathName", ctypes.c_char * 64),
        ("mControl", ctypes.c_byte),
        ("mInPits", ctypes.c_bool),
        ("mPlace", ctypes.c_ubyte),
        ("mVehicleClass", ctypes.c_char * 32),
        ("mTimeBehindNextLap", ctypes.c_double),
        ("mLapsBehindNextLap", ctypes.c_int),
        ("mTimeBehindLeaderLap", ctypes.c_double),
        ("mLapsBehindLeaderLap", ctypes.c_int),
        ("mNetFlags", ctypes.c_ubyte),
        ("mIsPlayer", ctypes.c_bool),
        ("mControl2", ctypes.c_byte),
        ("mExpansion", ctypes.c_ubyte * 18),
    ]


def get_player(raw: bytes):
    for idx in range(64):
        start = VEHICLES_OFFSET + idx * VEHICLE_SIZE
        if start + VEHICLE_SIZE > len(raw):
            break
        v = rF2VehicleScoring.from_buffer_copy(raw[start : start + VEHICLE_SIZE])
        if v.mIsPlayer or b"Klobuchar" in v.mDriverName:
            return v
    return None


def main():
    print("[LMU Direct] Conectando a LMU_Data...")
    requests.post(f"{API_URL}/reset")

    mm = mmap.mmap(-1, 65536, tagname=LMU_MEM, access=mmap.ACCESS_READ)
    current_stint = 1
    tyre_life = 0
    estimated_fuel = 95.0

    try:
        mm.seek(0)
        raw = mm.read(65536)
        player = get_player(raw)
        last_completed_laps = player.mTotalLaps if player else 0

        print(
            f"[LMU Direct] Sesión activa -> Piloto: {player.mDriverName.decode('utf-8', 'ignore') if player else 'N/A'} | "
            f"Auto: {player.mVehicleName.decode('utf-8', 'ignore') if player else 'N/A'} | "
            f"Vueltas base: {last_completed_laps}"
        )

        while True:
            mm.seek(0)
            raw = mm.read(65536)
            player = get_player(raw)

            if player is not None:
                completed_laps = player.mTotalLaps

                # Detectar inicio de una sesión nueva (vueltas vuelven a 0)
                if completed_laps < last_completed_laps:
                    print("\n[LMU Direct] Nueva sesión detectada -> Reseteando ingeniero...")
                    requests.post(f"{API_URL}/reset")
                    last_completed_laps = completed_laps
                    current_stint = 1
                    tyre_life = 0
                    estimated_fuel = 95.0

                # Detectar paso por boxes para reiniciar desgaste y sumar stint
                if player.mInPits and tyre_life > 1:
                    current_stint += 1
                    tyre_life = 0
                    estimated_fuel = 95.0

                # Detectar nueva vuelta completada
                if completed_laps > last_completed_laps and completed_laps > 0:
                    last_completed_laps = completed_laps
                    tyre_life += 1
                    lap_time = player.mLastLapTime

                    if lap_time > 0:
                        estimated_fuel = max(2.0, estimated_fuel - 2.65)

                        payload = {
                            "lap_number": completed_laps,
                            "total_laps": 50,
                            "lap_time_seconds": round(lap_time, 3),
                            "compound": "MEDIUM",
                            "tyre_life": tyre_life,
                            "stint": current_stint,
                            "track_temp": 25.0,
                            "air_temp": 20.0,
                            "fuel_remaining_kg": round(estimated_fuel, 2),
                        }

                        res = requests.post(f"{API_URL}/lap", json=payload).json()
                        strat = res.get("strategy", {})
                        detail = strat.get("reason") or strat.get("message") or strat.get("Action") or ""
                        print(
                            f"[Vuelta {completed_laps}] Tiempo: {lap_time:.3f}s | "
                            f"Stint {current_stint} ({tyre_life}v) | Fuel est.: {estimated_fuel:.1f}L | "
                            f"Ingeniero: {strat.get('Decision')} {f'-> {detail}' if detail else ''}"
                        )

            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[LMU Direct] Detenido.")
    finally:
        mm.close()


if __name__ == "__main__":
    main()