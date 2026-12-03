import ctypes
import mmap
import queue
import threading
import time
import psutil
import pyttsx3
import requests
import uvicorn

from src.api import app

API_HOST = "127.0.0.1"
API_PORT = 8000
API_URL = f"http://{API_HOST}:{API_PORT}"

# Mapa de ejecutables soportados
SUPPORTED_SIMS = {
    "Le Mans Ultimate.exe": "LMU",
    "iRacingSim64DX11.exe": "IRACING",
    "acs.exe": "ASSETTO_CORSA",
}

# --- 1. MOTOR DE VOZ ASÍNCRONO ---
voice_queue = queue.Queue()


def voice_worker():
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    voices = engine.getProperty("voices")
    if isinstance(voices, list):
        for voice in voices:
            name = getattr(voice, "name", "").lower()
            vid = getattr(voice, "id", "").lower()
            if any(tag in name or tag in vid for tag in ("spanish", "es-", "sabina", "helena")):
                engine.setProperty("voice", voice.id)
                break

    while True:
        msg = voice_queue.get()
        if msg is None:
            break
        try:
            engine.say(msg)
            engine.runAndWait()
        except Exception as e:
            print(f"[Radio Error] {e}")
        finally:
            voice_queue.task_done()


def speak(text: str):
    print(f"[Radio Ingeniero] 🎙️  {text}")
    voice_queue.put(text)


# --- 2. SERVIDOR FASTAPI EMBEBIDO ---
def start_api_server():
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="warning")


# --- 3. DETECTOR DE PROCESOS DE SIMULADORES ---
def detect_running_sim() -> str | None:
    """Escanea los procesos activos en Windows y devuelve el simulador abierto."""
    for proc in psutil.process_iter(["name"]):
        try:
            proc_name = proc.info.get("name")
            if proc_name in SUPPORTED_SIMS:
                return SUPPORTED_SIMS[proc_name]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def is_sim_still_running(target_exe: str) -> bool:
    for proc in psutil.process_iter(["name"]):
        try:
            if proc.info.get("name") == target_exe:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


# --- 4. ESTRUCTURAS Y LECTOR DE LE MANS ULTIMATE ---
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


def get_lmu_player(raw: bytes):
    for idx in range(64):
        start = VEHICLES_OFFSET + idx * VEHICLE_SIZE
        if start + VEHICLE_SIZE > len(raw):
            break
        v = rF2VehicleScoring.from_buffer_copy(raw[start : start + VEHICLE_SIZE])
        if v.mIsPlayer or b"Klobuchar" in v.mDriverName:
            return v
    return None


def run_lmu_session():
    speak("Le Mans Ultimate detectado. Esperando que cargues pista...")
    mm = None

    # Esperar a que LMU cree e inicialice LMU_Data en RAM
    while is_sim_still_running("Le Mans Ultimate.exe"):
        try:
            mm = mmap.mmap(-1, 65536, tagname=LMU_MEM, access=mmap.ACCESS_READ)
            mm.seek(0)
            raw = mm.read(65536)
            if get_lmu_player(raw) is not None:
                break
            mm.close()
            mm = None
        except Exception:
            pass
        time.sleep(1.0)

    if mm is None:
        print("[LMU] El juego se cerró antes de entrar a pista.")
        return

    requests.post(f"{API_URL}/reset")
    mm.seek(0)
    raw = mm.read(65536)
    player = get_lmu_player(raw)

    driver = player.mDriverName.decode("utf-8", "ignore") if player else "Piloto"
    car = player.mVehicleName.decode("utf-8", "ignore") if player else "Auto"
    last_completed_laps = player.mTotalLaps if player else 0
    current_stint = 1
    tyre_life = 0
    estimated_fuel = 95.0

    speak(f"Telemetría enlazada con {driver}. Ingeniero listo.")
    print(f"[LMU] Auto: {car} | Vueltas base: {last_completed_laps}")

    try:
        while is_sim_still_running("Le Mans Ultimate.exe"):
            mm.seek(0)
            raw = mm.read(65536)
            player = get_lmu_player(raw)

            if player is not None:
                completed_laps = player.mTotalLaps

                if completed_laps < last_completed_laps:
                    requests.post(f"{API_URL}/reset")
                    last_completed_laps = completed_laps
                    current_stint = 1
                    tyre_life = 0
                    estimated_fuel = 95.0
                    speak("Nueva sesión iniciada. Telemetría reiniciada.")

                if player.mInPits and tyre_life > 1:
                    current_stint += 1
                    tyre_life = 0
                    estimated_fuel = 95.0
                    speak(f"Parada completada. Iniciando stint {current_stint}.")

                if completed_laps > last_completed_laps and completed_laps > 0:
                    last_completed_laps = completed_laps
                    tyre_life += 1
                    lap_time = player.mLastLapTime
                    gap_ahead = player.mTimeBehindNext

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
                        decision = strat.get("Decision", "STAY OUT")
                        detail = strat.get("reason") or strat.get("message") or ""

                        print(
                            f"[Vuelta {completed_laps}] {lap_time:.3f}s | Gap adelante: {gap_ahead:.2f}s | "
                            f"Fuel: {estimated_fuel:.1f}L | {decision} -> {detail}"
                        )

                        # Radio inteligente: solo canta undercut si realmente hay un auto adelante (entre 0.15s y 1.5s)
                        if "BOX" in decision.upper() or "PIT WINDOW" in decision.upper():
                            speak(f"Vuelta {completed_laps}. Ventana de parada abierta. {detail}")
                        elif 0.15 <= gap_ahead <= 1.5 and tyre_life >= 4:
                            speak(f"Estás a {gap_ahead:.1f} segundos del rival. Ventana de undercut posible.")
                        elif completed_laps % 3 == 0:
                            speak(f"Vuelta {completed_laps}, tiempo {lap_time:.1f} segundos. Ritmo estable.")

            time.sleep(0.25)

        print("[LMU] Le Mans Ultimate cerrado. Volviendo a modo radar...")
        speak("Simulador cerrado. En espera.")
    finally:
        mm.close()


# --- 5. ORQUESTADOR PRINCIPAL ---
def main():
    print("====================================================")
    print("  RACE ENGINEER AI - RADAR DE SIMULADORES ACTIVO")
    print("====================================================")

    threading.Thread(target=voice_worker, daemon=True).start()
    threading.Thread(target=start_api_server, daemon=True).start()
    time.sleep(1.5)

    speak("Sistema de ingeniería listo. Esperando que inicies un simulador.")

    try:
        while True:
            sim = detect_running_sim()
            if sim == "LMU":
                run_lmu_session()
            elif sim in ("IRACING", "ASSETTO_CORSA"):
                speak(f"{sim} detectado. Módulo en desarrollo.")
                while detect_running_sim() == sim:
                    time.sleep(3.0)
            time.sleep(2.0)
    except KeyboardInterrupt:
        print("\n[Race Engineer] Apagando sistema...")
        voice_queue.put(None)


if __name__ == "__main__":
    main()