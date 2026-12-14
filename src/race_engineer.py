import ctypes
import mmap
import queue
import struct
import threading
import time
import psutil
import pyttsx3
import requests
import uvicorn

from src.api import app
from src.fuelcalculator import calculate_trimmed_lap_average

API_HOST = "127.0.0.1"
API_PORT = 8000
API_URL = f"http://{API_HOST}:{API_PORT}"
TRIM_EXTREME_LAPS = 1  # Elimina las N vueltas más rápidas y las N más lentas para el promedio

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
LMU_MEM_SIZE = 262144
VEHICLES_OFFSET = 2192
VEHICLE_SIZE = 588
FUEL_OFFSET = 128992  # double (8 bytes) con litros reales en tanque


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


def get_lmu_fuel(raw: bytes) -> float:
    if FUEL_OFFSET + 8 <= len(raw):
        val = struct.unpack_from("<d", raw, FUEL_OFFSET)[0]
        if 0.0 <= val <= 200.0:
            return round(val, 3)
    return 0.0


def run_lmu_session():
    speak("Le Mans Ultimate detectado. Esperando que cargues pista...")
    mm = None

    # Esperar a que LMU cree e inicialice LMU_Data en RAM
    while is_sim_still_running("Le Mans Ultimate.exe"):
        try:
            mm = mmap.mmap(-1, LMU_MEM_SIZE, tagname=LMU_MEM, access=mmap.ACCESS_READ)
            mm.seek(0)
            raw = mm.read(LMU_MEM_SIZE)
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
    raw = mm.read(LMU_MEM_SIZE)
    player = get_lmu_player(raw)

    driver = player.mDriverName.decode("utf-8", "ignore").strip() if player else "Piloto"
    current_car = player.mVehicleName.decode("utf-8", "ignore").strip() if player else ""
    last_completed_laps = player.mTotalLaps if player else 0
    current_stint = 1
    tyre_life = 0

    # Lectura inicial de combustible real
    real_fuel = get_lmu_fuel(raw)
    lap_start_fuel = real_fuel
    fuel_consumptions: list[float] = []

    # Variables para el cálculo automático de combustible tras 3 vueltas limpias
    clean_lap_times: list[float] = []
    fuel_plan_announced = False
    target_race_minutes = 45

    speak(f"Telemetría enlazada con {driver}. Tanque inicial {real_fuel:.1f} litros.")
    print(f"[LMU] Auto: {current_car or 'Auto'} | Tanque inicial: {real_fuel:.2f}L | Vueltas base: {last_completed_laps}")

    try:
        while is_sim_still_running("Le Mans Ultimate.exe"):
            mm.seek(0)
            raw = mm.read(LMU_MEM_SIZE)
            player = get_lmu_player(raw)

            if player is not None:
                completed_laps = player.mTotalLaps
                new_car = player.mVehicleName.decode("utf-8", "ignore").strip()
                real_fuel = get_lmu_fuel(raw)

                # Reinicio al empezar sesión nueva O al cambiar de auto en el menú
                if completed_laps < last_completed_laps or (new_car and new_car != current_car):
                    requests.post(f"{API_URL}/reset")
                    last_completed_laps = completed_laps
                    current_stint = 1
                    tyre_life = 0
                    lap_start_fuel = real_fuel
                    fuel_consumptions.clear()
                    clean_lap_times.clear()
                    fuel_plan_announced = False

                    if new_car and new_car != current_car:
                        current_car = new_car
                        print(f"[LMU] Cambio de auto detectado -> {current_car} | Tanque: {real_fuel:.1f}L")
                        speak(f"Auto cambiado a {current_car}. Tanque en {real_fuel:.1f} litros.")
                    else:
                        print(f"[LMU] Nueva sesión iniciada | Tanque: {real_fuel:.1f}L")
                        speak(f"Nueva sesión iniciada. Tanque en {real_fuel:.1f} litros.")

                # Detectar recarga real en boxes (si el combustible subió > 1.0L respecto al inicio de vuelta)
                if real_fuel > lap_start_fuel + 1.0:
                    current_stint += 1
                    tyre_life = 0
                    lap_start_fuel = real_fuel
                    print(f"[LMU] Recarga detectada -> Stint {current_stint} | Tanque: {real_fuel:.1f}L")
                    speak(f"Parada completada. Stint {current_stint}, tanque con {real_fuel:.1f} litros.")

                # Nueva vuelta completada
                if completed_laps > last_completed_laps and completed_laps > 0:
                    last_completed_laps = completed_laps
                    tyre_life += 1
                    lap_time = player.mLastLapTime
                    gap_ahead = player.mTimeBehindNext

                    # Calcular consumo real de esta vuelta
                    fuel_used_this_lap = round(lap_start_fuel - real_fuel, 3)
                    lap_start_fuel = real_fuel

                    # Registrar consumo válido (entre 0.2L y 15.0L para filtrar out-laps o combustible infinito)
                    if 0.2 <= fuel_used_this_lap <= 15.0:
                        fuel_consumptions.append(fuel_used_this_lap)

                    avg_fuel_per_lap = (
                        round(sum(fuel_consumptions) / len(fuel_consumptions), 3)
                        if fuel_consumptions
                        else 2.65
                    )

                    if lap_time > 0:
                        payload = {
                            "lap_number": completed_laps,
                            "total_laps": 50,
                            "lap_time_seconds": round(lap_time, 3),
                            "compound": "MEDIUM",
                            "tyre_life": tyre_life,
                            "stint": current_stint,
                            "track_temp": 25.0,
                            "air_temp": 20.0,
                            "fuel_remaining_kg": round(real_fuel, 2),
                            "trim_n": TRIM_EXTREME_LAPS,
                        }

                        res = requests.post(f"{API_URL}/lap", json=payload).json()
                        strat = res.get("strategy", {})
                        decision = strat.get("Decision", "STAY OUT")
                        pred_delta = strat.get("PredictedDelta_Plus3")
                        detail = f"Delta +3v: {pred_delta:+.3f}s" if pred_delta is not None else ""

                        laps_left_on_fuel = int(real_fuel // avg_fuel_per_lap) if avg_fuel_per_lap > 0 else 0

                        print(
                            f"[Vuelta {completed_laps}] {lap_time:.3f}s | Gap: {gap_ahead:.2f}s | "
                            f"Tanque: {real_fuel:.2f}L (-{fuel_used_this_lap:.2f}L, ~{laps_left_on_fuel}v rest.) | "
                            f"{decision}{f' | {detail}' if detail else ''}"
                        )

                        # Guardar vueltas limpias (descarta vueltas > 8% más lentas que la mejor)
                        if not clean_lap_times or lap_time <= min(clean_lap_times) * 1.08:
                            clean_lap_times.append(lap_time)

                        # Al juntar suficientes vueltas limpias, pedir y anunciar el plan de combustible
                        # usando promedio recortado (sin las N vueltas más rápidas ni las N más lentas)
                        min_laps_for_plan = max(3, 2 * TRIM_EXTREME_LAPS + 1)
                        if len(clean_lap_times) >= min_laps_for_plan and not fuel_plan_announced:
                            trimmed_stats = calculate_trimmed_lap_average(
                                clean_lap_times, trim_n=TRIM_EXTREME_LAPS
                            )
                            avg_pace = trimmed_stats["average_lap_time"]
                            plan = requests.get(
                                f"{API_URL}/fuel-plan",
                                params={
                                    "avg_lap_time": avg_pace,
                                    "fuel_per_lap": avg_fuel_per_lap,
                                    "race_minutes": target_race_minutes,
                                },
                            ).json()

                            if "error" not in plan:
                                fuel_plan_announced = True
                                q_fuel = plan["qualy_fuel_liters"]
                                r_fuel = plan["race_fuel_push_liters"]
                                r_laps = plan["safe_laps_with_margin"]
                                stops = plan["pit_stops_push"]
                                stops_txt = "sin paradas" if stops == 0 else f"con {stops} parada"

                                print(
                                    f"[Fuel Plan REAL] Consumo: {avg_fuel_per_lap:.2f}L/v | "
                                    f"Ritmo recortado (-{trimmed_stats['trimmed_each_side']}/+{trimmed_stats['trimmed_each_side']}): {avg_pace:.2f}s | "
                                    f"Qualy: {q_fuel}L | Carrera ({target_race_minutes}m / {r_laps}v): {r_fuel}L ({stops_txt})"
                                )
                                speak(
                                    f"Consumo real medido en {avg_fuel_per_lap:.2f} litros por vuelta. "
                                    f"Ritmo promedio recortado en {avg_pace:.1f} segundos. "
                                    f"Para Qualy cargá {q_fuel} litros. Para carrera de {target_race_minutes} minutos "
                                    f"necesitás {r_fuel} litros, {stops_txt}."
                                )

                        # Alerta crítica de combustible bajo (< 2 vueltas restantes)
                        if 0 < laps_left_on_fuel <= 2 and real_fuel > 0.1:
                            speak(f"Atención, combustible crítico: {real_fuel:.1f} litros, te quedan {laps_left_on_fuel} vueltas.")
                        elif "BOX" in decision.upper() or "PIT WINDOW" in decision.upper():
                            speak(f"Vuelta {completed_laps}. {decision}.")
                        elif 0.15 <= gap_ahead <= 1.5 and tyre_life >= 4:
                            speak(f"Estás a {gap_ahead:.1f} segundos del rival. Ventana de undercut posible.")
                        elif completed_laps % 3 == 0 and fuel_plan_announced:
                            speak(
                                f"Vuelta {completed_laps}, tiempo {lap_time:.1f} segundos. "
                                f"Quedan {real_fuel:.1f} litros, autonomía para {laps_left_on_fuel} vueltas."
                            )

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