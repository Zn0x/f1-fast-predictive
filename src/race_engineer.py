from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import itertools
import queue
import threading
import time
from typing import Any

import psutil
import pyttsx3
import requests
import uvicorn

from src.api import app
from src.fuelcalculator import calculate_clean_fuel_consumption, calculate_trimmed_lap_average
from src.tactical_advisor import TacticalVoiceAdvisor
from src.tire_monitor import (
    WHEEL_LABELS_ES,
    WHEEL_NAMES,
    TelemetrySnapshot,
    TireMonitor,
    is_valid_wear_pct,
)

API_HOST = "127.0.0.1"
API_PORT = 8000
API_URL = f"http://{API_HOST}:{API_PORT}"
TRIM_EXTREME_LAPS = 1  # Elimina las N vueltas más rápidas y las N más lentas para el promedio

# Umbrales y cooldown para avisos de neumáticos por radio
TIRE_CRITICAL_WEAR_PCT = 40.0
TIRE_ALERT_COOLDOWN_SECONDS = 60.0
TIRE_SUMMARY_EVERY_N_CLEAN_LAPS = 3

# Prioridades de radio (menor número = mayor prioridad)
VOICE_PRIORITY_CRITICAL = 0
VOICE_PRIORITY_NORMAL = 1
VOICE_PRIORITY_LOW = 2

# Mapa de ejecutables soportados
SUPPORTED_SIMS = {
    "Le Mans Ultimate.exe": "LMU",
    "iRacingSim64DX11.exe": "IRACING",
    "acs.exe": "ASSETTO_CORSA",
}


# --- 1. MOTOR DE VOZ ASÍNCRONO CON PRIORIDAD Y TTL ---
@dataclass(order=True)
class VoiceMessage:
    priority: int
    seq: int
    text: str | None = field(compare=False)
    created_at: float = field(compare=False)
    ttl_seconds: float = field(compare=False, default=15.0)


class PriorityVoiceQueue:
    """Cola acotada con prioridad y vencimiento (TTL) para evitar radio atrasada."""

    def __init__(self, maxsize: int = 8) -> None:
        self._q: queue.PriorityQueue[VoiceMessage] = queue.PriorityQueue(maxsize=maxsize)
        self._counter = itertools.count()

    def put(
        self,
        text: str | None,
        *,
        priority: int = VOICE_PRIORITY_NORMAL,
        ttl_seconds: float = 15.0,
        now: float | None = None,
    ) -> bool:
        ts = time.monotonic() if now is None else now
        msg = VoiceMessage(
            priority=priority,
            seq=next(self._counter),
            text=text,
            created_at=ts,
            ttl_seconds=ttl_seconds,
        )
        try:
            self._q.put_nowait(msg)
            return True
        except queue.Full:
            # Si la cola está llena y llega un mensaje crítico (o shutdown), descartar uno viejo
            if text is None or priority == VOICE_PRIORITY_CRITICAL:
                try:
                    self._q.get_nowait()
                    self._q.task_done()
                except queue.Empty:
                    pass
                try:
                    self._q.put_nowait(msg)
                    return True
                except queue.Full:
                    return False
            return False

    def get_next_valid(self, now: float | None = None) -> str | None:
        """Obtiene el siguiente mensaje no vencido; devuelve None si es señal de cierre."""
        while True:
            msg = self._q.get()
            self._q.task_done()
            if msg.text is None:
                return None
            ts = time.monotonic() if now is None else now
            if msg.ttl_seconds > 0 and (ts - msg.created_at) > msg.ttl_seconds:
                continue
            return msg.text


voice_queue = PriorityVoiceQueue(maxsize=8)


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
        msg = voice_queue.get_next_valid()
        if msg is None:
            break
        try:
            engine.say(msg)
            engine.runAndWait()
        except Exception as e:
            print(f"[Radio Error] {e}")


def speak(
    text: str,
    *,
    priority: int = VOICE_PRIORITY_NORMAL,
    ttl_seconds: float = 15.0,
):
    print(f"[Radio Ingeniero] 🎙️  {text}")
    voice_queue.put(text, priority=priority, ttl_seconds=ttl_seconds)


# --- 2. SERVIDOR FASTAPI EMBEBIDO + HEALTHCHECK ---
def start_api_server():
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="warning")


def wait_for_api_health(
    session: requests.Session,
    api_url: str = API_URL,
    timeout_seconds: float = 15.0,
    poll_interval: float = 0.3,
) -> bool:
    """Espera activamente a que /health responda 200 OK en vez de usar sleep ciego."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            resp = session.get(f"{api_url}/health", timeout=1.5)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(poll_interval)
    return False


def _safe_post(
    session: requests.Session,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    try:
        resp = session.post(url, json=json_body, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"[API Warning] POST {url} falló: {exc}")
        return None


def _safe_get(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    try:
        resp = session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"[API Warning] GET {url} falló: {exc}")
        return None


# --- 3. DETECTOR DE PROCESOS DE SIMULADORES (SIN ESCANEAR 4 VECES/SEG) ---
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


class SimProcessWatcher:
    """Cachea el PID del simulador y verifica cada N segundos en vez de listar todos los procesos a 4 Hz."""

    def __init__(self, target_exe: str, check_interval_s: float = 3.0) -> None:
        self.target_exe = target_exe
        self.check_interval_s = check_interval_s
        self._proc: psutil.Process | None = None
        self._last_check: float = 0.0
        self._last_result: bool = True

    def _find_process(self) -> psutil.Process | None:
        for proc in psutil.process_iter(["name"]):
            try:
                if proc.info.get("name") == self.target_exe:
                    return proc
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return None

    def is_running(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if self._last_check > 0.0 and (ts - self._last_check) < self.check_interval_s:
            return self._last_result

        self._last_check = ts
        if self._proc is not None:
            try:
                if self._proc.is_running() and self._proc.status() != psutil.STATUS_ZOMBIE:
                    self._last_result = True
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self._proc = None

        self._proc = self._find_process()
        self._last_result = self._proc is not None
        return self._last_result


# --- 4. ASESOR DE RADIO PARA NEUMÁTICOS (SIN SPAM) ---
class TireVoiceAdvisor:
    """Gestiona resúmenes periódicos cada 3 vueltas limpias y alertas críticas con cooldown."""

    def __init__(
        self,
        critical_wear_pct: float = TIRE_CRITICAL_WEAR_PCT,
        cooldown_seconds: float = TIRE_ALERT_COOLDOWN_SECONDS,
        summary_interval_laps: int = TIRE_SUMMARY_EVERY_N_CLEAN_LAPS,
    ):
        self.critical_wear_pct = critical_wear_pct
        self.cooldown_seconds = cooldown_seconds
        self.summary_interval_laps = summary_interval_laps
        self._last_alert_by_wheel: dict[str, float] = {}
        self._last_summary_clean_lap: int = 0

    def reset(self) -> None:
        self._last_alert_by_wheel.clear()
        self._last_summary_clean_lap = 0

    def check_critical_alerts(
        self, snap: TelemetrySnapshot, now: float | None = None
    ) -> list[str]:
        """Genera alertas inmediatas (< 40% vida o sobrecalentamiento) con 60s de cooldown por rueda."""
        if not snap.connected or snap.in_pits:
            return []

        ts = time.monotonic() if now is None else now
        messages: list[str] = []

        for w_name in WHEEL_NAMES:
            ws = snap.wheels.get(w_name)
            if ws is None:
                continue

            # Proteger contra None, NaN o 0.0% falso cuando aún no hubo vuelta válida / pinchadura real
            allow_zero_alert = bool(
                ws.flat and (snap.clean_laps_recorded > 0 or snap.lap_number > 0)
            )
            valid_wear = is_valid_wear_pct(ws.wear_pct, allow_zero=allow_zero_alert)
            low_wear = valid_wear and ws.wear_pct is not None and ws.wear_pct < self.critical_wear_pct
            overheat = ws.overheating

            if not (low_wear or overheat):
                continue

            last_ts = self._last_alert_by_wheel.get(w_name)
            if last_ts is not None and (ts - last_ts) < self.cooldown_seconds:
                continue

            self._last_alert_by_wheel[w_name] = ts
            label = WHEEL_LABELS_ES.get(w_name, w_name)

            if low_wear and overheat:
                temp_str = f"{ws.temp_c:.0f} grados" if ws.temp_c is not None else "temperatura crítica"
                msg = (
                    f"Atención, goma {label} crítica al {ws.wear_pct:.0f} por ciento "
                    f"y sobrecalentada a {temp_str}."
                )
            elif low_wear:
                rem_part = (
                    f" Quedan unas {ws.laps_remaining:.0f} vueltas."
                    if ws.laps_remaining is not None
                    else ""
                )
                msg = (
                    f"Atención, goma {label} por debajo del {self.critical_wear_pct:.0f} por ciento, "
                    f"está al {ws.wear_pct:.0f} por ciento.{rem_part}"
                )
            else:
                temp_str = f"{ws.temp_c:.0f} grados" if ws.temp_c is not None else "temperatura muy alta"
                msg = f"Atención, goma {label} sobrecalentada a {temp_str}."

            messages.append(msg)

        return messages

    def build_periodic_summary(self, snap: TelemetrySnapshot) -> str | None:
        """Cada N vueltas limpias al cruzar meta, arma un resumen breve de la goma más castigada."""
        clean_laps = snap.clean_laps_recorded
        if (
            clean_laps <= 0
            or clean_laps % self.summary_interval_laps != 0
            or clean_laps == self._last_summary_clean_lap
        ):
            return None

        if snap.critical_wheel is None:
            return None

        ws = snap.wheels.get(snap.critical_wheel)
        if ws is None or ws.wear_pct is None:
            return None

        self._last_summary_clean_lap = clean_laps
        label = WHEEL_LABELS_ES.get(ws.name, ws.name)
        temp_desc = (
            f"temperatura {ws.temp_status}"
            if ws.temp_status != "desconocida"
            else "sin lectura térmica"
        )
        if snap.critical_laps_remaining is not None:
            rem_desc = f", te quedan unas {snap.critical_laps_remaining:.0f} vueltas de goma"
        else:
            rem_desc = ""

        return (
            f"Estado de neumáticos: la más desgastada es la {label} al {ws.wear_pct:.0f} por ciento, "
            f"{temp_desc}{rem_desc}."
        )


# --- 5. SESIÓN EN VIVO DE LE MANS ULTIMATE (LECTOR UNIFICADO) ---
def run_lmu_session(
    tire_monitor: TireMonitor,
    stop_event: threading.Event,
    forced_mode: str = "AUTO",
):
    speak("Le Mans Ultimate detectado. Esperando que cargues pista...")
    watcher = SimProcessWatcher("Le Mans Ultimate.exe", check_interval_s=3.0)

    # Esperar a que LMU cree e inicialice LMU_Data en RAM
    while not stop_event.is_set() and watcher.is_running():
        if tire_monitor.connect():
            break
        time.sleep(1.0)

    if not tire_monitor.is_connected or stop_event.is_set():
        print("[LMU] El juego se cerró antes de entrar a pista.")
        return

    http = requests.Session()
    tire_monitor.reset_session()
    tire_advisor = TireVoiceAdvisor()
    tactical_advisor = TacticalVoiceAdvisor()

    snap = tire_monitor.poll()
    driver = snap.driver_name if snap else "Piloto"
    current_car = snap.vehicle_name if snap else "Unknown"
    current_track = snap.track_name if snap else "Unknown"
    last_completed_laps = snap.lap_number if snap else 0
    current_stint = 1
    last_monitor_stint = snap.stint_number if snap else 1
    tyre_life = 0

    _safe_post(
        http,
        f"{API_URL}/reset",
        json_body={
            "sim": "LMU",
            "track_name": current_track,
            "car_name": current_car or "Unknown",
            "compound": snap.compound if snap else "Medium",
            "track_temp": 25.0,
        },
        timeout=2.0,
    )

    # Lectura inicial de combustible real
    real_fuel = snap.fuel_liters if snap else 0.0
    lap_start_fuel = real_fuel
    fuel_lap_records: list[dict[str, Any]] = []

    # Variables para el cálculo automático de combustible tras 3 vueltas limpias
    clean_lap_times: list[float] = []
    fuel_plan_announced = False
    last_announced_fuel_rate: float | None = None
    target_race_minutes = 45
    last_strategy_decision = ""
    recommend_fuel_save_stop = False
    last_session_type = (
        forced_mode
        if forced_mode != "AUTO"
        else (snap.session_type if snap and snap.session_type != "UNKNOWN" else "UNKNOWN")
    )

    compound_init = snap.compound if snap else "Unknown"
    tank_cap = snap.fuel_capacity_liters if snap else 100.0
    speak(f"Telemetría enlazada con {driver}. Tanque inicial {real_fuel:.1f} litros.")
    print(
        f"[LMU] Pista: {current_track} | Auto: {current_car or 'Auto'} | Compuesto: {compound_init} | "
        f"Tanque inicial: {real_fuel:.2f}L / {tank_cap:.0f}L | Vueltas base: {last_completed_laps}"
    )

    try:
        while not stop_event.is_set() and watcher.is_running():
            snap = tire_monitor.poll()

            if snap is not None:
                completed_laps = snap.lap_number
                new_car = snap.vehicle_name
                new_track = snap.track_name
                real_fuel = snap.fuel_liters
                active_mode = (
                    forced_mode
                    if forced_mode != "AUTO"
                    else (snap.session_type if snap.session_type != "UNKNOWN" else "RACE")
                )
                if snap.session_type != "UNKNOWN" and snap.session_type != last_session_type:
                    last_session_type = snap.session_type
                    print(f"[LMU] Sesión detectada automáticamente: {snap.session_type}")
                    if forced_mode == "AUTO":
                        speak(f"Sesión detectada: {snap.session_type}.", priority=VOICE_PRIORITY_LOW)

                # Reinicio al empezar sesión nueva O al cambiar de auto en el menú
                if completed_laps < last_completed_laps or (new_car and new_car != current_car):
                    tire_monitor.reset_session()
                    tire_advisor.reset()
                    tactical_advisor.reset()
                    last_strategy_decision = ""
                    recommend_fuel_save_stop = False
                    current_track = new_track or current_track
                    if new_car:
                        current_car = new_car
                    _safe_post(
                        http,
                        f"{API_URL}/reset",
                        json_body={
                            "sim": "LMU",
                            "track_name": current_track,
                            "car_name": current_car or "Unknown",
                            "compound": snap.compound,
                            "track_temp": 25.0,
                        },
                        timeout=2.0,
                    )
                    last_completed_laps = completed_laps
                    current_stint = 1
                    last_monitor_stint = 1
                    tyre_life = 0
                    lap_start_fuel = real_fuel
                    fuel_lap_records.clear()
                    clean_lap_times.clear()
                    fuel_plan_announced = False
                    last_announced_fuel_rate = None

                    if new_car and new_car == current_car and completed_laps >= last_completed_laps:
                        print(f"[LMU] Cambio de auto detectado -> {current_car} | Tanque: {real_fuel:.1f}L")
                        speak(f"Auto cambiado a {current_car}. Tanque en {real_fuel:.1f} litros.")
                    else:
                        print(f"[LMU] Nueva sesión iniciada | Tanque: {real_fuel:.1f}L")
                        speak(f"Nueva sesión iniciada. Tanque en {real_fuel:.1f} litros.")

                # Inicializar combustible base si la primera lectura llegó en 0.0L
                if lap_start_fuel <= 0.0 and real_fuel > 0.0:
                    lap_start_fuel = real_fuel
                # Detectar recarga real en boxes (> 1.0L) O cambio solo de neumáticos detectado por TireMonitor
                elif (lap_start_fuel > 0.0 and real_fuel > lap_start_fuel + 1.0) or (
                    snap.stint_number > last_monitor_stint
                ):
                    current_stint += 1
                    last_monitor_stint = max(last_monitor_stint, snap.stint_number)
                    tyre_life = 0
                    lap_start_fuel = real_fuel
                    tire_advisor.reset()
                    print(f"[LMU] Parada detectada -> Stint {current_stint} | Tanque: {real_fuel:.1f}L")
                    speak(
                        f"Parada completada. Stint {current_stint}, tanque con {real_fuel:.1f} litros.",
                        priority=VOICE_PRIORITY_NORMAL,
                    )

                # Alertas críticas inmediatas de neumáticos (< 40% vida o sobrecalentamiento, cooldown 60s/rueda)
                for alert_msg in tire_advisor.check_critical_alerts(snap):
                    speak(alert_msg, priority=VOICE_PRIORITY_CRITICAL, ttl_seconds=12.0)

                # Eventos tácticos instantáneos (solo en carrera: ej. rival de adelante entra a boxes)
                if active_mode == "RACE":
                    for t_call in tactical_advisor.check_live_events(
                        snap,
                        tyre_life=tyre_life,
                        strategy_decision=last_strategy_decision,
                    ):
                        speak(t_call.message, priority=t_call.priority, ttl_seconds=t_call.ttl_seconds)

                # Nueva vuelta completada
                if completed_laps > last_completed_laps and completed_laps > 0:
                    last_completed_laps = completed_laps
                    tyre_life += 1
                    lap_time = snap.last_lap_time
                    gap_ahead = snap.gap_ahead if snap.gap_ahead >= 0 else None

                    # Calcular consumo real de esta vuelta
                    fuel_used_this_lap = round(lap_start_fuel - real_fuel, 3)
                    lap_start_fuel = real_fuel

                    is_pit_lap = snap.last_lap_in_pit or snap.in_pits
                    fuel_lap_records.append(
                        {
                            "fuel_used_l": fuel_used_this_lap if fuel_used_this_lap > 0 else None,
                            "lap_time_s": lap_time if lap_time > 0 else None,
                            "is_valid": lap_time > 0,
                            "is_in_lap": is_pit_lap,
                            "is_out_lap": tyre_life == 1,
                            "is_fcy_sc": False,
                        }
                    )
                    fuel_stats = calculate_clean_fuel_consumption(fuel_lap_records, window=5)
                    avg_fuel_per_lap = fuel_stats["fuel_per_lap_liters"] or 2.65

                    if lap_time > 0:
                        api_compound = (
                            snap.compound.upper()
                            if snap.compound.upper() in ("SOFT", "MEDIUM", "HARD")
                            else "MEDIUM"
                        )
                        fl_ws = snap.wheels.get("FL")
                        fr_ws = snap.wheels.get("FR")
                        rl_ws = snap.wheels.get("RL")
                        rr_ws = snap.wheels.get("RR")
                        payload: dict[str, Any] = {
                            "lap_number": completed_laps,
                            "total_laps": 50,
                            "lap_time_seconds": round(lap_time, 3),
                            "compound": api_compound,
                            "tyre_life": tyre_life,
                            "stint": current_stint,
                            "track_temp": 25.0,
                            "air_temp": 20.0,
                            "fuel_remaining_liters": round(real_fuel, 2),
                            "fuel_used_liters": fuel_used_this_lap if fuel_used_this_lap > 0 else None,
                            "trim_n": TRIM_EXTREME_LAPS,
                            "sim": "LMU",
                            "track_name": snap.track_name or current_track,
                            "car_name": snap.vehicle_name or current_car or "Unknown",
                            "s1_seconds": snap.last_s1_s,
                            "s2_seconds": snap.last_s2_s,
                            "s3_seconds": snap.last_s3_s,
                            "tyre_wear_avg": snap.avg_wear_pct,
                            "fl_wear_pct": fl_ws.wear_pct if fl_ws else None,
                            "fr_wear_pct": fr_ws.wear_pct if fr_ws else None,
                            "rl_wear_pct": rl_ws.wear_pct if rl_ws else None,
                            "rr_wear_pct": rr_ws.wear_pct if rr_ws else None,
                            "fl_temp_c": fl_ws.temp_c if fl_ws else None,
                            "fr_temp_c": fr_ws.temp_c if fr_ws else None,
                            "rl_temp_c": rl_ws.temp_c if rl_ws else None,
                            "rr_temp_c": rr_ws.temp_c if rr_ws else None,
                            "wear_laps_remaining": snap.critical_laps_remaining,
                            "gap_ahead": gap_ahead,
                            "gap_behind": snap.gap_behind_s,
                            "is_valid": True,
                            "is_in_lap": is_pit_lap,
                            "is_out_lap": tyre_life == 1,
                            "is_fcy_sc": False,
                        }

                        res = _safe_post(http, f"{API_URL}/lap", json_body=payload, timeout=3.0)
                        if res is None:
                            continue

                        strat = res.get("strategy", {})
                        decision = strat.get("Decision", "STAY OUT")
                        last_strategy_decision = decision
                        pred_delta = strat.get("PredictedDelta_Plus3")
                        undercut = strat.get("Undercut", {})
                        sd = res.get("sector_deltas", {})
                        detail = f"Delta +3v: {pred_delta:+.3f}s" if pred_delta is not None else ""

                        laps_left_on_fuel = int(real_fuel // avg_fuel_per_lap) if avg_fuel_per_lap > 0 else 0
                        crit_txt = ""
                        if snap.critical_wheel and snap.critical_wear_pct is not None:
                            rem_txt = (
                                f" ~{snap.critical_laps_remaining:.1f}v"
                                if snap.critical_laps_remaining is not None
                                else ""
                            )
                            crit_txt = f" | Goma {snap.critical_wheel}: {snap.critical_wear_pct:.0f}%{rem_txt}"

                        sec_txt = ""
                        if sd.get("worst_sector") and sd.get("worst_sector_loss_s") is not None:
                            sec_txt = f" | Peor {sd['worst_sector']}: {sd['worst_sector_loss_s']:+.3f}s"

                        print(
                            f"[Vuelta {completed_laps}] {lap_time:.3f}s | Gap: {snap.gap_ahead:.2f}s | "
                            f"Tanque: {real_fuel:.2f}L (-{fuel_used_this_lap:.2f}L, prom5:{avg_fuel_per_lap:.2f}L, ~{laps_left_on_fuel}v rest.){crit_txt}{sec_txt} | "
                            f"{decision}{f' | {detail}' if detail else ''}"
                        )

                        # Guardar vueltas limpias (descarta pit-laps y vueltas > 8% más lentas que la mejor)
                        if not is_pit_lap and (not clean_lap_times or lap_time <= min(clean_lap_times) * 1.08):
                            clean_lap_times.append(lap_time)

                        # Calcular y anunciar plan de combustible (o recalcular si el consumo varió > 10%)
                        min_laps_for_plan = max(3, 2 * TRIM_EXTREME_LAPS + 1)
                        consumption_shifted = (
                            last_announced_fuel_rate is not None
                            and abs(avg_fuel_per_lap - last_announced_fuel_rate) / last_announced_fuel_rate > 0.10
                        )
                        if len(clean_lap_times) >= min_laps_for_plan and (
                            not fuel_plan_announced or consumption_shifted
                        ):
                            trimmed_stats = calculate_trimmed_lap_average(
                                clean_lap_times, trim_n=TRIM_EXTREME_LAPS
                            )
                            avg_pace = trimmed_stats["average_lap_time"]
                            plan = _safe_get(
                                http,
                                f"{API_URL}/fuel-plan",
                                params={
                                    "avg_lap_time": avg_pace,
                                    "fuel_per_lap": avg_fuel_per_lap,
                                    "race_minutes": target_race_minutes,
                                    "tank_capacity": snap.fuel_capacity_liters,
                                },
                                timeout=3.0,
                            )

                            if plan and "error" not in plan:
                                fuel_plan_announced = True
                                last_announced_fuel_rate = avg_fuel_per_lap
                                recommend_fuel_save_stop = bool(plan.get("recommend_fuel_save", False))
                                q_fuel = plan["qualy_fuel_liters"]
                                r_fuel = plan["race_fuel_push_liters"]
                                r_laps = plan["safe_laps_with_margin"]
                                stops = plan["pit_stops_push"]
                                stops_txt = "sin paradas" if stops == 0 else f"con {stops} parada"

                                print(
                                    f"[Fuel Plan REAL] Consumo limpio (5v): {avg_fuel_per_lap:.2f}L/v | "
                                    f"Tanque: {snap.fuel_capacity_liters:.0f}L | "
                                    f"Ritmo recortado: {avg_pace:.2f}s | "
                                    f"Qualy: {q_fuel}L | Carrera ({target_race_minutes}m / {r_laps}v): {r_fuel}L ({stops_txt})"
                                )
                                speak(
                                    f"Consumo real medido en {avg_fuel_per_lap:.2f} litros por vuelta. "
                                    f"Ritmo promedio recortado en {avg_pace:.1f} segundos. "
                                    f"Para Qualy cargá {q_fuel} litros. Para carrera de {target_race_minutes} minutos "
                                    f"necesitás {r_fuel} litros, {stops_txt}.",
                                    priority=VOICE_PRIORITY_NORMAL,
                                )

                        # Evaluación táctica y de electrónica por vuelta (rival adelante, aire sucio, fuel en carrera)
                        if active_mode == "RACE":
                            fuel_margin_est = float(laps_left_on_fuel) if real_fuel > 0.1 else None
                            for t_call in tactical_advisor.evaluate_lap(
                                snap,
                                tyre_life=tyre_life,
                                fuel_margin_laps=fuel_margin_est,
                                can_save_a_stop=recommend_fuel_save_stop,
                            ):
                                speak(t_call.message, priority=t_call.priority, ttl_seconds=t_call.ttl_seconds)

                        # Resumen periódico de neumáticos cada 3 vueltas limpias al cruzar meta
                        tire_summary = tire_advisor.build_periodic_summary(snap)
                        if tire_summary:
                            speak(tire_summary, priority=VOICE_PRIORITY_LOW, ttl_seconds=10.0)

                        # Alertas estratégicas priorizadas
                        if 0 < laps_left_on_fuel <= 2 and real_fuel > 0.1:
                            speak(
                                f"Atención, combustible crítico: {real_fuel:.1f} litros, te quedan {laps_left_on_fuel} vueltas.",
                                priority=VOICE_PRIORITY_CRITICAL,
                                ttl_seconds=12.0,
                            )
                        elif "BOX" in decision.upper():
                            speak(
                                f"Vuelta {completed_laps}. {decision}.",
                                priority=VOICE_PRIORITY_CRITICAL,
                                ttl_seconds=12.0,
                            )
                        elif "PIT WINDOW" in decision.upper():
                            speak(
                                f"Vuelta {completed_laps}. {decision}.",
                                priority=VOICE_PRIORITY_NORMAL,
                                ttl_seconds=12.0,
                            )
                        elif undercut.get("viable"):
                            speak(
                                f"Rival a {snap.gap_ahead:.1f} segundos. {undercut.get('reason', 'Ventana de undercut abierta')}.",
                                priority=VOICE_PRIORITY_NORMAL,
                                ttl_seconds=10.0,
                            )
                        elif completed_laps % 3 == 0 and fuel_plan_announced:
                            speak(
                                f"Vuelta {completed_laps}, tiempo {lap_time:.1f} segundos. "
                                f"Quedan {real_fuel:.1f} litros, autonomía para {laps_left_on_fuel} vueltas.",
                                priority=VOICE_PRIORITY_LOW,
                                ttl_seconds=10.0,
                            )

            time.sleep(0.25)

        if not stop_event.is_set():
            print("[LMU] Le Mans Ultimate cerrado. Volviendo a modo radar...")
            speak("Simulador cerrado. En espera.", priority=VOICE_PRIORITY_LOW)
    finally:
        http.close()
        tire_monitor.close()


# --- 6. ORQUESTADOR PRINCIPAL ---
def radar_loop(
    tire_monitor: TireMonitor,
    stop_event: threading.Event,
    forced_mode: str = "AUTO",
):
    while not stop_event.is_set():
        sim = detect_running_sim()
        if sim == "LMU":
            run_lmu_session(tire_monitor, stop_event, forced_mode=forced_mode)
        elif sim in ("IRACING", "ASSETTO_CORSA"):
            speak(f"{sim} detectado. Módulo en desarrollo.", priority=VOICE_PRIORITY_LOW)
            while not stop_event.is_set() and detect_running_sim() == sim:
                time.sleep(3.0)
        time.sleep(2.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Race Engineer AI: ingeniero de voz + monitor de neumáticos y setup para LMU."
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Lanza también los overlays transparentes de neumáticos y setup (PyQt6) compartiendo telemetría.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "practice", "qualy", "warmup", "race"),
        default="auto",
        help="Override opcional del modo de sesión (por defecto 'auto', detectado desde LMU).",
    )
    parser.add_argument(
        "--race",
        action="store_true",
        help="Override opcional equivalente a --mode race.",
    )
    parser.add_argument(
        "--qualy",
        action="store_true",
        help="Override opcional equivalente a --mode qualy.",
    )
    parser.add_argument(
        "--practice",
        action="store_true",
        help="Override opcional equivalente a --mode practice.",
    )
    args = parser.parse_args(argv)
    if args.race:
        args.mode = "race"
    elif args.qualy:
        args.mode = "qualy"
    elif args.practice:
        args.mode = "practice"
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)

    print("====================================================")
    print("  RACE ENGINEER AI - RADAR DE SIMULADORES ACTIVO")
    if args.overlay:
        print("  MODO UNIFICADO: VOZ + OVERLAY DE NEUMÁTICOS")
    print("====================================================")

    tire_monitor = TireMonitor()
    stop_event = threading.Event()

    threading.Thread(target=voice_worker, daemon=True).start()
    threading.Thread(target=start_api_server, daemon=True).start()

    with requests.Session() as startup_http:
        api_ready = wait_for_api_health(startup_http, API_URL, timeout_seconds=15.0)
    if not api_ready:
        print("[Race Engineer] Advertencia: la API local tardó demasiado en responder /health.")

    speak("Sistema de ingeniería listo. Esperando que inicies un simulador.")

    resolved_mode = args.mode.upper()

    try:
        if args.overlay:
            from src.tire_overlay import run_overlay_app

            threading.Thread(
                target=radar_loop,
                args=(tire_monitor, stop_event, resolved_mode),
                daemon=True,
            ).start()
            run_overlay_app(
                monitor=tire_monitor,
                poll_monitor=False,
                show_setup_overlay=True,
                session_mode=resolved_mode,
            )
        else:
            radar_loop(tire_monitor, stop_event, forced_mode=resolved_mode)
    except KeyboardInterrupt:
        print("\n[Race Engineer] Apagando sistema...")
    finally:
        stop_event.set()
        tire_monitor.close()
        voice_queue.put(None, priority=VOICE_PRIORITY_CRITICAL, ttl_seconds=0.0)


if __name__ == "__main__":
    main()
