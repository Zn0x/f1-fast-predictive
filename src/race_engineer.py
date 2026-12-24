from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import itertools
import math
import os
import queue
import threading
import time
from typing import Any, Callable

import psutil
import pyttsx3
import requests
import uvicorn

from src.api import app
from src.fuelcalculator import (
    calculate_clean_fuel_consumption,
    calculate_recommended_fuel_load,
    calculate_trimmed_lap_average,
)
from src.llm_radio import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_TIMEOUT_S, generate_radio_call
from src.setup_advisor import generate_setup_advice
from src.tactical_advisor import TacticalVoiceAdvisor
from src.tire_monitor import (
    WHEEL_LABELS_ES,
    WHEEL_NAMES,
    TelemetrySnapshot,
    TireMonitor,
    is_valid_car_name,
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


def _emit_voice(
    text: str,
    *,
    priority: int = VOICE_PRIORITY_NORMAL,
    ttl_seconds: float = 15.0,
) -> None:
    print(f"[Radio Ingeniero] 🎙️  {text}")
    voice_queue.put(text, priority=priority, ttl_seconds=ttl_seconds)


@dataclass(order=True)
class LLMRadioJob:
    priority: int
    seq: int
    event_type: str = field(compare=False)
    telemetry_context: dict[str, Any] | None = field(compare=False)
    base_message: str | None = field(compare=False)
    created_at: float = field(compare=False)
    ttl_seconds: float = field(compare=False, default=15.0)


class AsyncLLMRadioDispatcher:
    """Ejecuta generate_radio_call en un hilo separado para no bloquear el loop de telemetría."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_s: float = DEFAULT_OLLAMA_TIMEOUT_S,
        maxsize: int = 8,
        generator: Callable[..., str] = generate_radio_call,
        emit_fn: Callable[..., None] = _emit_voice,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self._q: queue.PriorityQueue[LLMRadioJob] = queue.PriorityQueue(maxsize=maxsize)
        self._counter = itertools.count()
        self._generator = generator
        self._emit_fn = emit_fn
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stopped.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="llm-radio-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, join_timeout: float = 1.0) -> None:
        self._stopped.set()
        sentinel = LLMRadioJob(
            priority=VOICE_PRIORITY_CRITICAL,
            seq=next(self._counter),
            event_type="shutdown",
            telemetry_context=None,
            base_message=None,
            created_at=time.monotonic(),
            ttl_seconds=0.0,
        )
        try:
            self._q.put_nowait(sentinel)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.task_done()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(sentinel)
            except queue.Full:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)

    def submit(
        self,
        *,
        event_type: str,
        telemetry_context: dict[str, Any] | None,
        base_message: str,
        priority: int = VOICE_PRIORITY_NORMAL,
        ttl_seconds: float = 15.0,
    ) -> bool:
        if self._stopped.is_set():
            return False
        job = LLMRadioJob(
            priority=priority,
            seq=next(self._counter),
            event_type=event_type,
            telemetry_context=dict(telemetry_context) if telemetry_context else None,
            base_message=base_message,
            created_at=time.monotonic(),
            ttl_seconds=ttl_seconds,
        )
        try:
            self._q.put_nowait(job)
            return True
        except queue.Full:
            return False

    def _worker_loop(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job.base_message is None:
                    return
                now = time.monotonic()
                if job.ttl_seconds > 0 and (now - job.created_at) > job.ttl_seconds:
                    continue

                rendered = self._generator(
                    job.event_type,
                    job.telemetry_context,
                    job.base_message,
                    model=self.model,
                    timeout_s=self.timeout_s,
                )
                after = time.monotonic()
                remaining_ttl = (
                    job.ttl_seconds - (after - job.created_at) if job.ttl_seconds > 0 else 0.0
                )
                if job.ttl_seconds > 0 and remaining_ttl <= 0:
                    continue
                self._emit_fn(
                    rendered,
                    priority=job.priority,
                    ttl_seconds=max(1.0, remaining_ttl) if job.ttl_seconds > 0 else 0.0,
                )
            except Exception:
                if job.base_message:
                    self._emit_fn(
                        job.base_message,
                        priority=job.priority,
                        ttl_seconds=job.ttl_seconds,
                    )
            finally:
                self._q.task_done()


_llm_dispatcher: AsyncLLMRadioDispatcher | None = None


def configure_llm_radio(
    *,
    enabled: bool,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout_s: float = DEFAULT_OLLAMA_TIMEOUT_S,
) -> AsyncLLMRadioDispatcher | None:
    """Activa o desactiva el despachador asíncrono de radio por LLM."""
    global _llm_dispatcher
    if _llm_dispatcher is not None:
        _llm_dispatcher.stop()
        _llm_dispatcher = None
    if not enabled:
        return None
    dispatcher = AsyncLLMRadioDispatcher(model=model, timeout_s=timeout_s)
    dispatcher.start()
    _llm_dispatcher = dispatcher
    return dispatcher


def stop_llm_radio() -> None:
    global _llm_dispatcher
    if _llm_dispatcher is not None:
        _llm_dispatcher.stop()
        _llm_dispatcher = None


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
    event_type: str = "radio_update",
    telemetry_context: dict[str, Any] | None = None,
    bypass_llm: bool = False,
):
    # Las alertas críticas urgentes (BOX BOX, combustible crítico, neumáticos críticos)
    # nunca esperan al LLM: se encolan inmediatamente con prioridad alta.
    if (
        _llm_dispatcher is not None
        and not bypass_llm
        and priority != VOICE_PRIORITY_CRITICAL
    ):
        submitted = _llm_dispatcher.submit(
            event_type=event_type,
            telemetry_context=telemetry_context,
            base_message=text,
            priority=priority,
            ttl_seconds=ttl_seconds,
        )
        if submitted:
            return
    _emit_voice(text, priority=priority, ttl_seconds=ttl_seconds)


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
        if resp.status_code >= 400:
            body_preview = (resp.text or "").strip()[:500]
            print(f"[API Warning] POST {url} falló ({resp.status_code}): {body_preview}")
            return None
        return resp.json()
    except Exception as exc:
        print(f"[API Warning] POST {url} falló: {exc}")
        return None


def should_trigger_car_change(
    *,
    current_car: str,
    new_car: str | None,
    current_player_id: int | None,
    new_player_id: int | None,
    fuel_liters: float,
) -> bool:
    """
    Evita falsos 'Cambio de auto detectado' con nombres genéricos ('WEC'/vacío),
    tanque en 0.0L durante carga o cuando seguimos en el mismo mID de jugador.
    """
    if not is_valid_car_name(new_car):
        return False
    if not math.isfinite(fuel_liters) or fuel_liters <= 0.0:
        return False
    if (
        current_player_id is not None
        and new_player_id is not None
        and new_player_id == current_player_id
    ):
        return False
    if not is_valid_car_name(current_car):
        return False
    return (new_car or "").strip() != current_car.strip()


def _clean_opt_float(
    value: float | None,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if min_val is not None:
        if strict_min and v <= min_val:
            return None
        if not strict_min and v < min_val:
            return None
    if max_val is not None and v > max_val:
        return None
    return v


def build_valid_lap_payload(
    snap: TelemetrySnapshot,
    *,
    completed_laps: int,
    lap_time: float,
    tyre_life: int,
    current_stint: int,
    real_fuel: float,
    fuel_used_this_lap: float,
    is_pit_lap: bool,
    current_track: str,
    current_car: str,
) -> dict[str, Any] | None:
    """Valida y sanea el payload para POST /lap evitando errores 422 Unprocessable Content."""
    if completed_laps < 1 or current_stint < 1 or tyre_life < 0:
        return None
    if not math.isfinite(lap_time) or lap_time <= 0.0:
        return None
    if not math.isfinite(real_fuel) or real_fuel < 0.0:
        return None

    api_compound = (
        snap.compound.upper()
        if snap.compound and snap.compound.upper() in ("SOFT", "MEDIUM", "HARD")
        else "MEDIUM"
    )
    fl_ws = snap.wheels.get("FL")
    fr_ws = snap.wheels.get("FR")
    rl_ws = snap.wheels.get("RL")
    rr_ws = snap.wheels.get("RR")

    car_name = (
        snap.vehicle_name
        if is_valid_car_name(snap.vehicle_name)
        else (current_car if is_valid_car_name(current_car) else "Unknown")
    )
    track_name = (snap.track_name or current_track or "Unknown").strip() or "Unknown"
    _, resolved_total_laps = resolve_race_duration(snap, avg_lap_time_s=lap_time)
    track_temp = snap.track_temp_c if snap.track_temp_c is not None else 25.0
    air_temp = snap.air_temp_c if snap.air_temp_c is not None else 20.0

    return {
        "lap_number": int(completed_laps),
        "total_laps": resolved_total_laps,
        "lap_time_seconds": round(float(lap_time), 3),
        "compound": api_compound,
        "tyre_life": int(tyre_life),
        "stint": int(current_stint),
        "track_temp": track_temp,
        "air_temp": air_temp,
        "fuel_remaining_liters": round(float(real_fuel), 2),
        "fuel_used_liters": _clean_opt_float(fuel_used_this_lap, min_val=0.0, strict_min=True),
        "trim_n": TRIM_EXTREME_LAPS,
        "sim": "LMU",
        "track_name": track_name,
        "car_name": car_name,
        "s1_seconds": _clean_opt_float(snap.last_s1_s, min_val=0.0, strict_min=True),
        "s2_seconds": _clean_opt_float(snap.last_s2_s, min_val=0.0, strict_min=True),
        "s3_seconds": _clean_opt_float(snap.last_s3_s, min_val=0.0, strict_min=True),
        "tyre_wear_avg": _clean_opt_float(snap.avg_wear_pct, min_val=0.0, max_val=100.0),
        "fl_wear_pct": _clean_opt_float(fl_ws.wear_pct if fl_ws else None, min_val=0.0, max_val=100.0),
        "fr_wear_pct": _clean_opt_float(fr_ws.wear_pct if fr_ws else None, min_val=0.0, max_val=100.0),
        "rl_wear_pct": _clean_opt_float(rl_ws.wear_pct if rl_ws else None, min_val=0.0, max_val=100.0),
        "rr_wear_pct": _clean_opt_float(rr_ws.wear_pct if rr_ws else None, min_val=0.0, max_val=100.0),
        "fl_temp_c": _clean_opt_float(fl_ws.temp_c if fl_ws else None, min_val=-20.0, max_val=250.0),
        "fr_temp_c": _clean_opt_float(fr_ws.temp_c if fr_ws else None, min_val=-20.0, max_val=250.0),
        "rl_temp_c": _clean_opt_float(rl_ws.temp_c if rl_ws else None, min_val=-20.0, max_val=250.0),
        "rr_temp_c": _clean_opt_float(rr_ws.temp_c if rr_ws else None, min_val=-20.0, max_val=250.0),
        "coasting_pct": _clean_opt_float(snap.last_lap_coasting_pct, min_val=0.0, max_val=100.0),
        "full_throttle_pct": _clean_opt_float(snap.last_lap_full_throttle_pct, min_val=0.0, max_val=100.0),
        "max_brake_temp_c": _clean_opt_float(snap.last_lap_max_brake_temp_c, min_val=-20.0, max_val=1600.0),
        "track_wetness": _clean_opt_float(snap.track_wetness, min_val=0.0, max_val=1.0),
        "rain_intensity": _clean_opt_float(snap.rain_intensity, min_val=0.0, max_val=1.0),
        "wear_laps_remaining": _clean_opt_float(snap.critical_laps_remaining, min_val=0.0),
        "gap_ahead": _clean_opt_float(snap.gap_ahead, min_val=0.0),
        "gap_behind": _clean_opt_float(snap.gap_behind_s, min_val=0.0),
        "is_valid": True,
        "is_in_lap": bool(is_pit_lap),
        "is_out_lap": bool(tyre_life == 1),
        "is_fcy_sc": bool(snap.last_lap_had_fcy),
        "minisectors": list(snap.last_lap_minisectors) if snap.last_lap_minisectors else None,
    }


def resolve_race_duration(
    snap: TelemetrySnapshot,
    *,
    avg_lap_time_s: float | None = None,
    fallback_minutes: int = 45,
    fallback_laps: int = 50,
) -> tuple[int, int]:
    """
    Determina (race_minutes, total_laps) reales desde rF2ScoringInfo (mMaxLaps / mEndET),
    evitando hardcodes de 45 min / 50 vueltas cuando LMU reporta la duración real.
    """
    lap_s = avg_lap_time_s if (avg_lap_time_s is not None and avg_lap_time_s > 10.0) else (
        snap.avg_lap_time_s if (snap.avg_lap_time_s is not None and snap.avg_lap_time_s > 10.0) else None
    )

    if snap.max_laps is not None and 1 <= snap.max_laps < 10000:
        total_laps = int(snap.max_laps)
        race_minutes = (
            max(1, int(round((total_laps * lap_s) / 60.0)))
            if lap_s is not None
            else fallback_minutes
        )
        return race_minutes, total_laps

    if snap.session_end_et is not None and snap.session_end_et > 60.0:
        race_minutes = max(1, int(round(snap.session_end_et / 60.0)))
        if lap_s is not None:
            est_total_laps = max(snap.lap_number + 1, int(math.ceil(snap.session_end_et / lap_s)))
        else:
            est_total_laps = max(snap.lap_number + 1, fallback_laps)
        return race_minutes, est_total_laps

    return fallback_minutes, max(snap.lap_number + 1, fallback_laps)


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


class PracticeVoiceAdvisor:
    """Genera resúmenes cortos y útiles por radio en modo PRACTICE al completar vueltas limpias."""

    def __init__(self, cooldown_laps: int = 1) -> None:
        self.cooldown_laps = max(1, int(cooldown_laps))
        self._last_feedback_lap: int = 0
        self._best_clean_lap_s: float | None = None

    def reset(self) -> None:
        self._last_feedback_lap = 0
        self._best_clean_lap_s = None

    def evaluate_clean_lap(
        self,
        snap: TelemetrySnapshot,
        *,
        lap_number: int,
        lap_time_s: float,
        avg_fuel_per_lap_l: float | None,
        is_clean_lap: bool = True,
    ) -> tuple[str, dict[str, Any]] | None:
        if not is_clean_lap or lap_time_s <= 0.0 or lap_number <= 0:
            return None

        prev_best = self._best_clean_lap_s
        if snap.best_lap_time is not None and snap.best_lap_time > 0.0:
            if prev_best is None or snap.best_lap_time < prev_best:
                prev_best = snap.best_lap_time

        delta_s: float | None = None
        if prev_best is not None and prev_best > 0.0:
            delta_s = round(lap_time_s - prev_best, 2)

        if self._best_clean_lap_s is None or lap_time_s < self._best_clean_lap_s:
            self._best_clean_lap_s = lap_time_s

        if self._last_feedback_lap > 0 and (lap_number - self._last_feedback_lap) < self.cooldown_laps:
            return None
        self._last_feedback_lap = lap_number

        # 1. Delta de vuelta
        if delta_s is None:
            pace_part = f"Vuelta limpia {lap_time_s:.1f} segundos"
        elif delta_s < -0.05:
            pace_part = f"Mejor vuelta {lap_time_s:.1f} segundos, bajaste {abs(delta_s):.2f}"
        elif abs(delta_s) <= 0.05:
            pace_part = f"Vuelta {lap_time_s:.1f} segundos, en tu mejor ritmo"
        else:
            pace_part = f"Vuelta {lap_time_s:.1f} segundos, {delta_s:+.2f} sobre tu mejor"

        # 2. Consumo promedio
        fuel_part = (
            f"consumo {avg_fuel_per_lap_l:.2f} litros por vuelta"
            if avg_fuel_per_lap_l is not None and avg_fuel_per_lap_l > 0.0
            else "consumo midiendo"
        )

        # 3. Estado rápido de gomas / setup
        wear_by_wheel = {
            w: snap.wheels[w].wear_pct if w in snap.wheels else None
            for w in WHEEL_NAMES
        }
        temp_by_wheel = {
            w: snap.wheels[w].temp_c if w in snap.wheels else None
            for w in WHEEL_NAMES
        }
        advice = generate_setup_advice(
            track_name=snap.track_name or "Unknown",
            car_name=snap.vehicle_name or None,
            wear_by_wheel=wear_by_wheel,
            temp_by_wheel=temp_by_wheel,
            fuel_used_per_lap_l=avg_fuel_per_lap_l,
            session_mode="PRACTICE",
        )
        balance_txt = advice.get("balance_diagnosis", "balance equilibrado")
        if snap.critical_wheel and snap.critical_wear_pct is not None:
            w_label = WHEEL_LABELS_ES.get(snap.critical_wheel, snap.critical_wheel)
            tire_part = f"goma {w_label} al {snap.critical_wear_pct:.0f} por ciento, {balance_txt}"
        else:
            tire_part = balance_txt

        message = f"{pace_part}, {fuel_part}; {tire_part}."
        ctx: dict[str, Any] = {
            "mode": "PRACTICE",
            "lap": lap_number,
            "lap_time_s": round(lap_time_s, 2),
            "delta_to_best_s": delta_s,
            "avg_fuel_per_lap_l": round(avg_fuel_per_lap_l, 2) if avg_fuel_per_lap_l else None,
            "critical_wheel": snap.critical_wheel,
            "critical_wear_pct": (
                round(snap.critical_wear_pct, 1) if snap.critical_wear_pct is not None else None
            ),
            "setup_balance": balance_txt,
        }
        return message, ctx


def build_fuel_load_radio_call(
    snap: TelemetrySnapshot,
    *,
    avg_fuel_per_lap_l: float | None,
    avg_lap_time_s: float | None = None,
    session_type: str | None = None,
    default_stint_laps: int = 15,
    safety_margin_laps: float = 1.0,
) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """Arma el aviso de radio con consumo promedio, autonomía y litros recomendados según sesión."""
    if avg_fuel_per_lap_l is None or avg_fuel_per_lap_l <= 0.0:
        return None

    resolved_session = (
        session_type
        if session_type and session_type != "AUTO"
        else (snap.session_type if snap.session_type != "UNKNOWN" else "RACE")
    )

    load = calculate_recommended_fuel_load(
        fuel_remaining_liters=snap.fuel_liters,
        fuel_per_lap_liters=avg_fuel_per_lap_l,
        tank_capacity_liters=snap.fuel_capacity_liters,
        avg_lap_time_sec=avg_lap_time_s or (snap.last_lap_time if snap.last_lap_time > 10.0 else None),
        session_time_remaining_s=snap.session_time_remaining_s,
        session_laps_remaining=snap.session_laps_remaining,
        session_type=resolved_session,
        default_stint_laps=default_stint_laps,
        safety_margin_laps=safety_margin_laps,
    )
    rec_total = load["recommended_total_fuel_liters"]
    laps_in_tank = load["laps_remaining_in_tank"]
    to_add = load["fuel_to_add_liters"]
    if rec_total is None or laps_in_tank is None:
        return None

    norm_session = load["session_type"]
    if norm_session == "QUALY":
        msg = (
            f"Consumo promedio {load['fuel_per_lap_liters']:.2f} litros por vuelta. "
            f"Para Qualy de 2.5 vueltas cargá {rec_total:.1f} litros."
        )
    elif norm_session in ("PRACTICE", "WARMUP"):
        q_fuel = load["qualy_fuel_liters"]
        stint_laps = load["stint_ref_laps"]
        stint_fuel = load["stint_ref_fuel_liters"]
        stint_desc = (
            f"sesión ({stint_laps} vueltas más margen)"
            if load["target_source"] in ("session_laps", "session_time")
            else f"tanda de {stint_laps} vueltas"
        )
        msg = (
            f"Consumo promedio {load['fuel_per_lap_liters']:.2f} litros por vuelta. "
            f"Para Qualy 2.5 vueltas cargá {q_fuel:.1f} litros; para {stint_desc}, {stint_fuel:.1f} litros."
        )
    else:
        scope = (
            "terminar la carrera"
            if load["target_source"] in ("session_laps", "session_time")
            else f"una tanda de {load['target_laps']} vueltas"
        )
        if to_add is not None and to_add > 0.0:
            msg = (
                f"Consumo promedio {load['fuel_per_lap_liters']:.2f} litros por vuelta, "
                f"quedan {laps_in_tank:.1f} vueltas en tanque. "
                f"Para {scope} con margen cargá {rec_total:.1f} litros totales, sumá {to_add:.1f} litros."
            )
        else:
            msg = (
                f"Consumo promedio {load['fuel_per_lap_liters']:.2f} litros por vuelta, "
                f"tenés {laps_in_tank:.1f} vueltas en tanque. "
                f"Con {rec_total:.1f} litros te alcanza para {scope} con margen."
            )

    ctx: dict[str, Any] = {
        "session_type": norm_session,
        "fuel_per_lap_l": load["fuel_per_lap_liters"],
        "fuel_in_tank_l": round(snap.fuel_liters, 1),
        "laps_remaining_in_tank": laps_in_tank,
        "recommended_total_fuel_l": rec_total,
        "fuel_to_add_l": to_add,
        "qualy_fuel_l": load["qualy_fuel_liters"],
        "target_laps": load["target_laps"],
        "target_source": load["target_source"],
    }
    return msg, ctx, load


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
    practice_advisor = PracticeVoiceAdvisor(cooldown_laps=1)

    snap = tire_monitor.poll()
    driver = snap.driver_name if snap else "Piloto"
    current_car = snap.vehicle_name if (snap and is_valid_car_name(snap.vehicle_name)) else "Unknown"
    current_class = snap.vehicle_class if snap else ""
    current_player_id = snap.player_id if snap else None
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
            "track_temp": snap.track_temp_c if (snap and snap.track_temp_c is not None) else 25.0,
        },
        timeout=2.0,
    )

    # Lectura inicial de combustible real
    real_fuel = snap.fuel_liters if snap else 0.0
    lap_start_fuel = real_fuel
    fuel_lap_records: list[dict[str, Any]] = []

    # Variables para el cálculo automático de combustible tras vueltas limpias
    clean_lap_times: list[float] = []
    fuel_plan_announced = False
    last_announced_fuel_rate: float | None = None
    fuel_load_announced = False
    last_fuel_load_rate: float | None = None
    last_clean_fuel_avg: float | None = None
    last_clean_fuel_laps = 0
    was_in_pits = bool(snap.in_pits) if snap else False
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
        f"[LMU] Jugador detectado: {current_car} ({current_class or 'Sin clase'}) | "
        f"mID={current_player_id} | Tanque={real_fuel:.1f}L"
    )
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
                        speak(
                            f"Sesión detectada: {snap.session_type}.",
                            priority=VOICE_PRIORITY_LOW,
                            event_type="session_detected",
                            telemetry_context={"session_type": snap.session_type},
                        )

                # Completar nombre/clase/mID inicial si la primera lectura llegó antes de cargar el auto
                if not is_valid_car_name(current_car) and is_valid_car_name(new_car):
                    current_car = new_car
                    current_class = snap.vehicle_class or current_class
                    current_player_id = snap.player_id
                    print(
                        f"[LMU] Jugador detectado: {current_car} ({current_class or 'Sin clase'}) | "
                        f"mID={current_player_id} | Tanque={real_fuel:.1f}L"
                    )

                # Reinicio al empezar sesión nueva O al cambiar de auto real (ignora 'WEC', fuel<=0 o mismo mID)
                is_new_session = completed_laps < last_completed_laps
                is_real_car_change = should_trigger_car_change(
                    current_car=current_car,
                    new_car=new_car,
                    current_player_id=current_player_id,
                    new_player_id=snap.player_id,
                    fuel_liters=real_fuel,
                )
                if is_new_session or is_real_car_change:
                    tire_monitor.reset_session()
                    tire_advisor.reset()
                    tactical_advisor.reset()
                    practice_advisor.reset()
                    last_strategy_decision = ""
                    recommend_fuel_save_stop = False
                    current_track = new_track or current_track
                    if is_valid_car_name(new_car):
                        current_car = new_car
                    if snap.vehicle_class:
                        current_class = snap.vehicle_class
                    current_player_id = snap.player_id
                    _safe_post(
                        http,
                        f"{API_URL}/reset",
                        json_body={
                            "sim": "LMU",
                            "track_name": current_track,
                            "car_name": current_car or "Unknown",
                            "compound": snap.compound,
                            "track_temp": snap.track_temp_c if snap.track_temp_c is not None else 25.0,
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
                    fuel_load_announced = False
                    last_fuel_load_rate = None
                    last_clean_fuel_avg = None
                    last_clean_fuel_laps = 0

                    print(
                        f"[LMU] Jugador detectado: {current_car} ({current_class or 'Sin clase'}) | "
                        f"mID={current_player_id} | Tanque={real_fuel:.1f}L"
                    )
                    if is_real_car_change and not is_new_session:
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
                        event_type="pit_stop_completed",
                        telemetry_context={
                            "stint": current_stint,
                            "fuel_liters": round(real_fuel, 1),
                        },
                    )

                # Al volver a boxes con promedio de consumo confiable, cantar litros recomendados a cargar
                entered_pits_now = snap.in_pits and not was_in_pits
                was_in_pits = snap.in_pits
                if entered_pits_now and last_clean_fuel_avg is not None and last_clean_fuel_laps >= 1:
                    avg_pace_now = (
                        sum(clean_lap_times) / len(clean_lap_times)
                        if clean_lap_times
                        else snap.avg_lap_time_s
                    )
                    pit_fuel_call = build_fuel_load_radio_call(
                        snap,
                        avg_fuel_per_lap_l=last_clean_fuel_avg,
                        avg_lap_time_s=avg_pace_now,
                        session_type=active_mode,
                    )
                    if pit_fuel_call is not None:
                        p_msg, p_ctx, _ = pit_fuel_call
                        speak(
                            p_msg,
                            priority=VOICE_PRIORITY_NORMAL,
                            ttl_seconds=15.0,
                            event_type="fuel_load_pit_recommendation",
                            telemetry_context=p_ctx,
                        )

                # Alertas críticas inmediatas de neumáticos (< 40% vida o sobrecalentamiento, cooldown 60s/rueda)
                for alert_msg in tire_advisor.check_critical_alerts(snap):
                    speak(
                        alert_msg,
                        priority=VOICE_PRIORITY_CRITICAL,
                        ttl_seconds=12.0,
                        event_type="tire_critical",
                        bypass_llm=True,
                    )

                # Alertas de clima/lluvia y sobrecalentamiento de frenos (en cualquier sesión)
                for sw_call in tactical_advisor.check_safety_and_weather_alerts(snap):
                    speak(
                        sw_call.message,
                        priority=sw_call.priority,
                        ttl_seconds=sw_call.ttl_seconds,
                        event_type=sw_call.category,
                        telemetry_context={
                            "track_condition": snap.track_condition,
                            "track_wetness": snap.track_wetness,
                            "brake_temp_max_c": snap.brake_temp_max_c,
                        },
                        bypass_llm=(sw_call.priority == VOICE_PRIORITY_CRITICAL),
                    )

                # Eventos tácticos instantáneos (solo en carrera: ej. rival de adelante entra a boxes)
                if active_mode == "RACE":
                    for t_call in tactical_advisor.check_live_events(
                        snap,
                        tyre_life=tyre_life,
                        strategy_decision=last_strategy_decision,
                    ):
                        speak(
                            t_call.message,
                            priority=t_call.priority,
                            ttl_seconds=t_call.ttl_seconds,
                            event_type=f"tactical_{t_call.category}",
                            telemetry_context={
                                "lap": completed_laps,
                                "gap_ahead_s": round(snap.gap_ahead, 2) if snap.gap_ahead >= 0 else None,
                                "tyre_life": tyre_life,
                                "fuel_liters": round(real_fuel, 1),
                            },
                            bypass_llm=(t_call.priority == VOICE_PRIORITY_CRITICAL),
                        )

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
                    is_fcy_lap = bool(snap.last_lap_had_fcy)
                    fuel_lap_records.append(
                        {
                            "fuel_used_l": fuel_used_this_lap if fuel_used_this_lap > 0 else None,
                            "lap_time_s": lap_time if lap_time > 0 else None,
                            "is_valid": lap_time > 0,
                            "is_in_lap": is_pit_lap,
                            "is_out_lap": tyre_life == 1,
                            "is_fcy_sc": is_fcy_lap,
                        }
                    )
                    fuel_stats = calculate_clean_fuel_consumption(fuel_lap_records, window=5)
                    clean_fuel_avg = fuel_stats["fuel_per_lap_liters"]
                    clean_fuel_laps = int(fuel_stats["clean_laps_used"])
                    if clean_fuel_avg is not None:
                        last_clean_fuel_avg = float(clean_fuel_avg)
                        last_clean_fuel_laps = clean_fuel_laps
                    avg_fuel_per_lap = clean_fuel_avg or 2.65

                    if lap_time > 0:
                        payload = build_valid_lap_payload(
                            snap,
                            completed_laps=completed_laps,
                            lap_time=lap_time,
                            tyre_life=tyre_life,
                            current_stint=current_stint,
                            real_fuel=real_fuel,
                            fuel_used_this_lap=fuel_used_this_lap,
                            is_pit_lap=is_pit_lap,
                            current_track=current_track,
                            current_car=current_car,
                        )
                        if payload is None:
                            continue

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

                        # Guardar vueltas limpias (descarta pit-laps, FCY/SC y vueltas > 8% más lentas que la mejor)
                        is_clean_pace_lap = not is_pit_lap and not is_fcy_lap and (
                            not clean_lap_times or lap_time <= min(clean_lap_times) * 1.08
                        )
                        if is_clean_pace_lap:
                            clean_lap_times.append(lap_time)

                        # Cantar automáticamente cuántos litros cargar desde la vuelta limpia 2+ (o si varió > 10%)
                        fuel_load_shifted = (
                            last_fuel_load_rate is not None
                            and clean_fuel_avg is not None
                            and abs(clean_fuel_avg - last_fuel_load_rate) / last_fuel_load_rate > 0.10
                        )
                        if clean_fuel_avg is not None and clean_fuel_laps >= 2 and (
                            not fuel_load_announced or fuel_load_shifted
                        ):
                            avg_pace_est = (
                                sum(clean_lap_times) / len(clean_lap_times)
                                if clean_lap_times
                                else lap_time
                            )
                            fuel_load_call = build_fuel_load_radio_call(
                                snap,
                                avg_fuel_per_lap_l=clean_fuel_avg,
                                avg_lap_time_s=avg_pace_est,
                                session_type=active_mode,
                            )
                            if fuel_load_call is not None:
                                fuel_load_announced = True
                                last_fuel_load_rate = clean_fuel_avg
                                fl_msg, fl_ctx, _ = fuel_load_call
                                speak(
                                    fl_msg,
                                    priority=VOICE_PRIORITY_NORMAL,
                                    ttl_seconds=15.0,
                                    event_type="fuel_load_recommendation",
                                    telemetry_context=fl_ctx,
                                )

                        # Feedback útil en modo PRACTICE al completar vueltas limpias (vía llm_radio si está activo)
                        if active_mode == "PRACTICE" and is_clean_pace_lap:
                            practice_call = practice_advisor.evaluate_clean_lap(
                                snap,
                                lap_number=completed_laps,
                                lap_time_s=lap_time,
                                avg_fuel_per_lap_l=clean_fuel_avg or snap.avg_fuel_per_lap_l,
                                is_clean_lap=True,
                            )
                            if practice_call is not None:
                                pr_msg, pr_ctx = practice_call
                                speak(
                                    pr_msg,
                                    priority=VOICE_PRIORITY_NORMAL,
                                    ttl_seconds=12.0,
                                    event_type="practice_lap_summary",
                                    telemetry_context=pr_ctx,
                                )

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
                            real_race_minutes, real_total_laps = resolve_race_duration(
                                snap,
                                avg_lap_time_s=avg_pace,
                                fallback_minutes=target_race_minutes,
                            )
                            fuel_plan_params: dict[str, Any] = {
                                "avg_lap_time": avg_pace,
                                "fuel_per_lap": avg_fuel_per_lap,
                                "race_minutes": real_race_minutes,
                                "tank_capacity": snap.fuel_capacity_liters,
                            }
                            if snap.max_laps is not None and 1 <= snap.max_laps < 10000:
                                fuel_plan_params["total_laps"] = real_total_laps

                            plan = _safe_get(
                                http,
                                f"{API_URL}/fuel-plan",
                                params=fuel_plan_params,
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
                                    f"Qualy: {q_fuel}L | Carrera ({real_race_minutes}m / {r_laps}v): {r_fuel}L ({stops_txt})"
                                )
                                speak(
                                    f"Consumo real medido en {avg_fuel_per_lap:.2f} litros por vuelta. "
                                    f"Ritmo promedio recortado en {avg_pace:.1f} segundos. "
                                    f"Para Qualy cargá {q_fuel} litros. Para carrera de {real_race_minutes} minutos "
                                    f"necesitás {r_fuel} litros, {stops_txt}.",
                                    priority=VOICE_PRIORITY_NORMAL,
                                    event_type="fuel_plan",
                                    telemetry_context={
                                        "fuel_per_lap_l": round(avg_fuel_per_lap, 2),
                                        "avg_pace_s": round(avg_pace, 1),
                                        "qualy_fuel_l": q_fuel,
                                        "race_minutes": real_race_minutes,
                                        "race_fuel_l": r_fuel,
                                        "pit_stops": stops,
                                    },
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
                                speak(
                                    t_call.message,
                                    priority=t_call.priority,
                                    ttl_seconds=t_call.ttl_seconds,
                                    event_type=f"tactical_{t_call.category}",
                                    telemetry_context={
                                        "lap": completed_laps,
                                        "gap_ahead_s": round(snap.gap_ahead, 2) if snap.gap_ahead >= 0 else None,
                                        "fuel_liters": round(real_fuel, 1),
                                        "laps_left_on_fuel": laps_left_on_fuel,
                                        "tyre_life": tyre_life,
                                    },
                                    bypass_llm=(t_call.priority == VOICE_PRIORITY_CRITICAL),
                                )

                        # Resumen periódico de neumáticos cada 3 vueltas limpias al cruzar meta
                        tire_summary = tire_advisor.build_periodic_summary(snap)
                        if tire_summary:
                            speak(
                                tire_summary,
                                priority=VOICE_PRIORITY_LOW,
                                ttl_seconds=10.0,
                                event_type="tire_summary",
                                telemetry_context={
                                    "lap": completed_laps,
                                    "critical_wheel": snap.critical_wheel,
                                    "critical_wear_pct": (
                                        round(snap.critical_wear_pct, 1)
                                        if snap.critical_wear_pct is not None
                                        else None
                                    ),
                                    "critical_laps_remaining": (
                                        round(snap.critical_laps_remaining, 1)
                                        if snap.critical_laps_remaining is not None
                                        else None
                                    ),
                                },
                            )

                        # Alertas estratégicas priorizadas
                        if 0 < laps_left_on_fuel <= 2 and real_fuel > 0.1:
                            speak(
                                f"Atención, combustible crítico: {real_fuel:.1f} litros, te quedan {laps_left_on_fuel} vueltas.",
                                priority=VOICE_PRIORITY_CRITICAL,
                                ttl_seconds=12.0,
                                event_type="fuel_critical",
                                telemetry_context={
                                    "lap": completed_laps,
                                    "fuel_liters": round(real_fuel, 1),
                                    "laps_left_on_fuel": laps_left_on_fuel,
                                },
                                bypass_llm=True,
                            )
                        elif "BOX" in decision.upper():
                            speak(
                                f"Vuelta {completed_laps}. {decision}.",
                                priority=VOICE_PRIORITY_CRITICAL,
                                ttl_seconds=12.0,
                                event_type="box_box",
                                telemetry_context={
                                    "lap": completed_laps,
                                    "decision": decision,
                                    "fuel_liters": round(real_fuel, 1),
                                },
                                bypass_llm=True,
                            )
                        elif "PIT WINDOW" in decision.upper():
                            speak(
                                f"Vuelta {completed_laps}. {decision}.",
                                priority=VOICE_PRIORITY_NORMAL,
                                ttl_seconds=12.0,
                                event_type="pit_window",
                                telemetry_context={
                                    "lap": completed_laps,
                                    "decision": decision,
                                    "fuel_liters": round(real_fuel, 1),
                                    "laps_left_on_fuel": laps_left_on_fuel,
                                },
                            )
                        elif active_mode == "RACE" and undercut.get("viable"):
                            speak(
                                f"Rival a {snap.gap_ahead:.1f} segundos. {undercut.get('reason', 'Ventana de undercut abierta')}.",
                                priority=VOICE_PRIORITY_NORMAL,
                                ttl_seconds=10.0,
                                event_type="undercut_window",
                                telemetry_context={
                                    "lap": completed_laps,
                                    "gap_ahead_s": round(snap.gap_ahead, 1),
                                    "reason": undercut.get("reason"),
                                },
                            )
                        elif completed_laps % 3 == 0 and fuel_plan_announced:
                            speak(
                                f"Vuelta {completed_laps}, tiempo {lap_time:.1f} segundos. "
                                f"Quedan {real_fuel:.1f} litros, autonomía para {laps_left_on_fuel} vueltas.",
                                priority=VOICE_PRIORITY_LOW,
                                ttl_seconds=10.0,
                                event_type="lap_update",
                                telemetry_context={
                                    "lap": completed_laps,
                                    "lap_time_s": round(lap_time, 1),
                                    "fuel_liters": round(real_fuel, 1),
                                    "laps_left_on_fuel": laps_left_on_fuel,
                                },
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


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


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
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Activa la reescritura natural de radio con Ollama local (también vía USE_LLM_RADIO=1).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Desactiva el LLM de radio incluso si USE_LLM_RADIO=1 está definido.",
    )
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("LLM_RADIO_MODEL", DEFAULT_OLLAMA_MODEL),
        help=f"Modelo de Ollama para llamadas por radio (por defecto '{DEFAULT_OLLAMA_MODEL}').",
    )
    args = parser.parse_args(argv)
    if args.race:
        args.mode = "race"
    elif args.qualy:
        args.mode = "qualy"
    elif args.practice:
        args.mode = "practice"

    if args.no_llm:
        args.llm = False
    elif not args.llm:
        args.llm = _env_bool("USE_LLM_RADIO", default=False)
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)

    print("====================================================")
    print("  RACE ENGINEER AI - RADAR DE SIMULADORES ACTIVO")
    if args.overlay:
        print("  MODO UNIFICADO: VOZ + OVERLAYS (GOMAS + SETUP + RIVAL/TRAMOS)")
        print("  MOVER OVERLAYS: Ctrl + Alt + M (desbloquear / bloquear y guardar)")
    if args.llm:
        print(f"  MODO RADIO LLM: Ollama ({args.llm_model})")
    print("====================================================")

    tire_monitor = TireMonitor()
    stop_event = threading.Event()

    configure_llm_radio(enabled=args.llm, model=args.llm_model)
    threading.Thread(target=voice_worker, daemon=True).start()
    threading.Thread(target=start_api_server, daemon=True).start()

    with requests.Session() as startup_http:
        api_ready = wait_for_api_health(startup_http, API_URL, timeout_seconds=15.0)
    if not api_ready:
        print("[Race Engineer] Advertencia: la API local tardó demasiado en responder /health.")

    speak(
        "Sistema de ingeniería listo. Esperando que inicies un simulador.",
        bypass_llm=True,
    )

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
                show_rival_overlay=True,
                session_mode=resolved_mode,
            )
        else:
            radar_loop(tire_monitor, stop_event, forced_mode=resolved_mode)
    except KeyboardInterrupt:
        print("\n[Race Engineer] Apagando sistema...")
    finally:
        stop_event.set()
        stop_llm_radio()
        tire_monitor.close()
        voice_queue.put(None, priority=VOICE_PRIORITY_CRITICAL, ttl_seconds=0.0)


if __name__ == "__main__":
    main()
