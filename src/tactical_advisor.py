"""Asesor táctico y de electrónica en vivo por radio (rival adelante, aire sucio, overcut/undercut, fuel)."""

from __future__ import annotations

from dataclasses import dataclass
import time

from src.tire_monitor import TelemetrySnapshot


PRIORITY_CRITICAL = 0
PRIORITY_NORMAL = 1
PRIORITY_LOW = 2


@dataclass(frozen=True)
class TacticalCall:
    priority: int
    category: str
    message: str
    ttl_seconds: float = 12.0


def _avg_wheels(snap: TelemetrySnapshot, names: tuple[str, str], attr: str) -> float | None:
    vals: list[float] = []
    for w in names:
        ws = snap.wheels.get(w)
        if ws is None:
            continue
        v = getattr(ws, attr, None)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


class TacticalVoiceAdvisor:
    """
    Evalúa eventos tácticos respecto al rival de adelante en clase y genera mensajes
    cortos de radio con cooldown por categoría para evitar repeticiones.
    """

    def __init__(
        self,
        cooldown_seconds: float = 90.0,
        cooldown_laps: int = 2,
    ) -> None:
        self.cooldown_seconds = max(60.0, float(cooldown_seconds))
        self.cooldown_laps = cooldown_laps
        self._last_ts_by_cat: dict[str, float] = {}
        self._last_lap_by_cat: dict[str, int] = {}

        # Estado de seguimiento vuelta a vuelta (None hasta observar el primer tick real)
        self._prev_in_pits_ahead: bool | None = None
        self._prev_gap_ahead: float | None = None
        self._prev_front_temp_c: float | None = None
        self._prev_raining: bool | None = None
        self._dirty_air_laps: int = 0

    def reset(self) -> None:
        self._last_ts_by_cat.clear()
        self._last_lap_by_cat.clear()
        self._prev_in_pits_ahead = None
        self._prev_gap_ahead = None
        self._prev_front_temp_c = None
        self._prev_raining = None
        self._dirty_air_laps = 0

    def _can_emit(self, category: str, *, lap: int, now: float) -> bool:
        last_ts = self._last_ts_by_cat.get(category)
        if last_ts is not None and (now - last_ts) < self.cooldown_seconds:
            return False
        last_lap = self._last_lap_by_cat.get(category)
        if last_lap is not None and lap > 0 and (lap - last_lap) < self.cooldown_laps:
            return False
        return True

    def _mark_emitted(self, category: str, *, lap: int, now: float) -> None:
        self._last_ts_by_cat[category] = now
        self._last_lap_by_cat[category] = lap

    def check_safety_and_weather_alerts(
        self,
        snap: TelemetrySnapshot,
        *,
        now: float | None = None,
    ) -> list[TacticalCall]:
        """Alertas en vivo (en cualquier sesión) de lluvia/crossover y sobrecalentamiento de frenos."""
        if not snap.connected or snap.in_pits:
            return []

        ts = time.monotonic() if now is None else now
        lap = snap.lap_number
        calls: list[TacticalCall] = []

        # 1. Inicio de lluvia (transición False -> True)
        is_raining = snap.rain_intensity >= 0.08
        rain_started = self._prev_raining is False and is_raining
        self._prev_raining = is_raining
        if rain_started and self._can_emit("weather_rain_start", lap=lap, now=ts):
            self._mark_emitted("weather_rain_start", lap=lap, now=ts)
            calls.append(
                TacticalCall(
                    priority=PRIORITY_NORMAL,
                    category="weather_rain_start",
                    message="Atención, empieza a llover en pista. Preparate para evaluar neumáticos de lluvia.",
                    ttl_seconds=15.0,
                )
            )

        # 2. Crossover a neumáticos de lluvia (pista mojada >= 30% con slicks)
        comp_low = (snap.compound or "").strip().lower()
        on_wets = any(k in comp_low for k in ("wet", "rain", "inter"))
        if not on_wets and snap.track_wetness >= 0.30 and self._can_emit("weather_wet_crossover", lap=lap, now=ts):
            self._mark_emitted("weather_wet_crossover", lap=lap, now=ts)
            wet_pct = int(round(snap.track_wetness * 100.0))
            calls.append(
                TacticalCall(
                    priority=PRIORITY_CRITICAL,
                    category="weather_wet_crossover",
                    message=f"Pista mojada al {wet_pct} por ciento. Crossover alcanzado, entrá por gomas de lluvia.",
                    ttl_seconds=12.0,
                )
            )
        # 3. Crossover a slicks (pista secándose <= 10% con wets y sin lluvia)
        elif (
            on_wets
            and snap.track_wetness <= 0.10
            and snap.rain_intensity < 0.05
            and self._can_emit("weather_dry_crossover", lap=lap, now=ts)
        ):
            self._mark_emitted("weather_dry_crossover", lap=lap, now=ts)
            calls.append(
                TacticalCall(
                    priority=PRIORITY_NORMAL,
                    category="weather_dry_crossover",
                    message="La pista se está secando. Ventana para volver a slicks en las próximas vueltas.",
                    ttl_seconds=15.0,
                )
            )

        # 4. Sobrecalentamiento de frenos (>= 850°C)
        if (
            snap.brake_temp_max_c is not None
            and snap.brake_temp_max_c >= 850.0
            and self._can_emit("brake_overheat", lap=lap, now=ts)
        ):
            self._mark_emitted("brake_overheat", lap=lap, now=ts)
            calls.append(
                TacticalCall(
                    priority=PRIORITY_CRITICAL,
                    category="brake_overheat",
                    message=(
                        f"Atención, frenos sobrecalentados a {snap.brake_temp_max_c:.0f} grados. "
                        "Suavizá frenadas o abrí conductos en boxes."
                    ),
                    ttl_seconds=10.0,
                )
            )

        return calls

    def check_live_events(
        self,
        snap: TelemetrySnapshot,
        *,
        tyre_life: int = 0,
        strategy_decision: str = "",
        now: float | None = None,
    ) -> list[TacticalCall]:
        """
        Chequeo de alta frecuencia (cada 250ms): detecta inmediatamente cuando el rival
        de adelante entra a boxes para reaccionar antes de pasar la entrada del pitlane.
        """
        if not snap.connected or snap.in_pits:
            return []

        ts = time.monotonic() if now is None else now
        calls: list[TacticalCall] = []

        # Solo disparar en transición estricta False -> True (ignora si ya estaba en boxes en el primer tick)
        rival_entered_pits = self._prev_in_pits_ahead is False and bool(snap.in_pits_ahead)
        self._prev_in_pits_ahead = bool(snap.in_pits_ahead)

        if rival_entered_pits and self._can_emit("rival_pitted", lap=snap.lap_number, now=ts):
            crit_wear = snap.critical_wear_pct
            tires_worn = (
                (crit_wear is not None and crit_wear <= 55.0)
                or tyre_life >= 12
                or "BOX" in strategy_decision.upper()
                or "PIT WINDOW" in strategy_decision.upper()
            )
            self._mark_emitted("rival_pitted", lap=snap.lap_number, now=ts)

            if tires_worn:
                calls.append(
                    TacticalCall(
                        priority=PRIORITY_CRITICAL,
                        category="rival_pitted",
                        message="Rival de adelante entró a boxes. Gomas gastadas, entrá ahora para cubrir.",
                        ttl_seconds=12.0,
                    )
                )
            else:
                calls.append(
                    TacticalCall(
                        priority=PRIORITY_NORMAL,
                        category="rival_pitted",
                        message="Rival de adelante entró a boxes. Tenés goma sana, tirá dos vueltas a fondo de overcut.",
                        ttl_seconds=12.0,
                    )
                )

        return calls

    def evaluate_lap(
        self,
        snap: TelemetrySnapshot,
        *,
        tyre_life: int = 0,
        fuel_margin_laps: float | None = None,
        can_save_a_stop: bool = False,
        now: float | None = None,
    ) -> list[TacticalCall]:
        """
        Evalúa reglas tácticas y de electrónica al completar cada vuelta:
          - Margen de combustible justo -> Engine Map de ahorro / lift & coast.
          - Atrapado en aire sucio (gap < 1.0s por > 2 vueltas + temp delantera subiendo) -> Brake Bias -0.5% / refrigerar / undercut.
          - Recortando al rival (gap < 2.0s + delta positivo) -> -1 TC si traseras bien / preparar adelantamiento.
        """
        if not snap.connected or snap.in_pits:
            return []

        ts = time.monotonic() if now is None else now
        lap = snap.lap_number
        calls: list[TacticalCall] = []

        gap = snap.gap_ahead_s
        front_temp = _avg_wheels(snap, ("FL", "FR"), "temp_c")
        rear_temp = _avg_wheels(snap, ("RL", "RR"), "temp_c")
        rear_wear = _avg_wheels(snap, ("RL", "RR"), "wear_pct")

        # Actualizar contador de vueltas en aire sucio
        if gap is not None and 0.0 < gap < 1.0:
            self._dirty_air_laps += 1
        else:
            self._dirty_air_laps = 0

        # 1. Margen de combustible justo -> Engine Map de ahorro / Lift & Coast
        if (
            (fuel_margin_laps is not None and fuel_margin_laps <= 1.5)
            or can_save_a_stop
        ) and self._can_emit("fuel_saving", lap=lap, now=ts):
            self._mark_emitted("fuel_saving", lap=lap, now=ts)
            prio = (
                PRIORITY_CRITICAL
                if (fuel_margin_laps is not None and fuel_margin_laps <= 1.0)
                else PRIORITY_NORMAL
            )
            calls.append(
                TacticalCall(
                    priority=prio,
                    category="fuel_saving",
                    message="Margen de combustible justo. Pasá a Engine Map de ahorro y hacé lift and coast en rectas.",
                    ttl_seconds=12.0,
                )
            )

        # 2. Atrapado en aire sucio (> 2 vueltas con gap < 1.0s y delanteras subiendo)
        front_temp_rising = (
            front_temp is not None
            and (
                (self._prev_front_temp_c is not None and front_temp >= self._prev_front_temp_c + 0.8)
                or front_temp >= 96.0
            )
        )
        if (
            self._dirty_air_laps > 2
            and front_temp_rising
            and self._can_emit("dirty_air", lap=lap, now=ts)
        ):
            self._mark_emitted("dirty_air", lap=lap, now=ts)
            temp_txt = f" a {front_temp:.0f} grados" if front_temp is not None else ""
            calls.append(
                TacticalCall(
                    priority=PRIORITY_NORMAL,
                    category="dirty_air",
                    message=(
                        f"Atrapado en aire sucio, delanteras subiendo{temp_txt}. "
                        "Mové Brake Bias menos 0.5 por ciento o abrí distancia para refrigerar; evaluá undercut."
                    ),
                    ttl_seconds=12.0,
                )
            )

        # 3. Recortando al rival de adelante (gap < 2.0s y delta de ritmo positivo)
        pace_gain_vs_rival = (
            snap.last_lap_ahead_s is not None
            and snap.last_lap_time > 0.0
            and (snap.last_lap_ahead_s - snap.last_lap_time) >= 0.15
        )
        gap_shrinking = (
            gap is not None
            and self._prev_gap_ahead is not None
            and (self._prev_gap_ahead - gap) >= 0.25
        )
        if (
            gap is not None
            and 0.15 <= gap < 2.0
            and (pace_gain_vs_rival or gap_shrinking)
            and self._dirty_air_laps <= 2
            and self._can_emit("closing_in", lap=lap, now=ts)
        ):
            self._mark_emitted("closing_in", lap=lap, now=ts)
            rears_healthy = (
                (rear_wear is None or rear_wear >= 65.0)
                and (rear_temp is None or rear_temp < 98.0)
            )
            if rears_healthy:
                msg = (
                    f"Recortando al rival, estás a {gap:.1f} segundos. "
                    "Traseras bien, podés bajar uno de TC y preparar el adelantamiento."
                )
            else:
                msg = (
                    f"Recortando al rival, estás a {gap:.1f} segundos. "
                    "Prepará el adelantamiento, cuidá tracción trasera."
                )
            calls.append(
                TacticalCall(
                    priority=PRIORITY_NORMAL,
                    category="closing_in",
                    message=msg,
                    ttl_seconds=10.0,
                )
            )

        # 4. Pérdida clara por sector o curva (mini-sector) contra el rival de adelante
        worst_sec_name = None
        worst_sec_loss = 0.0
        if snap.sector_delta_ahead:
            pos_secs = {
                k: float(v)
                for k, v in snap.sector_delta_ahead.items()
                if v is not None and float(v) >= 0.25
            }
            if pos_secs:
                worst_sec_name = max(pos_secs, key=lambda k: pos_secs[k])
                worst_sec_loss = pos_secs[worst_sec_name]

        worst_ms = snap.worst_minisector_vs_rival
        ms_loss = (
            float(worst_ms["delta_vs_rival_s"])
            if worst_ms and worst_ms.get("delta_vs_rival_s") is not None
            else 0.0
        )
        if (worst_sec_name is not None or ms_loss >= 0.18) and self._can_emit(
            "rival_sector_loss", lap=lap, now=ts
        ):
            self._mark_emitted("rival_sector_loss", lap=lap, now=ts)
            parts: list[str] = []
            if worst_sec_name is not None:
                sec_num = worst_sec_name.replace("S", "")
                parts.append(
                    f"Contra el rival de adelante perdés {worst_sec_loss:.2f} segundos en el sector {sec_num}."
                )
            if worst_ms and ms_loss >= 0.18:
                ms_idx = worst_ms["minisector_idx"]
                vmin_diff = worst_ms.get("vmin_diff_vs_rival_kmh")
                if vmin_diff is not None and float(vmin_diff) <= -3.0:
                    parts.append(
                        f"En el tramo {ms_idx} perdés {ms_loss:.2f} segundos y pasás {abs(float(vmin_diff)):.0f} kilómetros por hora más lento en el vértice."
                    )
                else:
                    parts.append(f"Tu mayor pérdida está en el tramo {ms_idx}, {ms_loss:.2f} segundos.")
            calls.append(
                TacticalCall(
                    priority=PRIORITY_NORMAL,
                    category="rival_sector_loss",
                    message=" ".join(parts),
                    ttl_seconds=12.0,
                )
            )

        # Actualizar referencias para la siguiente vuelta
        if gap is not None:
            self._prev_gap_ahead = gap
        if front_temp is not None:
            self._prev_front_temp_c = front_temp

        return calls
