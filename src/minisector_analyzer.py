"""Analizador de mini-sectores (tramos/curvas) en tiempo real contra tu PB y contra el rival de adelante."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class _ActiveSegment:
    idx: int
    start_time_s: float
    min_speed_kmh: float
    max_speed_kmh: float


class _CarMiniSectorTracker:
    """Rastrea tiempo de paso, velocidad mínima (vértice) y máxima por mini-sector para un auto."""

    def __init__(self, num_sectors: int = 12, track_length_m: float = 5000.0) -> None:
        self.num_sectors = max(4, int(num_sectors))
        self.track_length_m = max(500.0, float(track_length_m))
        self._active: _ActiveSegment | None = None
        self.current_lap_segments: dict[int, dict[str, float]] = {}
        self.last_completed_lap: dict[int, dict[str, float]] = {}
        self.best_segments: dict[int, dict[str, float]] = {}

    def reset(self, track_length_m: float | None = None) -> None:
        if track_length_m is not None and track_length_m >= 500.0:
            self.track_length_m = float(track_length_m)
        self._active = None
        self.current_lap_segments.clear()
        self.last_completed_lap.clear()
        self.best_segments.clear()

    def _sector_index(self, lap_dist_m: float) -> int:
        clamped = max(0.0, min(self.track_length_m - 0.01, float(lap_dist_m)))
        seg_len = self.track_length_m / self.num_sectors
        return min(self.num_sectors, max(1, int(clamped // seg_len) + 1))

    def update(
        self,
        *,
        lap_dist_m: float,
        time_into_lap_s: float,
        speed_kmh: float,
        in_pits: bool = False,
        track_length_m: float | None = None,
    ) -> None:
        if track_length_m is not None and track_length_m >= 500.0:
            self.track_length_m = float(track_length_m)

        if in_pits or lap_dist_m < 0.0 or time_into_lap_s < 0.0:
            self._active = None
            return

        idx = self._sector_index(lap_dist_m)
        spd = max(0.0, float(speed_kmh))

        if self._active is None:
            self._active = _ActiveSegment(
                idx=idx,
                start_time_s=float(time_into_lap_s),
                min_speed_kmh=spd,
                max_speed_kmh=spd,
            )
            return

        if idx == self._active.idx:
            if spd < self._active.min_speed_kmh:
                self._active.min_speed_kmh = spd
            if spd > self._active.max_speed_kmh:
                self._active.max_speed_kmh = spd
            return

        # Detecta cruce de meta (ej. venía del último tramo y volvió al tramo 1)
        if idx < self._active.idx:
            # Cerrar último tramo si el tiempo avanzó ligeramente antes del reset de meta
            if self.current_lap_segments:
                self.last_completed_lap = dict(self.current_lap_segments)
            self.current_lap_segments = {}
            self._active = _ActiveSegment(
                idx=idx,
                start_time_s=float(time_into_lap_s),
                min_speed_kmh=spd,
                max_speed_kmh=spd,
            )
            return

        # Avanzó al siguiente mini-sector consecutivo -> cerrar el tramo anterior
        dt = float(time_into_lap_s) - self._active.start_time_s
        if idx == self._active.idx + 1 and 0.2 <= dt <= 90.0:
            seg_data = {
                "dt_s": round(dt, 3),
                "v_min_kmh": round(self._active.min_speed_kmh, 1),
                "v_max_kmh": round(self._active.max_speed_kmh, 1),
            }
            self.current_lap_segments[self._active.idx] = seg_data
            prev_best = self.best_segments.get(self._active.idx)
            if prev_best is None or seg_data["dt_s"] < prev_best["dt_s"]:
                self.best_segments[self._active.idx] = dict(seg_data)

        self._active = _ActiveSegment(
            idx=idx,
            start_time_s=float(time_into_lap_s),
            min_speed_kmh=spd,
            max_speed_kmh=spd,
        )

    def finish_lap(self, last_lap_time_s: float) -> dict[int, dict[str, float]]:
        """Cierra el último mini-sector usando el tiempo total de la vuelta completada."""
        if (
            self._active is not None
            and self._active.idx == self.num_sectors
            and last_lap_time_s > self._active.start_time_s
        ):
            dt = float(last_lap_time_s) - self._active.start_time_s
            if 0.2 <= dt <= 90.0:
                seg_data = {
                    "dt_s": round(dt, 3),
                    "v_min_kmh": round(self._active.min_speed_kmh, 1),
                    "v_max_kmh": round(self._active.max_speed_kmh, 1),
                }
                self.current_lap_segments[self._active.idx] = seg_data
                prev_best = self.best_segments.get(self._active.idx)
                if prev_best is None or seg_data["dt_s"] < prev_best["dt_s"]:
                    self.best_segments[self._active.idx] = dict(seg_data)

        if self.current_lap_segments:
            self.last_completed_lap = dict(self.current_lap_segments)
        self.current_lap_segments = {}
        self._active = None
        return dict(self.last_completed_lap)


class MiniSectorAnalyzer:
    """
    Compara mini-sectores (tramos/curvas) del jugador contra su PB y contra el rival de adelante
    para identificar exactamente en qué tramo y por qué (velocidad mínima de vértice) pierde tiempo.
    """

    def __init__(self, num_sectors: int = 12, track_length_m: float = 5000.0) -> None:
        self.num_sectors = max(4, int(num_sectors))
        self.track_length_m = max(500.0, float(track_length_m))
        self.player = _CarMiniSectorTracker(self.num_sectors, self.track_length_m)
        self.rival = _CarMiniSectorTracker(self.num_sectors, self.track_length_m)
        self._last_rival_id: int | None = None

    def reset(self, track_length_m: float | None = None) -> None:
        if track_length_m is not None and track_length_m >= 500.0:
            self.track_length_m = float(track_length_m)
        self.player.reset(self.track_length_m)
        self.rival.reset(self.track_length_m)
        self._last_rival_id = None

    def update(
        self,
        *,
        track_length_m: float | None,
        player_lap_dist_m: float,
        player_time_into_lap_s: float,
        player_speed_kmh: float,
        player_in_pits: bool = False,
        rival_id: int | None = None,
        rival_lap_dist_m: float | None = None,
        rival_time_into_lap_s: float | None = None,
        rival_speed_kmh: float | None = None,
        rival_in_pits: bool = False,
    ) -> None:
        if track_length_m is not None and track_length_m >= 500.0:
            self.track_length_m = float(track_length_m)

        self.player.update(
            lap_dist_m=player_lap_dist_m,
            time_into_lap_s=player_time_into_lap_s,
            speed_kmh=player_speed_kmh,
            in_pits=player_in_pits,
            track_length_m=self.track_length_m,
        )

        if rival_id is not None and rival_id != self._last_rival_id:
            self.rival.reset(self.track_length_m)
            self._last_rival_id = rival_id

        if (
            rival_lap_dist_m is not None
            and rival_time_into_lap_s is not None
            and rival_speed_kmh is not None
        ):
            self.rival.update(
                lap_dist_m=rival_lap_dist_m,
                time_into_lap_s=rival_time_into_lap_s,
                speed_kmh=rival_speed_kmh,
                in_pits=rival_in_pits,
                track_length_m=self.track_length_m,
            )

    def on_player_lap_completed(self, last_lap_time_s: float) -> list[dict[str, Any]]:
        """Finaliza la vuelta del jugador y devuelve la lista de mini-sectores lista para SQLite/API."""
        self.player.finish_lap(last_lap_time_s)
        return self.build_lap_records()

    def build_lap_records(self) -> list[dict[str, Any]]:
        """Construye registros por mini-sector combinando última vuelta del jugador vs PB y rival."""
        p_map = self.player.last_completed_lap or self.player.current_lap_segments
        r_map = self.rival.last_completed_lap or self.rival.current_lap_segments
        seg_len = self.track_length_m / self.num_sectors

        records: list[dict[str, Any]] = []
        for idx in range(1, self.num_sectors + 1):
            p_seg = p_map.get(idx)
            if p_seg is None:
                continue
            b_seg = self.player.best_segments.get(idx)
            r_seg = r_map.get(idx) or self.rival.best_segments.get(idx)

            delta_pb = round(p_seg["dt_s"] - b_seg["dt_s"], 3) if b_seg is not None else None
            delta_rival = round(p_seg["dt_s"] - r_seg["dt_s"], 3) if r_seg is not None else None
            vmin_diff = (
                round(p_seg["v_min_kmh"] - r_seg["v_min_kmh"], 1)
                if r_seg is not None
                else None
            )

            records.append(
                {
                    "minisector_idx": idx,
                    "dist_start_m": round((idx - 1) * seg_len, 1),
                    "dist_end_m": round(idx * seg_len, 1),
                    "player_dt_s": p_seg["dt_s"],
                    "player_vmin_kmh": p_seg["v_min_kmh"],
                    "player_vmax_kmh": p_seg["v_max_kmh"],
                    "rival_dt_s": r_seg["dt_s"] if r_seg is not None else None,
                    "rival_vmin_kmh": r_seg["v_min_kmh"] if r_seg is not None else None,
                    "delta_vs_rival_s": delta_rival,
                    "delta_vs_pb_s": delta_pb,
                    "vmin_diff_vs_rival_kmh": vmin_diff,
                }
            )
        return records

    @property
    def current_player_sector_idx(self) -> int | None:
        return self.player._active.idx if self.player._active is not None else None

    def build_live_records(self) -> list[dict[str, Any]]:
        """Construye registros en vivo: combina tramos ya cerrados de la vuelta actual con la vuelta anterior."""
        seg_len = self.track_length_m / self.num_sectors
        records: list[dict[str, Any]] = []
        for idx in range(1, self.num_sectors + 1):
            in_current = idx in self.player.current_lap_segments
            p_seg = (
                self.player.current_lap_segments.get(idx)
                or self.player.last_completed_lap.get(idx)
            )
            if p_seg is None:
                continue
            b_seg = self.player.best_segments.get(idx)
            r_seg = (
                self.rival.current_lap_segments.get(idx)
                or self.rival.last_completed_lap.get(idx)
                or self.rival.best_segments.get(idx)
            )

            delta_pb = round(p_seg["dt_s"] - b_seg["dt_s"], 3) if b_seg is not None else None
            delta_rival = round(p_seg["dt_s"] - r_seg["dt_s"], 3) if r_seg is not None else None
            vmin_diff = (
                round(p_seg["v_min_kmh"] - r_seg["v_min_kmh"], 1)
                if r_seg is not None
                else None
            )

            records.append(
                {
                    "minisector_idx": idx,
                    "dist_start_m": round((idx - 1) * seg_len, 1),
                    "dist_end_m": round(idx * seg_len, 1),
                    "player_dt_s": p_seg["dt_s"],
                    "player_vmin_kmh": p_seg["v_min_kmh"],
                    "player_vmax_kmh": p_seg["v_max_kmh"],
                    "rival_dt_s": r_seg["dt_s"] if r_seg is not None else None,
                    "rival_vmin_kmh": r_seg["v_min_kmh"] if r_seg is not None else None,
                    "delta_vs_rival_s": delta_rival,
                    "delta_vs_pb_s": delta_pb,
                    "vmin_diff_vs_rival_kmh": vmin_diff,
                    "is_current_lap": in_current,
                }
            )
        return records

    def get_summary(self) -> dict[str, Any]:
        """Devuelve resumen con peor tramo contra el rival y contra tu propia PB."""
        records = self.build_lap_records()
        with_rival = [r for r in records if r["delta_vs_rival_s"] is not None]
        with_pb = [r for r in records if r["delta_vs_pb_s"] is not None]

        worst_rival = max(with_rival, key=lambda r: r["delta_vs_rival_s"]) if with_rival else None
        worst_pb = max(with_pb, key=lambda r: r["delta_vs_pb_s"]) if with_pb else None

        return {
            "num_sectors": self.num_sectors,
            "track_length_m": round(self.track_length_m, 1),
            "minisectors": records,
            "worst_vs_rival": worst_rival,
            "worst_vs_pb": worst_pb,
        }
