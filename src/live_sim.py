import time
import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000"


def _optional_float(val) -> float | None:
    if pd.isna(val):
        return None
    f = float(val)
    return f if f > 0 else None


def simulate_live_race(
    gp_name: str = "Monza",
    driver: str = "LEC",
    delay_seconds: float = 0.3,
    api_url: str = API_URL,
):
    df = pd.read_parquet("data/processed/f1_laps_dataset.parquet")
    race_df = df[(df["GrandPrix"] == gp_name) & (df["Driver"] == driver)].sort_values("LapNumber")
    if race_df.empty:
        raise ValueError(f"No hay vueltas para {gp_name} ({driver}) en f1_laps_dataset.parquet")

    car_name = str(race_df.iloc[0]["Team"])
    first_compound = str(race_df.iloc[0]["Compound"])
    first_track_temp = float(race_df.iloc[0]["TrackTemp"])

    with requests.Session() as session:
        # 0. Verificar salud del servidor
        health = session.get(f"{api_url}/health", timeout=5.0)
        health.raise_for_status()

        # 1. Reiniciar la memoria del servidor y crear sesión en SQLite
        reset_resp = session.post(
            f"{api_url}/reset",
            json={
                "sim": "F1_FastF1",
                "track_name": gp_name,
                "car_name": car_name,
                "compound": first_compound,
                "track_temp": first_track_temp,
            },
            timeout=5.0,
        )
        reset_resp.raise_for_status()
        print(f"=== INICIANDO SIMULACIÓN EN VIVO: {gp_name} ({driver} - {car_name}) ===\n")

        for _, row in race_df.iterrows():
            payload = {
                "lap_number": int(row["LapNumber"]),
                "total_laps": int(row["TotalRaceLaps"]),
                "lap_time_seconds": float(row["LapTimeSeconds"]),
                "compound": str(row["Compound"]),
                "tyre_life": int(row["TyreLife"]),
                "stint": int(row["Stint"]),
                "track_temp": float(row["TrackTemp"]),
                "air_temp": float(row["AirTemp"]),
                "sim": "F1_FastF1",
                "track_name": gp_name,
                "car_name": car_name,
                "s1_seconds": _optional_float(row.get("Sector1Seconds")),
                "s2_seconds": _optional_float(row.get("Sector2Seconds")),
                "s3_seconds": _optional_float(row.get("Sector3Seconds")),
            }

            response = session.post(f"{api_url}/lap", json=payload, timeout=5.0)
            response.raise_for_status()
            res = response.json()
            strat = res["strategy"]
            sd = res.get("sector_deltas", {})
            worst_sec = sd.get("worst_sector")
            worst_loss = sd.get("worst_sector_loss_s")
            sec_txt = (
                f" | Peor sec: {worst_sec} ({worst_loss:+.3f}s)"
                if worst_sec is not None and worst_loss is not None
                else ""
            )
            stops_txt = f"Stops:{strat.get('RecommendedStops')} Opt:{strat.get('OptimalPitLap')}"

            print(
                f"Vuelta {strat['Lap']:>5} | {strat['Tyre']:<18} | "
                f"Tiempo: {payload['lap_time_seconds']:6.3f}s | "
                f"Delta +3v: {strat['PredictedDelta_Plus3']:+6.3f}s | "
                f"{stops_txt:<16}{sec_txt} | "
                f"Ingeniero: {strat['Decision']}"
            )
            if delay_seconds > 0:
                time.sleep(delay_seconds)

        # 2. Resumen final de mejores sectores y vuelta teórica desde SQLite
        delta_resp = session.get(
            f"{api_url}/delta/{gp_name}",
            params={"car_name": car_name},
            timeout=5.0,
        )
        delta_resp.raise_for_status()
        summary = delta_resp.json()
        print("\n=== RESUMEN SQLITE DE SECTORES Y DELTA ===")
        print(
            f"Circuito: {summary['track_name']} | Auto: {summary['car_name']} | "
            f"Vueltas válidas: {summary['total_valid_laps']}"
        )
        print(
            f"PB: {summary['pb_lap_s']}s | Teórica: {summary['theoretical_best_s']}s "
            f"(Ganancia potencial: {summary['potential_gain_s']}s)"
        )
        print(
            f"Mejores sectores -> S1: {summary['best_s1_s']}s | "
            f"S2: {summary['best_s2_s']}s | S3: {summary['best_s3_s']}s"
        )
        print(
            f"Última vuelta deltas -> {summary['sector_deltas_s']} | "
            f"Peor sector: {summary['worst_sector']} ({summary['worst_sector_loss_s']}s)"
        )


if __name__ == "__main__":
    simulate_live_race(gp_name="Monza", driver="LEC", delay_seconds=0.3)
