import time
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

def simulate_live_race(gp_name: str = "Monza", driver: str = "LEC", delay_seconds: float = 0.4):
    # 1. Reiniciar la memoria del servidor antes de largar
    requests.post(f"{API_URL}/reset")
    print(f"=== INICIANDO SIMULACIÓN EN VIVO: {gp_name} ({driver}) ===\n")

    # 2. Cargar vueltas limpias del piloto desde el dataset procesado
    df = pd.read_parquet("data/processed/f1_laps_dataset.parquet")
    race_df = df[(df["GrandPrix"] == gp_name) & (df["Driver"] == driver)].sort_values("LapNumber")

    for _, row in race_df.iterrows():
        payload = {
            "lap_number": int(row["LapNumber"]),
            "total_laps": int(row["TotalRaceLaps"]),
            "lap_time_seconds": float(row["LapTimeSeconds"]),
            "compound": str(row["Compound"]),
            "tyre_life": int(row["TyreLife"]),
            "stint": int(row["Stint"]),
            "track_temp": float(row["TrackTemp"]),
            "air_temp": float(row["AirTemp"])
        }

        response = requests.post(f"{API_URL}/lap", json=payload)
        res = response.json()
        strat = res["strategy"]

        print(
            f"Vuelta {strat['Lap']:>5} | {strat['Tyre']:<18} | "
            f"Tiempo: {payload['lap_time_seconds']:6.3f}s | "
            f"Delta +3v: {strat['PredictedDelta_Plus3']:+6.3f}s | "
            f"Ingeniero: {strat['Decision']}"
        )
        time.sleep(delay_seconds)

if __name__ == "__main__":
    simulate_live_race(gp_name="Monza", driver="LEC", delay_seconds=0.3)