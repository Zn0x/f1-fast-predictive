"""Feature engineering v3 sin data leakage (base pace causal, target incremental alineado por LapNumber + 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

FUEL_START_KG = 110.0
FUEL_EFFECT_SEC_PER_KG = 0.033
FORECAST_HORIZON = 3  # Predecir caída de ritmo exactamente a +3 vueltas reales

FEATURES_V3 = [
    "CompoundHardness",
    "TyreLife",
    "Stint",
    "RaceProgress",
    "TrackTemp",
    "TempDelta",
    "ThermalStress",
    "Rolling3LapDelta",
    "StintDeltaSlope",
    "StintDeltaAccel",
]
TARGET_V3 = "TargetDeltaChange"


def _compute_causal_base_pace(group_series: pd.Series, lap_numbers: pd.Series) -> pd.Series:
    """
    Calcula el Percentil 10 de FuelCorrectedLapTime de forma estrictamente causal
    (solo usando vueltas <= vuelta actual, ignorando vuelta 1 si ya hay vueltas >= 2),
    replicando exactamente el comportamiento online de src/api.py.
    """
    values = group_series.to_numpy(dtype=float)
    laps = lap_numbers.to_numpy(dtype=int)
    out = np.empty(len(values), dtype=float)
    clean_history: list[float] = []

    for idx, (val, lap_n) in enumerate(zip(values, laps)):
        if lap_n > 1:
            clean_history.append(val)
        if clean_history:
            out[idx] = float(np.percentile(clean_history, 10))
        else:
            out[idx] = val

    return pd.Series(out, index=group_series.index)


def build_features(
    input_path: str = "data/processed/f1_laps_dataset.parquet",
    output_path: str = "data/processed/f1_features_dataset_v3.parquet",
) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)

    # 1. Corrección por combustible (sin colinealidad redundante en features finales)
    df["RaceProgress"] = (df["LapNumber"] / df["TotalRaceLaps"]).clip(0.0, 1.0)
    fuel_remaining_kg = FUEL_START_KG * (1.0 - df["RaceProgress"]).clip(lower=0.0)
    fuel_burned_kg = FUEL_START_KG - fuel_remaining_kg
    df["FuelCorrectedLapTime"] = df["LapTimeSeconds"] + (fuel_burned_kg * FUEL_EFFECT_SEC_PER_KG)

    # 2. Ritmo base CAUSAL (expanding P10 solo con vueltas pasadas -> elimina data leakage)
    base_pace_parts = []
    for _, grp in df.groupby(["Year", "GrandPrix", "Driver"], sort=False):
        base_pace_parts.append(_compute_causal_base_pace(grp["FuelCorrectedLapTime"], grp["LapNumber"]))
    df["DriverBasePace"] = pd.concat(base_pace_parts).sort_index()

    # 3. Delta actual respecto al ritmo base causal y filtrado de outliers extremos
    df["DeltaToBasePace"] = df["FuelCorrectedLapTime"] - df["DriverBasePace"]
    df = df[(df["DeltaToBasePace"] >= -1.0) & (df["DeltaToBasePace"] <= 4.5)].copy()

    # 4. Variables físicas limpias (sin copias monótonas redundantes de TyreLife)
    compound_map = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}
    df["CompoundHardness"] = df["Compound"].str.upper().map(compound_map)
    df = df.dropna(subset=["CompoundHardness"]).copy()
    df["CompoundHardness"] = df["CompoundHardness"].astype(int)

    df["TempDelta"] = df["TrackTemp"] - df["AirTemp"]
    df["ThermalStress"] = (df["TrackTemp"] * df["TyreLife"]) / df["CompoundHardness"]

    # 5. Suavizado temporal, pendiente y aceleración dentro del stint
    stint_keys = ["Year", "GrandPrix", "Driver", "Stint"]
    stint_group = df.groupby(stint_keys, sort=False)

    df["Rolling3LapDelta"] = stint_group["DeltaToBasePace"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    df["StintDeltaSlope"] = stint_group["Rolling3LapDelta"].diff(2).fillna(0.0)
    df["StintDeltaAccel"] = stint_group["StintDeltaSlope"].diff(1).fillna(0.0)

    # 6. Target alineado EXACTAMENTE por LapNumber + FORECAST_HORIZON (evita saltos por vueltas filtradas)
    future_lookup = df[stint_keys + ["LapNumber", "Rolling3LapDelta"]].copy()
    future_lookup["LapNumber"] = future_lookup["LapNumber"] - FORECAST_HORIZON
    future_lookup = future_lookup.rename(columns={"Rolling3LapDelta": "TargetFutureDelta"})

    df = df.merge(future_lookup, on=stint_keys + ["LapNumber"], how="inner")

    # 7. Target incremental: caída de ritmo adicional en las próximas 3 vueltas
    df[TARGET_V3] = df["TargetFutureDelta"] - df["Rolling3LapDelta"]
    df = df.dropna(subset=FEATURES_V3 + [TARGET_V3, "TargetFutureDelta"]).copy()

    df.to_parquet(output_path, index=False)
    print(f"Dataset v3 guardado en: {output_path}")
    print(f"Filas válidas alineadas exactamente a +{FORECAST_HORIZON} vueltas: {len(df)}")
    return df


if __name__ == "__main__":
    build_features()
