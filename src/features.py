import pandas as pd
import numpy as np

FUEL_START_KG = 110.0
FUEL_EFFECT_SEC_PER_KG = 0.033
FORECAST_HORIZON = 3  # Predecir degradación a 3 vueltas vista

def build_features(input_path: str = 'data/processed/f1_laps_dataset.parquet',
                   output_path: str = 'data/processed/f1_features_dataset.parquet') -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    df = df.sort_values(['Year', 'GrandPrix', 'Driver', 'LapNumber']).reset_index(drop=True)

    # 1. Corrección por combustible
    df['RaceProgress'] = df['LapNumber'] / df['TotalRaceLaps']
    df['FuelRemainingKg'] = FUEL_START_KG * (1.0 - df['RaceProgress']).clip(lower=0.0)
    df['FuelBurnedKg'] = FUEL_START_KG - df['FuelRemainingKg']
    df['FuelCorrectedLapTime'] = df['LapTimeSeconds'] + (df['FuelBurnedKg'] * FUEL_EFFECT_SEC_PER_KG)

    # 2. Ritmo base por piloto y carrera (Percentil 10)
    base_pace = (
        df.groupby(['Year', 'GrandPrix', 'Driver'])['FuelCorrectedLapTime']
        .quantile(0.10)
        .reset_index()
        .rename(columns={'FuelCorrectedLapTime': 'DriverBasePace'})
    )
    df = df.merge(base_pace, on=['Year', 'GrandPrix', 'Driver'], how='left')

    # 3. Delta actual respecto al ritmo base
    df['DeltaToBasePace'] = df['FuelCorrectedLapTime'] - df['DriverBasePace']
    df = df[(df['DeltaToBasePace'] >= -0.5) & (df['DeltaToBasePace'] <= 4.5)].copy()

    # 4. Variables físicas de neumático y clima
    compound_map = {'SOFT': 1, 'MEDIUM': 2, 'HARD': 3}
    df['CompoundHardness'] = df['Compound'].map(compound_map)
    df['TyreLifeSquared'] = df['TyreLife'] ** 2
    df['ThermalStress'] = df['TrackTemp'] * df['TyreLife'] / df['CompoundHardness']

    # 5. Suavizado temporal dentro del stint (filtra ruido de tráfico/succión)
    stint_group = df.groupby(['Year', 'GrandPrix', 'Driver', 'Stint'])
    df['Rolling3LapDelta'] = stint_group['DeltaToBasePace'].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    df['StintDeltaSlope'] = stint_group['Rolling3LapDelta'].diff(2).fillna(0.0)

    # 6. Nuevo Target: ¿Cuánto tiempo vamos a perder dentro de 3 vueltas en este mismo stint?
    df['FutureTyreLife'] = df['TyreLife'] + FORECAST_HORIZON
    df['FutureTyreLifeSquared'] = df['FutureTyreLife'] ** 2
    df['TargetFutureDelta'] = stint_group['Rolling3LapDelta'].shift(-FORECAST_HORIZON)

    # Descartar las últimas 3 vueltas de cada stint donde no conocemos el futuro real
    df = df.dropna(subset=['TargetFutureDelta']).copy()

    df.to_parquet(output_path, index=False)
    print(f"Dataset v2 guardado en: {output_path}")
    print(f"Filas válidas para predicción a +{FORECAST_HORIZON} vueltas: {len(df)}")
    return df

if __name__ == '__main__':
    build_features()