import os
import fastf1
import pandas as pd

# 1. Configurar caché local
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
fastf1.Cache.configure(cache_dir='data/raw')

# Lista de Grandes Premios secos (Año, Circuito) para armar el dataset base
RACES = [
    (2024, 'Bahrain'),
    (2024, 'Suzuka'),
    (2024, 'Barcelona'),
    (2024, 'Silverstone'),
    (2024, 'Monza'),
]

def load_and_clean_race(year: int, gp: str) -> pd.DataFrame:
    print(f"Procesando {year} - {gp}...")
    session = fastf1.get_session(year, gp, 'R')
    session.load(telemetry=False, weather=True)

    # Filtrar vueltas rápidas (descarta Safety Car, VSC, boxes y outliers > 107%)
    laps = session.laps.pick_quicklaps().copy()
    
    # Asegurar bandera verde estricta (TrackStatus == '1') y compuestos secos
    laps = laps[laps['TrackStatus'] == '1']
    laps = laps[laps['Compound'].isin(['SOFT', 'MEDIUM', 'HARD'])]

    # Unir datos meteorológicos por vuelta (temperatura de pista y aire)
    weather = laps.get_weather_data().reset_index(drop=True)
    laps = laps.reset_index(drop=True)
    laps['TrackTemp'] = weather['TrackTemp']
    laps['AirTemp'] = weather['AirTemp']

    # Seleccionar columnas relevantes
    cols = [
        'Driver', 'Team', 'LapNumber', 'LapTime', 
        'Sector1Time', 'Sector2Time', 'Sector3Time',
        'Compound', 'TyreLife', 'Stint', 'TrackTemp', 'AirTemp'
    ]
    df = laps[cols].copy()

    # Convertir Timedeltas a segundos (float)
    df['LapTimeSeconds'] = df['LapTime'].dt.total_seconds()
    df['Sector1Seconds'] = df['Sector1Time'].dt.total_seconds()
    df['Sector2Seconds'] = df['Sector2Time'].dt.total_seconds()
    df['Sector3Seconds'] = df['Sector3Time'].dt.total_seconds()

    # Eliminar filas con nulos en tiempos clave
    df = df.dropna(subset=['LapTimeSeconds', 'TyreLife', 'Compound'])

    # Metadatos de contexto de la carrera
    df['Year'] = year
    df['GrandPrix'] = gp
    df['TotalRaceLaps'] = session.total_laps

    # Eliminar columnas Timedelta originales
    df = df.drop(columns=['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time'])
    
    return df

def build_dataset():
    all_races = []
    for year, gp in RACES:
        try:
            race_df = load_and_clean_race(year, gp)
            all_races.append(race_df)
        except Exception as e:
            print(f"Error cargando {year} {gp}: {e}")

    full_df = pd.concat(all_races, ignore_index=True)
    output_path = 'data/processed/f1_laps_dataset.parquet'
    full_df.to_parquet(output_path, index=False)
    
    print("\n--- Dataset generado con éxito ---")
    print(f"Archivo: {output_path}")
    print(f"Total de vueltas limpias: {len(full_df)}")
    print(f"Circuitos incluidos: {full_df['GrandPrix'].unique().tolist()}")

if __name__ == '__main__':
    build_dataset()