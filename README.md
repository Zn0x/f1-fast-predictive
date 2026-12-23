# F1 / LMU Predictive Race Engineer

Ingeniero de pista virtual en tiempo real, motor de estrategia de carrera y plataforma de telemetría para simracing (**Le Mans Ultimate**, **Crew Chief V4** y replay de **Fórmula 1 / FastF1**).

Combina **Machine Learning (XGBoost v3)**, lectura directa de memoria compartida (`LMU_Data`), **overlays transparentes PyQt6**, radio de voz priorizada, persistencia local en **SQLite**, **dashboard web offline** y exportación directa a **CSV / Excel (`.xlsx`)** lista para SQL, Power BI y Looker Studio.

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    LMU["LMU SharedMem (LMU_Data)"] -->|mmap 320KB| TM["TireMonitor (src/tire_monitor.py)"]
    TM --> RE["Race Engineer (src/race_engineer.py)"]
    TM --> TOV["Overlay Neumáticos (PyQt6)"]
    TM --> SOV["Overlay Setup AUTO (PyQt6)"]
    RE --> TAC["TacticalVoiceAdvisor (rival en clase)"]
    RE --> TTS["Radio de Voz Priorizada (pyttsx3 / LLM opc.)"]

    CC["CrewChiefV4 (F1PredictiveEngineer.cs)"] -->|HTTP JSON| API["FastAPI (src/api.py)"]
    SIM["Replay F1 (src/live_sim.py)"] -->|HTTP JSON| API
    RE -->|HTTP JSON| API

    API --> STRAT["XGBoost v3 + Estrategia 0/1/2 Paradas"]
    API --> FUEL["Fuel Calculator (consumo limpio móvil)"]
    API --> SETUP["Setup Advisor (Electrónica + Aero)"]
    API --> DB["SQLite (data/telemetry.db)"]

    DB --> DASH["Dashboard Web (/dashboard)"]
    DB --> EXP["Export BI (.csv / .xlsx multi-hoja)"]
```

---

## Funcionalidades Principales

### 1. Predicción de Degradación ML v3 (`src/features.py`, `src/train.py`, `src/strategy.py`)
- **Sin data leakage:** `DriverBasePace` estrictamente causal (percentil 10 *expanding* solo con vueltas pasadas) alineado con inferencia online.
- **Target incremental exacto:** alineación por `LapNumber + 3` prediciendo el incremento de caída de ritmo (`TargetDeltaChange`), evitando sobreajuste por persistencia.
- **10 features físicas limpias:** `CompoundHardness`, `TyreLife`, `Stint`, `RaceProgress`, `TrackTemp`, `TempDelta`, `ThermalStress`, `Rolling3LapDelta`, `StintDeltaSlope`, `StintDeltaAccel`.
- **Validación Leave-One-GP-Out CV (5 GPs 2024):**
  - **MAE global (+3 vueltas):** `0.3047 s` | **RMSE:** `0.4010 s` | **R² nivel:** `0.5770` (38 árboles regularizados).
- **Calibración nativa LMU (`src/calibrate_lmu_model.py`):** entrena `models/xgb_lmu_native_v1.json` con tu propio desgaste físico real (`FL/FR/RL/RR`) acumulado en `data/telemetry.db`.

### 2. Estrategia de Paradas, Combustible y Setup (`src/strategy.py`, `src/fuelcalculator.py`, `src/setup_advisor.py`)
- **Simulación de carrera restante:** compara **0 vs 1 vs 2 paradas**, calcula ventana óptima de pit, detecta **tire cliff** (pendiente + aceleración + desgaste físico) y evalúa **undercut** considerando tráfico detrás.
- **Combustible limpio:** media móvil de las últimas 5 vueltas limpias descartando `in_lap`, `out_lap`, `FCY/SC` y outliers > 107%, con capacidad real de tanque (`mFuelCapacity`) y evaluación de ganancia neta de Lift & Coast.
- **Asesor de Setup (Electrónica + Aerodinámica):** sugiere ajustes de **TC / TC Slip**, **ABS / Brake Bias**, **Engine Map** y **Ala Trasera** según el perfil aero del circuito y el balance de desgaste/temperatura delantero vs trasero, diferenciado para **Práctica**, **Qualy** y **Carrera**.

### 3. Tiempo Real en Le Mans Ultimate (`src/tire_monitor.py`, `src/race_engineer.py`, `src/tactical_advisor.py`)
- Lectura thread-safe de `LMU_Data`: desgaste real (`mWear`), temperaturas (`°C`), sectores (`S1/S2/S3`), combustible y capacidad real, `mTrackTemp`, `mAmbientTemp`, duración real de sesión (`mEndET`/`mMaxLaps`) y detección automática de **FCY / Safety Car** (`mYellowFlagState`).
- **Detección automática de sesión (`AUTO`):** lee `rF2ScoringInfo.mSession` (`PRACTICE`, `QUALY`, `WARMUP`, `RACE`) y actualiza en vivo tanto el overlay como las reglas de radio sin pasar flags manuales.
- **Tácticas con rival de la misma clase:** filtra por `mVehicleClass` para detectar acercamiento (`-1 TC`), aire sucio (`Brake Bias -0.5%` / undercut), entrada a boxes del rival (box inmediato vs overcut de 2 vueltas) y **pérdida exacta por sector y curva/mini-sector** (`src/minisector_analyzer.py`: 12 tramos por vuelta comparando tiempo de paso y velocidad mínima en vértice `Vmin` contra tu PB y el rival de adelante) con cooldowns y cola de voz priorizada.
- **Overlays PyQt6 (`src/tire_overlay.py`, `src/setup_overlay.py`):** ventanas transparentes, *always-on-top* y *click-through* compartiendo el mismo lector `TireMonitor`.

### 4. Persistencia SQLite, Dashboard Post-Tanda y Exportación BI (`src/database.py`, `src/dashboard.py`, `src/export_data.py`)
- Base local `data/telemetry.db` (modo `WAL`, thread-safe) con tablas `sessions`, `laps` (sectores `S1/S2/S3`, desgaste/temp por rueda y flags de validez) y `minisectors` (tramos/curvas vs PB y rival).
- **Dashboard web 100% offline** en `http://127.0.0.1:8000/dashboard`: KPIs (PB, vuelta teórica, ganancia potencial), evolución de tiempos, barras de delta por sector y **por tramo/curva (`Vmin` propia vs rival)**, curvas de desgaste de las 4 gomas y setup recomendado.
- **Exportación para SQL, Power BI y Looker Studio:**
  - `telemetry_laps.csv` y `telemetry_minisectors.csv` (UTF-8 BOM con columnas calculadas `delta_to_pb_s`, `delta_s1/s2/s3_s`, promedios delantero/trasero y deltas por curva).
  - `telemetry_report.xlsx` en **modelo estrella de 4 hojas**: `Laps_Fact`, `Sessions_Dim`, `Track_Car_Summary` y `MiniSectors_Fact`.
  - Pack de práctica listo en `docs/sql_bi_queries.sql` con consultas SQL (CTEs y Window Functions), medidas **DAX** para Power BI y campos calculados para Looker Studio.

---

## Instalación

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

---

## Uso Rápido

### 1. En vivo con Le Mans Ultimate (Voz + Overlays + API + Dashboard)
Hacé doble clic en `start_engineer.bat` o ejecutá:
```powershell
.\venv\Scripts\python.exe -m src.race_engineer --overlay
```
*(Detecta automáticamente `PRACTICE` / `QUALY` / `RACE`. Opcionalmente podés forzar modo con `--qualy`, `--race` o `--practice`.)*

### 2. Probar offline con replay real de F1 (`live_sim.py`)
```powershell
# Terminal 1: levantar API
.\venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# Terminal 2: correr replay (Monza - LEC)
.\venv\Scripts\python.exe -m src.live_sim
```

### 3. Dashboard y Exportación a CSV / Excel (Power BI / Looker Studio / SQL)
- **Dashboard en navegador:** `http://127.0.0.1:8000/dashboard`
- **Exportar directo desde consola a `data/exports/`:**
  ```powershell
  .\venv\Scripts\python.exe -m src.export_data --format both --out-dir data/exports
  ```

### 4. Reentrenar ML v3 o calibrar modelo nativo de LMU
```powershell
# Pipeline F1 v3 (features causales + LOGO-CV)
.\venv\Scripts\python.exe -m src.train

# Calibración nativa con tus vueltas reales de LMU en data/telemetry.db
.\venv\Scripts\python.exe -m src.calibrate_lmu_model
```

### 5. Correr la suite de tests (64 tests unitarios)
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Endpoints de la API (`http://127.0.0.1:8000`)

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado de la API, modelo XGBoost y SQLite |
| `POST` | `/reset` | Reinicia memoria de sesión y abre sesión en SQLite |
| `POST` | `/lap` | Registra vuelta, evalúa estrategia 0/1/2 paradas y devuelve deltas de sector |
| `GET` | `/pace-summary` | Promedio recortado de tiempos y consumo limpio móvil |
| `GET` | `/fuel-plan` | Cálculo de combustible Qualy/Carrera (Push vs Lift & Coast) |
| `GET` | `/delta/{track_name}` | PB, vuelta teórica (`best_s1 + best_s2 + best_s3`) y deltas por sector |
| `GET` | `/minisectors/{track_name}` | Desglose por tramo/curva (mini-sectores) vs rival de adelante y PB (`Vmin`) |
| `GET` | `/setup-advice/{track_name}` | Recomendaciones de Electrónica y Aerodinámica (`QUALY` / `RACE` / `PRACTICE`) |
| `GET` | `/sessions` | Listado de sesiones registradas en SQLite |
| `GET` | `/dashboard` | Dashboard web post-tanda (HTML/SVG offline) |
| `GET` | `/export/csv` | Descarga `telemetry_laps.csv` enriquecido para BI |
| `GET` | `/export/minisectors-csv` | Descarga `telemetry_minisectors.csv` (tramos/curvas vs rival) |
| `GET` | `/export/xlsx` | Descarga `telemetry_report.xlsx` (`Laps_Fact`, `Sessions_Dim`, `Track_Car_Summary`, `MiniSectors_Fact`) |

---

## Estructura del Repositorio

```text
├── F1PredictiveEngineer.cs      # Plugin C# endurecido para Crew Chief V4
├── start_engineer.bat           # Lanzador rápido (Voz + Overlays + Dashboard)
├── docs/
│   └── sql_bi_queries.sql       # Consultas SQL, medidas DAX (Power BI) y Looker Studio
├── models/
│   ├── xgb_tyre_degradation_v3.json
│   ├── model_metadata.json
│   └── feature_importance_v3.png
├── src/
│   ├── api.py                   # API FastAPI thread-safe + endpoints BI/Dashboard
│   ├── calibrate_lmu_model.py   # Calibración nativa XGBoost sobre vueltas LMU
│   ├── crewchief_bridge.py      # Puente liviano en consola LMU -> API
│   ├── dashboard.py             # Dashboard web post-tanda (offline)
│   ├── database.py              # Persistencia SQLite (sessions, laps, sectores)
│   ├── export_data.py           # Exportador CSV y XLSX multi-hoja (BI)
│   ├── features.py              # Feature engineering causal v3 (sin leakage)
│   ├── fuelcalculator.py        # Consumo limpio móvil y estrategia de tanque
│   ├── ingestion.py             # Descarga y limpieza de vueltas FastF1
│   ├── live_sim.py              # Replay de carrera contra la API
│   ├── minisector_analyzer.py   # Analizador de 12 mini-sectores/curvas vs rival y PB
│   ├── race_engineer.py         # Orquestador en vivo (radio priorizada + LMU)
│   ├── setup_advisor.py         # Motor de recomendaciones de Electrónica y Aero
│   ├── setup_overlay.py         # Overlay transparente PyQt6 de Setup (AUTO)
│   ├── strategy.py              # Inferencia XGBoost + 0/1/2 paradas + cliff/undercut
│   ├── tactical_advisor.py      # Reglas tácticas en vivo con rival de clase
│   ├── tire_monitor.py          # Lector unificado thread-safe de LMU_Data
│   ├── tire_overlay.py          # Overlay transparente PyQt6 de neumáticos
│   └── train.py                 # Entrenamiento v3 con Leave-One-GP-Out CV
└── tests/                       # 64 tests unitarios y de integración
```
