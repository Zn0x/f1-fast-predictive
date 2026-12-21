"""Calibración y entrenamiento de un modelo XGBoost nativo de LMU usando tus vueltas reales en data/telemetry.db."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

from src.database import DEFAULT_DB_PATH, TelemetryDB

LMU_FORECAST_HORIZON = 3
LMU_NATIVE_FEATURES = [
    "LapNumber",
    "FrontWearPct",
    "RearWearPct",
    "MinWearPct",
    "FrontTempC",
    "RearTempC",
    "TrackTemp",
    "Rolling3LapDelta",
    "StintDeltaSlope",
]
LMU_NATIVE_TARGET = "TargetDeltaChange"


def _causal_p10(values: np.ndarray) -> np.ndarray:
    out = np.empty(len(values), dtype=float)
    hist: list[float] = []
    for i, v in enumerate(values):
        hist.append(float(v))
        out[i] = float(np.percentile(hist, 10))
    return out


def build_lmu_training_dataframe(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Extrae vueltas limpias de LMU con desgaste/temperatura real desde telemetry.db y arma features causales."""
    db = TelemetryDB(db_path)
    try:
        rows = db.get_laps_export_rows(valid_only=True)
    finally:
        db.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Filtrar sesiones de LMU con lectura real de desgaste
    df = df[df["sim"].fillna("").str.upper().str.contains("LMU")].copy()
    if df.empty:
        return pd.DataFrame()

    df["FrontWearPct"] = df[["fl_wear_pct", "fr_wear_pct"]].mean(axis=1)
    df["RearWearPct"] = df[["rl_wear_pct", "rr_wear_pct"]].mean(axis=1)
    df["MinWearPct"] = df[["fl_wear_pct", "fr_wear_pct", "rl_wear_pct", "rr_wear_pct"]].min(axis=1)
    df["FrontTempC"] = df[["fl_temp_c", "fr_temp_c"]].mean(axis=1)
    df["RearTempC"] = df[["rl_temp_c", "rr_temp_c"]].mean(axis=1)
    df["TrackTemp"] = df["track_temp"].fillna(25.0)
    df["LapNumber"] = df["lap_number"].astype(int)

    df = df.dropna(subset=["lap_time_s", "FrontWearPct", "RearWearPct", "MinWearPct"]).copy()
    if df.empty:
        return pd.DataFrame()

    df = df.sort_values(["session_id", "LapNumber", "lap_id"]).reset_index(drop=True)

    # Base pace causal por sesión
    base_paces = []
    for _, grp in df.groupby("session_id", sort=False):
        bp = _causal_p10(grp["lap_time_s"].to_numpy(dtype=float))
        base_paces.append(pd.Series(bp, index=grp.index))
    df["SessionBasePace"] = pd.concat(base_paces).sort_index()
    df["DeltaToBasePace"] = df["lap_time_s"] - df["SessionBasePace"]
    df = df[(df["DeltaToBasePace"] >= -1.5) & (df["DeltaToBasePace"] <= 5.0)].copy()

    grp = df.groupby("session_id", sort=False)
    df["Rolling3LapDelta"] = grp["DeltaToBasePace"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    df["StintDeltaSlope"] = grp["Rolling3LapDelta"].diff(2).fillna(0.0)

    # Alinear target exactamente a LapNumber + 3 dentro de la misma sesión
    future = df[["session_id", "LapNumber", "Rolling3LapDelta"]].copy()
    future["LapNumber"] = future["LapNumber"] - LMU_FORECAST_HORIZON
    future = future.rename(columns={"Rolling3LapDelta": "TargetFutureDelta"})

    merged = df.merge(future, on=["session_id", "LapNumber"], how="inner")
    merged[LMU_NATIVE_TARGET] = merged["TargetFutureDelta"] - merged["Rolling3LapDelta"]
    merged["FrontTempC"] = merged["FrontTempC"].fillna(merged["FrontTempC"].median() if merged["FrontTempC"].notna().any() else 85.0)
    merged["RearTempC"] = merged["RearTempC"].fillna(merged["RearTempC"].median() if merged["RearTempC"].notna().any() else 85.0)

    return merged.dropna(subset=LMU_NATIVE_FEATURES + [LMU_NATIVE_TARGET]).reset_index(drop=True)


def calibrate_lmu_model(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    model_dir: str | Path = "models",
    min_rows: int = 80,
) -> dict[str, Any]:
    """Entrena models/xgb_lmu_native_v1.json cuando haya suficientes vueltas limpias de LMU."""
    df = build_lmu_training_dataframe(db_path=db_path)
    n_rows = int(len(df))
    n_sessions = int(df["session_id"].nunique()) if not df.empty else 0

    if n_rows < min_rows or n_sessions < 2:
        msg = (
            f"Datos insuficientes para calibrar modelo nativo LMU: "
            f"{n_rows}/{min_rows} filas válidas en {n_sessions} sesiones (mínimo 2 sesiones)."
        )
        print(f"[LMU Calibration] {msg}")
        return {
            "status": "insufficient_data",
            "rows_available": n_rows,
            "rows_required": min_rows,
            "sessions_available": n_sessions,
            "message": msg,
        }

    # Validación Leave-One-Session-Out
    sessions = sorted(df["session_id"].unique().tolist())
    all_true_abs: list[np.ndarray] = []
    all_pred_abs: list[np.ndarray] = []

    for test_sid in sessions:
        train_df = df[df["session_id"] != test_sid]
        test_df = df[df["session_id"] == test_sid]
        if train_df.empty or test_df.empty:
            continue
        cv_model = xgb.XGBRegressor(
            n_estimators=80,
            learning_rate=0.04,
            max_depth=3,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42,
        )
        cv_model.fit(train_df[LMU_NATIVE_FEATURES], train_df[LMU_NATIVE_TARGET], verbose=False)
        pred_inc = cv_model.predict(test_df[LMU_NATIVE_FEATURES])
        all_true_abs.append(test_df["TargetFutureDelta"].to_numpy(dtype=float))
        all_pred_abs.append(test_df["Rolling3LapDelta"].to_numpy(dtype=float) + pred_inc)

    y_true = np.concatenate(all_true_abs)
    y_pred = np.concatenate(all_pred_abs)
    mae = round(float(mean_absolute_error(y_true, y_pred)), 4)
    rmse = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4)
    r2 = round(float(r2_score(y_true, y_pred)), 4)

    final_model = xgb.XGBRegressor(
        n_estimators=80,
        learning_rate=0.04,
        max_depth=3,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
    )
    final_model.fit(df[LMU_NATIVE_FEATURES], df[LMU_NATIVE_TARGET], verbose=False)

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = "xgb_lmu_native_v1.json"
    model_path = out_dir / model_file
    final_model.save_model(str(model_path))

    metadata = {
        "status": "trained",
        "model_version": "lmu_native_v1",
        "model_file": model_file,
        "target_mode": "incremental",
        "features": LMU_NATIVE_FEATURES,
        "target": LMU_NATIVE_TARGET,
        "rows_used": n_rows,
        "sessions_used": n_sessions,
        "loso_cv_mae_seconds": mae,
        "loso_cv_rmse_seconds": rmse,
        "loso_cv_r2": r2,
    }
    meta_path = out_dir / "lmu_model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"[LMU Calibration OK] Modelo nativo guardado en {model_path} | "
        f"Filas: {n_rows} ({n_sessions} sesiones) | LOSO-CV MAE: {mae:.4f}s | R²: {r2:.4f}"
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibra y entrena un modelo XGBoost nativo de LMU usando data/telemetry.db."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Ruta a telemetry.db")
    parser.add_argument("--model-dir", default="models", help="Carpeta donde guardar el modelo")
    parser.add_argument("--min-rows", type=int, default=80, help="Mínimo de filas válidas para entrenar")
    args = parser.parse_args(argv)

    calibrate_lmu_model(db_path=args.db, model_dir=args.model_dir, min_rows=args.min_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
