"""Entrenamiento XGBoost v3 con target incremental y validación cruzada Leave-One-GP-Out (LOGO-CV)."""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

from src.features import FEATURES_V3, TARGET_V3, build_features

FEATURES = FEATURES_V3
TARGET = TARGET_V3


def _make_regressor() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.5,
        reg_lambda=3.0,
        random_state=42,
        early_stopping_rounds=30,
    )


def evaluate_logo_cv(df: pd.DataFrame) -> dict[str, Any]:
    """
    Validación cruzada Leave-One-GP-Out (LOGO-CV):
    Para cada GP de test, elige un GP distinto de validación (early stopping) y entrena en el resto.
    Reporta métricas tanto del incremento (+3v) como del nivel reconstruido (Rolling3LapDelta + pred).
    """
    gps = sorted(df["GrandPrix"].unique().tolist())
    if len(gps) < 3:
        raise ValueError("Se necesitan al menos 3 GPs distintos para ejecutar LOGO-CV con validación.")

    per_gp: dict[str, dict[str, float | int]] = {}
    all_true_inc: list[np.ndarray] = []
    all_pred_inc: list[np.ndarray] = []
    all_true_abs: list[np.ndarray] = []
    all_pred_abs: list[np.ndarray] = []
    best_iters: list[int] = []

    for idx, test_gp in enumerate(gps):
        val_gp = gps[(idx + 1) % len(gps)]
        train_df = df[~df["GrandPrix"].isin([test_gp, val_gp])]
        val_df = df[df["GrandPrix"] == val_gp]
        test_df = df[df["GrandPrix"] == test_gp]

        model = _make_regressor()
        model.fit(
            train_df[FEATURES],
            train_df[TARGET],
            eval_set=[(val_df[FEATURES], val_df[TARGET])],
            verbose=False,
        )

        pred_inc = model.predict(test_df[FEATURES])
        true_inc = test_df[TARGET].to_numpy(dtype=float)

        base_delta = test_df["Rolling3LapDelta"].to_numpy(dtype=float)
        pred_abs = base_delta + pred_inc
        true_abs = test_df["TargetFutureDelta"].to_numpy(dtype=float)

        mae_inc = float(mean_absolute_error(true_inc, pred_inc))
        rmse_inc = float(np.sqrt(mean_squared_error(true_inc, pred_inc)))
        r2_inc = float(r2_score(true_inc, pred_inc))

        mae_abs = float(mean_absolute_error(true_abs, pred_abs))
        rmse_abs = float(np.sqrt(mean_squared_error(true_abs, pred_abs)))
        r2_abs = float(r2_score(true_abs, pred_abs))

        best_iter = int(model.best_iteration) if model.best_iteration is not None else 100
        best_iters.append(best_iter)

        per_gp[test_gp] = {
            "val_gp": val_gp,
            "rows": int(len(test_df)),
            "best_iteration": best_iter,
            "mae_increment_s": round(mae_inc, 4),
            "rmse_increment_s": round(rmse_inc, 4),
            "r2_increment": round(r2_inc, 4),
            "mae_level_s": round(mae_abs, 4),
            "rmse_level_s": round(rmse_abs, 4),
            "r2_level": round(r2_abs, 4),
        }

        all_true_inc.append(true_inc)
        all_pred_inc.append(pred_inc)
        all_true_abs.append(true_abs)
        all_pred_abs.append(pred_abs)

    y_inc = np.concatenate(all_true_inc)
    p_inc = np.concatenate(all_pred_inc)
    y_abs = np.concatenate(all_true_abs)
    p_abs = np.concatenate(all_pred_abs)

    return {
        "gps_evaluated": gps,
        "overall_mae_increment_s": round(float(mean_absolute_error(y_inc, p_inc)), 4),
        "overall_rmse_increment_s": round(float(np.sqrt(mean_squared_error(y_inc, p_inc))), 4),
        "overall_r2_increment": round(float(r2_score(y_inc, p_inc)), 4),
        "overall_mae_level_s": round(float(mean_absolute_error(y_abs, p_abs)), 4),
        "overall_rmse_level_s": round(float(np.sqrt(mean_squared_error(y_abs, p_abs))), 4),
        "overall_r2_level": round(float(r2_score(y_abs, p_abs)), 4),
        "median_best_iteration": int(round(float(np.median(best_iters)))),
        "per_gp": per_gp,
    }


def train_model(
    data_path: str = "data/processed/f1_features_dataset_v3.parquet",
    model_dir: str = "models",
    rebuild_features_if_missing: bool = True,
) -> dict[str, Any]:
    os.makedirs(model_dir, exist_ok=True)
    if rebuild_features_if_missing and not os.path.exists(data_path):
        build_features(output_path=data_path)

    df = pd.read_parquet(data_path)

    # 1. Validación cruzada Leave-One-GP-Out sobre todos los circuitos disponibles
    logo_results = evaluate_logo_cv(df)

    print("=== VALIDACIÓN CRUZADA LEAVE-ONE-GP-OUT (ML v3) ===")
    for gp, metrics in logo_results["per_gp"].items():
        print(
            f"  {gp:<12} (val={metrics['val_gp']:<11}, n={metrics['rows']:>3}) | "
            f"MAE +3v: {metrics['mae_level_s']:.4f}s | RMSE: {metrics['rmse_level_s']:.4f}s | "
            f"R² nivel: {metrics['r2_level']:.4f} | R² inc: {metrics['r2_increment']:.4f}"
        )
    print(
        f"--- GLOBAL LOGO-CV ({len(logo_results['gps_evaluated'])} GPs) -> "
        f"MAE: {logo_results['overall_mae_level_s']:.4f}s | "
        f"RMSE: {logo_results['overall_rmse_level_s']:.4f}s | "
        f"R² nivel: {logo_results['overall_r2_level']:.4f} | "
        f"Iteración mediana: {logo_results['median_best_iteration']} ---"
    )

    # 2. Entrenar modelo final de producción con todos los GPs usando el número óptimo de árboles de LOGO-CV
    final_n_estimators = max(50, int(logo_results["median_best_iteration"]))
    final_model = xgb.XGBRegressor(
        n_estimators=final_n_estimators,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.5,
        reg_lambda=3.0,
        random_state=42,
    )
    final_model.fit(df[FEATURES], df[TARGET], verbose=False)

    model_file = "xgb_tyre_degradation_v3.json"
    model_path = os.path.join(model_dir, model_file)
    final_model.save_model(model_path)

    monza_metrics = logo_results["per_gp"].get("Monza", {})
    metadata = {
        "model_version": "v3",
        "model_file": model_file,
        "target_mode": "incremental",
        "features": FEATURES,
        "target": TARGET,
        "best_iteration": final_n_estimators,
        "mae_seconds": logo_results["overall_mae_level_s"],
        "rmse_seconds": logo_results["overall_rmse_level_s"],
        "r2": logo_results["overall_r2_level"],
        "monza_holdout_mae_seconds": monza_metrics.get("mae_level_s"),
        "monza_holdout_r2": monza_metrics.get("r2_level"),
        "logo_cv": logo_results,
    }
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    importance = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    plt.figure(figsize=(9, 5))
    importance.plot(kind="barh", color="#e10600")
    plt.title("Feature Importance v3 - Degradación Incremental a +3 Vueltas (XGBoost)")
    plt.xlabel("Importancia relativa (Gain)")
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, "feature_importance_v3.png"), dpi=150)
    plt.close()

    return metadata


if __name__ == "__main__":
    build_features()
    train_model()
