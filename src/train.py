import os
import json
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = [
    'CompoundHardness',
    'TyreLife',
    'TyreLifeSquared',
    'FutureTyreLife',
    'FutureTyreLifeSquared',
    'Stint',
    'FuelRemainingKg',
    'RaceProgress',
    'TrackTemp',
    'AirTemp',
    'ThermalStress',
    'Rolling3LapDelta',
    'StintDeltaSlope'
]
TARGET = 'TargetFutureDelta'

def train_model(data_path: str = 'data/processed/f1_features_dataset.parquet',
                model_dir: str = 'models'):
    os.makedirs(model_dir, exist_ok=True)
    df = pd.read_parquet(data_path)

    test_gp = 'Monza'
    val_gp = 'Silverstone'
    train_df = df[~df['GrandPrix'].isin([test_gp, val_gp])].copy()
    val_df = df[df['GrandPrix'] == val_gp].copy()
    test_df = df[df['GrandPrix'] == test_gp].copy()

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_val, y_val = val_df[FEATURES], val_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    model = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        early_stopping_rounds=30
    )

    # Early stopping sobre circuito de validación separado (evita data leakage con test_gp)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    preds = model.predict(X_test)
    test_df['PredictedFutureDelta'] = preds

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print(f"--- Resultados Predicción a +3 Vueltas en Carrera Inédita ({test_gp}) ---")
    print(f"Validación (early stopping): {val_gp} | Mejor iteración: {model.best_iteration}")
    print(f"MAE  (Error Absoluto Medio): {mae:.4f} segundos")
    print(f"RMSE (Raíz Error Cuadrático): {rmse:.4f} segundos")
    print(f"R²   (Varianza Explicada):   {r2:.4f}")

    model_path = os.path.join(model_dir, 'xgb_tyre_degradation_v2.json')
    model.save_model(model_path)

    metadata = {
        'model_version': 'v2',
        'model_file': 'xgb_tyre_degradation_v2.json',
        'features': FEATURES,
        'target': TARGET,
        'val_gp': val_gp,
        'test_gp': test_gp,
        'best_iteration': int(model.best_iteration),
        'mae_seconds': round(float(mae), 4),
        'rmse_seconds': round(float(rmse), 4),
        'r2': round(float(r2), 4),
    }
    metadata_path = os.path.join(model_dir, 'model_metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    plt.figure(figsize=(9, 5))
    importance.plot(kind='barh', color='#e10600')
    plt.title('Feature Importance v2 - Predicción a +3 Vueltas (XGBoost)')
    plt.xlabel('Importancia relativa (Gain)')
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir, 'feature_importance_v2.png'), dpi=150)
    plt.close()

    lec_stint = test_df[(test_df['Driver'] == 'LEC') & (test_df['Stint'] == 2)]
    if not lec_stint.empty:
        print("\nEjemplo Stint 2 de Leclerc en Monza (Predicción a +3 vueltas):")
        print(lec_stint[['LapNumber', 'Compound', 'TyreLife', 'Rolling3LapDelta', 'TargetFutureDelta', 'PredictedFutureDelta']].head(8).to_string(index=False))

if __name__ == '__main__':
    train_model()