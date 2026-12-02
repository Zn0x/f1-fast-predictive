# F1 Predictive Race Engineer — Tyre Degradation & Pit Strategy Engine

Sistema predictivo de telemetría y estrategia de carrera basado en datos reales de Fórmula 1 (`FastF1`) y **XGBoost**, diseñado como el núcleo analítico de un ingeniero de pista virtual integrable en simuladores (*iRacing*, *AC*, *LMU*, *RR*, *ACC*) vía **Crew Chief**.

---

## Problema y Solución
Durante una carrera, los tiempos de vuelta crudos están distorsionados por dos efectos opuestos: el auto se vuelve más rápido a medida que quema combustible (~0.033s/kg), mientras pierde agarre por degradación térmica y mecánica del neumático.

Este pipeline separa ambos fenómenos físicos para predecir **cuánto ritmo va a perder el auto dentro de 3 vueltas (`TargetFutureDelta`)** y recomendar la ventana óptima de parada en boxes (`STAY OUT`, `PIT WINDOW OPEN` o `BOX`).

---

## Arquitectura del Pipeline (Sprint 1)

```text
[FastF1 API] ──▶ ingestion.py ──▶ features.py ──▶ train.py ──▶ strategy.py
 (Crudo)         (Parquet limpio)  (Física + Lags)  (XGBoost)    (Decisión Pit)