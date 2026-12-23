-- =============================================================================
-- Pack de Práctica SQL (SQLite: data/telemetry.db) + Power BI (DAX) + Looker Studio
-- Tablas disponibles: sessions, laps, minisectors
-- Exportación Excel (.xlsx): Laps_Fact, Sessions_Dim, Track_Car_Summary, MiniSectors_Fact
-- =============================================================================

-- 1. PB, Mejor Vuelta Teórica y Ganancia Potencial por Circuito y Auto (CTE)
WITH clean_laps AS (
    SELECT
        s.track_name,
        s.car_name,
        l.lap_time_s,
        l.s1_s,
        l.s2_s,
        l.s3_s,
        l.fuel_used_l
    FROM laps l
    JOIN sessions s ON s.id = l.session_id
    WHERE l.is_valid = 1
      AND l.is_in_lap = 0
      AND l.is_out_lap = 0
      AND l.is_fcy_sc = 0
      AND l.lap_time_s > 0
)
SELECT
    track_name,
    car_name,
    COUNT(*) AS vueltas_limpias,
    ROUND(MIN(lap_time_s), 3) AS pb_lap_s,
    ROUND(MIN(s1_s), 3) AS best_s1_s,
    ROUND(MIN(s2_s), 3) AS best_s2_s,
    ROUND(MIN(s3_s), 3) AS best_s3_s,
    ROUND(MIN(s1_s) + MIN(s2_s) + MIN(s3_s), 3) AS theoretical_best_s,
    ROUND(MIN(lap_time_s) - (MIN(s1_s) + MIN(s2_s) + MIN(s3_s)), 3) AS ganancia_potencial_s,
    ROUND(AVG(fuel_used_l), 3) AS avg_fuel_l
FROM clean_laps
GROUP BY track_name, car_name
ORDER BY vueltas_limpias DESC;


-- 2. Consistencia por Vuelta y Delta contra Vuelta Anterior (Window Functions: LAG + AVG OVER)
SELECT
    s.track_name,
    s.car_name,
    l.session_id,
    l.lap_number,
    ROUND(l.lap_time_s, 3) AS lap_time_s,
    ROUND(l.lap_time_s - LAG(l.lap_time_s) OVER (
        PARTITION BY l.session_id ORDER BY l.lap_number
    ), 3) AS delta_vs_prev_lap_s,
    ROUND(AVG(l.lap_time_s) OVER (
        PARTITION BY l.session_id
        ORDER BY l.lap_number
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 3) AS rolling_3lap_avg_s,
    ROUND(l.fl_wear_pct, 1) AS fl_wear,
    ROUND(l.rl_wear_pct, 1) AS rl_wear
FROM laps l
JOIN sessions s ON s.id = l.session_id
WHERE l.is_valid = 1 AND l.is_in_lap = 0 AND l.is_out_lap = 0 AND l.is_fcy_sc = 0
ORDER BY l.session_id DESC, l.lap_number ASC;


-- 3. Ranking de Tramos / Curvas donde más tiempo perdés contra el Rival de Adelante
SELECT
    s.track_name,
    s.car_name,
    m.minisector_idx AS tramo,
    ROUND(MIN(m.dist_start_m), 0) AS desde_m,
    ROUND(MAX(m.dist_end_m), 0) AS hasta_m,
    COUNT(*) AS muestras,
    ROUND(AVG(m.delta_vs_rival_s), 3) AS avg_perdida_vs_rival_s,
    ROUND(AVG(m.player_vmin_kmh), 1) AS mi_vmin_kmh,
    ROUND(AVG(m.rival_vmin_kmh), 1) AS rival_vmin_kmh,
    ROUND(AVG(m.vmin_diff_vs_rival_kmh), 1) AS diff_vmin_kmh,
    RANK() OVER (
        PARTITION BY s.track_name, s.car_name
        ORDER BY AVG(m.delta_vs_rival_s) DESC
    ) AS ranking_peor_tramo
FROM minisectors m
JOIN sessions s ON s.id = m.session_id
WHERE m.delta_vs_rival_s IS NOT NULL
GROUP BY s.track_name, s.car_name, m.minisector_idx
ORDER BY s.track_name, avg_perdida_vs_rival_s DESC;


-- 4. Balance de Desgaste y Temperatura Delantero vs Trasero por Sesión
SELECT
    s.id AS session_id,
    s.track_name,
    s.car_name,
    ROUND(AVG((l.fl_wear_pct + l.fr_wear_pct) / 2.0), 1) AS front_wear_avg,
    ROUND(AVG((l.rl_wear_pct + l.rr_wear_pct) / 2.0), 1) AS rear_wear_avg,
    ROUND(AVG((l.fl_wear_pct + l.fr_wear_pct) / 2.0) - AVG((l.rl_wear_pct + l.rr_wear_pct) / 2.0), 1) AS rear_more_worn_pct,
    ROUND(AVG((l.fl_temp_c + l.fr_temp_c) / 2.0), 1) AS front_temp_avg,
    ROUND(AVG((l.rl_temp_c + l.rr_temp_c) / 2.0), 1) AS rear_temp_avg
FROM laps l
JOIN sessions s ON s.id = l.session_id
WHERE l.is_valid = 1 AND l.fl_wear_pct IS NOT NULL
GROUP BY s.id, s.track_name, s.car_name
ORDER BY s.id DESC;


-- =============================================================================
-- MEDIDAS DAX LISTAS PARA POWER BI (importando telemetry_report.xlsx)
-- =============================================================================
-- PB Vuelta (s) =
--   CALCULATE(MIN(Laps_Fact[lap_time_s]), Laps_Fact[is_valid] = 1, Laps_Fact[is_in_lap] = 0, Laps_Fact[is_out_lap] = 0, Laps_Fact[is_fcy_sc] = 0)
--
-- Vuelta Teórica (s) =
--   CALCULATE(MIN(Laps_Fact[s1_s]) + MIN(Laps_Fact[s2_s]) + MIN(Laps_Fact[s3_s]), Laps_Fact[is_valid] = 1, Laps_Fact[is_fcy_sc] = 0)
--
-- Ganancia Potencial (s) = [PB Vuelta (s)] - [Vuelta Teórica (s)]
--
-- Pérdida Promedio vs Rival (Tramo) = AVERAGE(MiniSectors_Fact[delta_vs_rival_s])
--
-- Diferencia Velocidad Vértice (km/h) = AVERAGE(MiniSectors_Fact[vmin_diff_vs_rival_kmh])
--
-- =============================================================================
-- CAMPOS CALCULADOS PARA LOOKER STUDIO (importando telemetry_laps.csv y telemetry_minisectors.csv)
-- =============================================================================
-- Estado Vuelta:
--   CASE WHEN is_valid = 1 AND is_in_lap = 0 AND is_out_lap = 0 AND is_fcy_sc = 0 THEN "Limpia" ELSE "Sucia/Pit/FCY" END
--
-- Balance Eje (Desgaste):
--   front_wear_avg_pct - rear_wear_avg_pct
--   (Positivo = traseras se gastan más rápido; Negativo = delanteras se gastan más rápido)
