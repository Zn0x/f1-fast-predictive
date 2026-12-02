using System;
using System.Net.Http;
using System.Text;
using CrewChiefV4;
using CrewChiefV4.GameState;

namespace CrewChiefV4.Plugins
{
    public class F1PredictiveEngineer : CrewChiefPlugin
    {
        private static readonly HttpClient client = new HttpClient();
        private int lastCompletedLaps = -1;
        private int currentStint = 1;
        private int tyreLife = 0;

        public override void Init()
        {
            Console.WriteLine("[F1Predictive] Plugin inicializado. Conectando a http://127.0.0.1:8000");
            try { client.PostAsync("http://127.0.0.1:8000/reset", null); } catch { }
        }

        public override void GameStateUpdated(GameStateData previousGameState, GameStateData currentGameState)
        {
            if (currentGameState == null || currentGameState.SessionData.SessionType != SessionType.Race)
                return;

            int completedLaps = currentGameState.SessionData.CompletedLaps;

            // Detectar parada en boxes para reiniciar edad de goma y sumar stint
            if (currentGameState.PitData.InPitlane && tyreLife > 1)
            {
                currentStint++;
                tyreLife = 0;
            }

            // Disparar consulta solo una vez por vuelta al cruzar la línea de meta
            if (completedLaps > lastCompletedLaps && completedLaps > 0)
            {
                lastCompletedLaps = completedLaps;
                tyreLife++;

                float lapTime = currentGameState.SessionData.LapTimePrevious;
                if (lapTime <= 0) return;

                int totalLaps = currentGameState.SessionData.SessionNumberOfLaps > 0 
                    ? currentGameState.SessionData.SessionNumberOfLaps : 50;
                float trackTemp = currentGameState.SessionData.TrackTemperature;
                float airTemp = currentGameState.SessionData.AirTemperature;
                float fuel = currentGameState.FuelData.FuelLeft;

                string json = $"{{\"lap_number\": {completedLaps}, \"total_laps\": {totalLaps}, " +
                              $"\"lap_time_seconds\": {lapTime.ToString(System.Globalization.CultureInfo.InvariantCulture)}, " +
                              $"\"compound\": \"MEDIUM\", \"tyre_life\": {tyreLife}, \"stint\": {currentStint}, " +
                              $"\"track_temp\": {trackTemp.ToString(System.Globalization.CultureInfo.InvariantCulture)}, " +
                              $"\"air_temp\": {airTemp.ToString(System.Globalization.CultureInfo.InvariantCulture)}, " +
                              $"\"fuel_remaining_kg\": {fuel.ToString(System.Globalization.CultureInfo.InvariantCulture)}}}";

                SendTelemetryAsync(json);
            }
        }

        private async void SendTelemetryAsync(string jsonPayload)
        {
            try
            {
                var content = new StringContent(jsonPayload, Encoding.UTF8, "application/json");
                var response = await client.PostAsync("http://127.0.0.1:8000/lap", content);
                string result = await response.Content.ReadAsStringAsync();
                Console.WriteLine("[F1Predictive] Respuesta IA: " + result);
            }
            catch (Exception ex)
            {
                Console.WriteLine("[F1Predictive] Error conectando con Python API: " + ex.Message);
            }
        }
    }
}