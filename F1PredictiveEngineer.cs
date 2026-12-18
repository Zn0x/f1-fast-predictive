using System;
using System.Globalization;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using CrewChiefV4;
using CrewChiefV4.GameState;

namespace CrewChiefV4.Plugins
{
    public class F1PredictiveEngineer : CrewChiefPlugin
    {
        private const string ApiBaseUrl = "http://127.0.0.1:8000";

        private static readonly HttpClient client = new HttpClient
        {
            Timeout = TimeSpan.FromSeconds(3)
        };

        private int lastCompletedLaps = -1;
        private int currentStint = 1;
        private int tyreLife = 0;
        private bool pittedDuringLap = false;

        public override void Init()
        {
            Console.WriteLine("[F1Predictive] Plugin inicializado. Conectando a " + ApiBaseUrl);
            SendResetInBackground(null, null);
        }

        public override void GameStateUpdated(GameStateData previousGameState, GameStateData currentGameState)
        {
            if (currentGameState == null || currentGameState.SessionData == null)
                return;

            if (currentGameState.SessionData.SessionType != SessionType.Race)
                return;

            int completedLaps = currentGameState.SessionData.CompletedLaps;
            bool inPitlane = currentGameState.PitData != null && currentGameState.PitData.InPitlane;
            string trackName = currentGameState.SessionData.TrackDefinition != null
                ? currentGameState.SessionData.TrackDefinition.name
                : "Unknown";
            string carName = currentGameState.carClass != null
                ? currentGameState.carClass.getClassIdentifier()
                : "Unknown";

            // Detectar nueva sesión o reinicio de carrera
            if (lastCompletedLaps > 0 && completedLaps < lastCompletedLaps)
            {
                lastCompletedLaps = completedLaps;
                currentStint = 1;
                tyreLife = 0;
                pittedDuringLap = false;
                SendResetInBackground(trackName, carName);
                return;
            }

            if (inPitlane)
            {
                pittedDuringLap = true;
                if (tyreLife > 1)
                {
                    currentStint++;
                    tyreLife = 0;
                }
            }

            // Disparar consulta solo una vez por vuelta al cruzar la línea de meta
            if (completedLaps > lastCompletedLaps && completedLaps > 0)
            {
                lastCompletedLaps = completedLaps;
                tyreLife++;

                bool wasPitLap = pittedDuringLap || inPitlane;
                pittedDuringLap = inPitlane;

                float lapTime = SanitizeFloat(currentGameState.SessionData.LapTimePrevious, 0f);
                if (lapTime <= 0f)
                    return;

                int totalLaps = currentGameState.SessionData.SessionNumberOfLaps > 0
                    ? currentGameState.SessionData.SessionNumberOfLaps
                    : 50;
                float trackTemp = SanitizeFloat(currentGameState.SessionData.TrackTemperature, 25f);
                float airTemp = SanitizeFloat(currentGameState.SessionData.AirTemperature, 20f);
                float fuelLiters = currentGameState.FuelData != null
                    ? SanitizeFloat(currentGameState.FuelData.FuelLeft, 0f)
                    : 0f;

                string json =
                    "{" +
                    $"\"lap_number\": {completedLaps}, " +
                    $"\"total_laps\": {totalLaps}, " +
                    $"\"lap_time_seconds\": {FormatFloat(lapTime)}, " +
                    "\"compound\": \"MEDIUM\", " +
                    $"\"tyre_life\": {tyreLife}, " +
                    $"\"stint\": {currentStint}, " +
                    $"\"track_temp\": {FormatFloat(trackTemp)}, " +
                    $"\"air_temp\": {FormatFloat(airTemp)}, " +
                    $"\"fuel_remaining_liters\": {FormatFloat(Math.Max(0f, fuelLiters))}, " +
                    "\"sim\": \"CrewChief\", " +
                    $"\"track_name\": \"{EscapeJson(trackName)}\", " +
                    $"\"car_name\": \"{EscapeJson(carName)}\", " +
                    $"\"is_in_lap\": {(wasPitLap ? "true" : "false")}, " +
                    $"\"is_out_lap\": {(tyreLife == 1 ? "true" : "false")}" +
                    "}";

                SendPostInBackground(ApiBaseUrl + "/lap", json);
            }
        }

        private static float SanitizeFloat(float value, float fallback)
        {
            if (float.IsNaN(value) || float.IsInfinity(value))
                return fallback;
            return value;
        }

        private static string FormatFloat(float value)
        {
            return value.ToString("0.###", CultureInfo.InvariantCulture);
        }

        private static string EscapeJson(string input)
        {
            if (string.IsNullOrEmpty(input))
                return "Unknown";
            return input.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", "").Replace("\n", " ");
        }

        private static void SendResetInBackground(string trackName, string carName)
        {
            string payload = string.IsNullOrEmpty(trackName)
                ? null
                : $"{{\"sim\": \"CrewChief\", \"track_name\": \"{EscapeJson(trackName)}\", \"car_name\": \"{EscapeJson(carName)}\"}}";
            SendPostInBackground(ApiBaseUrl + "/reset", payload);
        }

        private static void SendPostInBackground(string url, string jsonPayload)
        {
            Task.Run(async () =>
            {
                try
                {
                    using (var content = jsonPayload != null
                        ? new StringContent(jsonPayload, Encoding.UTF8, "application/json")
                        : null)
                    {
                        var response = await client.PostAsync(url, content).ConfigureAwait(false);
                        string result = await response.Content.ReadAsStringAsync().ConfigureAwait(false);
                        if (!response.IsSuccessStatusCode)
                        {
                            Console.WriteLine($"[F1Predictive] HTTP {(int)response.StatusCode} en {url}: {result}");
                            return;
                        }
                        if (url.EndsWith("/lap", StringComparison.Ordinal))
                        {
                            Console.WriteLine("[F1Predictive] Respuesta IA: " + result);
                        }
                    }
                }
                catch (Exception ex)
                {
                    Console.WriteLine("[F1Predictive] Error conectando con Python API: " + ex.Message);
                }
            });
        }
    }
}
