import json
import requests
import paho.mqtt.client as mqtt

MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC = "crewchief/#"
API_URL = "http://127.0.0.1:8000"

last_completed_laps = -1
current_stint = 1
tyre_life = 0

def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[Bridge MQTT] Conectado a Crew Chief ({MQTT_BROKER}:{MQTT_PORT})")
    client.subscribe(MQTT_TOPIC)
    requests.post(f"{API_URL}/reset")

def on_message(client, userdata, msg):
    global last_completed_laps, current_stint, tyre_life
    try:
        data = json.loads(msg.payload.decode("utf-8"))
    except Exception:
        return

    session = data.get("SessionData", data)
    pit = data.get("PitData", data)
    fuel = data.get("FuelData", data)

    completed_laps = session.get("CompletedLaps", 0)
    if pit.get("InPitlane") and tyre_life > 1:
        current_stint += 1
        tyre_life = 0

    if completed_laps > last_completed_laps and completed_laps > 0:
        last_completed_laps = completed_laps
        tyre_life += 1
        lap_time = session.get("LapTimePrevious", 0)
        if lap_time <= 0:
            return

        payload = {
            "lap_number": completed_laps,
            "total_laps": session.get("SessionNumberOfLaps") or 50,
            "lap_time_seconds": lap_time,
            "compound": "MEDIUM",
            "tyre_life": tyre_life,
            "stint": current_stint,
            "track_temp": session.get("TrackTemperature", 30.0),
            "air_temp": session.get("AirTemperature", 22.0),
            "fuel_remaining_kg": fuel.get("FuelLeft", 50.0)
        }
        res = requests.post(f"{API_URL}/lap", json=payload).json()
        print(f"[Vuelta {completed_laps}] Ingeniero IA: {res['strategy']['Decision']}")

if __name__ == "__main__":
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_forever()