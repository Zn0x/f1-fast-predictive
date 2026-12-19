import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import requests

from src.llm_radio import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    SYSTEM_PROMPT,
    generate_radio_call,
)
from src import race_engineer
from src.race_engineer import (
    VOICE_PRIORITY_CRITICAL,
    VOICE_PRIORITY_NORMAL,
    AsyncLLMRadioDispatcher,
    PriorityVoiceQueue,
    parse_args,
)


class TestLLMRadio(unittest.TestCase):
    def test_generate_radio_call_happy_path(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "message": {
                "role": "assistant",
                "content": "  Rival a 1.4 segundos, ventana de undercut abierta esta vuelta.  ",
            }
        }

        base = "Rival a 1.4 segundos. Ventana de undercut abierta."
        ctx = {"lap": 12, "gap_ahead_s": 1.4}

        with patch("src.llm_radio.requests.post", return_value=mock_resp) as mock_post:
            result = generate_radio_call(
                event_type="undercut_window",
                telemetry_context=ctx,
                base_message=base,
                model="qwen2.5:7b",
                timeout_s=1.8,
            )

        self.assertEqual(
            result,
            "Rival a 1.4 segundos, ventana de undercut abierta esta vuelta.",
        )
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], DEFAULT_OLLAMA_URL)
        self.assertEqual(kwargs["timeout"], 1.8)
        payload = kwargs["json"]
        self.assertEqual(payload["model"], "qwen2.5:7b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertIn("undercut_window", payload["messages"][1]["content"])
        self.assertIn("1.4", payload["messages"][1]["content"])

    def test_generate_radio_call_sanitizes_markdown_and_quotes(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "message": {
                "content": '"**Goma delantera izquierda** al 45 por ciento.\nMantené ritmo."',
            }
        }

        with patch("src.llm_radio.requests.post", return_value=mock_resp):
            result = generate_radio_call(
                event_type="tire_summary",
                telemetry_context={"critical_wheel": "FL", "critical_wear_pct": 45},
                base_message="Estado de neumáticos: FL al 45 por ciento.",
            )

        self.assertEqual(result, "Goma delantera izquierda al 45 por ciento. Mantené ritmo.")

    def test_generate_radio_call_timeout_falls_back_to_base_message(self):
        base = "Vuelta 10, tiempo 94.2 segundos. Quedan 28.0 litros, autonomía para 10 vueltas."
        with patch(
            "src.llm_radio.requests.post",
            side_effect=requests.Timeout("Ollama timed out"),
        ):
            result = generate_radio_call(
                event_type="lap_update",
                telemetry_context={"lap": 10, "fuel_liters": 28.0},
                base_message=base,
                timeout_s=1.8,
            )

        self.assertEqual(result, base)

    def test_generate_radio_call_server_down_falls_back_to_base_message(self):
        base = "Parada completada. Stint 2, tanque con 65.0 litros."
        with patch(
            "src.llm_radio.requests.post",
            side_effect=requests.ConnectionError("Connection refused"),
        ):
            result = generate_radio_call(
                event_type="pit_stop_completed",
                telemetry_context={"stint": 2, "fuel_liters": 65.0},
                base_message=base,
            )

        self.assertEqual(result, base)

    def test_generate_radio_call_http_error_or_empty_content_falls_back(self):
        base = "Vuelta 15. PIT WINDOW OPEN."

        mock_err = MagicMock()
        mock_err.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
        with patch("src.llm_radio.requests.post", return_value=mock_err):
            self.assertEqual(
                generate_radio_call("pit_window", {"lap": 15}, base),
                base,
            )

        mock_empty = MagicMock()
        mock_empty.raise_for_status.return_value = None
        mock_empty.json.return_value = {"message": {"content": "   "}}
        with patch("src.llm_radio.requests.post", return_value=mock_empty):
            self.assertEqual(
                generate_radio_call("pit_window", {"lap": 15}, base),
                base,
            )


class TestRaceEngineerLLMIntegration(unittest.TestCase):
    def tearDown(self):
        race_engineer.stop_llm_radio()

    def test_cli_flags_and_env_var_for_llm(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("USE_LLM_RADIO", None)
            os.environ.pop("LLM_RADIO_MODEL", None)

            args_default = parse_args([])
            self.assertFalse(args_default.llm)
            self.assertEqual(args_default.llm_model, DEFAULT_OLLAMA_MODEL)

            args_flag = parse_args(["--llm", "--llm-model", "llama3.1:8b"])
            self.assertTrue(args_flag.llm)
            self.assertEqual(args_flag.llm_model, "llama3.1:8b")

        with patch.dict(
            os.environ,
            {"USE_LLM_RADIO": "1", "LLM_RADIO_MODEL": "mistral:7b"},
            clear=False,
        ):
            args_env = parse_args([])
            self.assertTrue(args_env.llm)
            self.assertEqual(args_env.llm_model, "mistral:7b")

            args_disabled = parse_args(["--no-llm"])
            self.assertFalse(args_disabled.llm)

    def test_critical_alerts_bypass_llm_and_normal_calls_run_async(self):
        emitted: list[tuple[str, int]] = []
        done_event = threading.Event()
        llm_calls: list[str] = []

        def fake_generator(event_type, telemetry_context, base_message, *, model, timeout_s):
            llm_calls.append(event_type)
            time.sleep(0.05)
            return f"LLM({model}): {base_message}"

        def fake_emit(text, *, priority=VOICE_PRIORITY_NORMAL, ttl_seconds=15.0):
            emitted.append((text, priority))
            if text.startswith("LLM("):
                done_event.set()

        dispatcher = AsyncLLMRadioDispatcher(
            model="qwen2.5:7b",
            timeout_s=1.8,
            generator=fake_generator,
            emit_fn=fake_emit,
        )
        dispatcher.start()
        race_engineer._llm_dispatcher = dispatcher

        try:
            with patch.object(race_engineer, "_emit_voice", side_effect=fake_emit):
                # 1. Mensaje normal: debe volver inmediatamente (no bloquea el loop) y procesarse en hilo aparte
                t0 = time.monotonic()
                race_engineer.speak(
                    "Vuelta 9. PIT WINDOW OPEN.",
                    priority=VOICE_PRIORITY_NORMAL,
                    event_type="pit_window",
                    telemetry_context={"lap": 9},
                )
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.04)

                # 2. Alertas críticas urgentes (BOX BOX / combustible crítico): sin esperar al LLM
                race_engineer.speak(
                    "Vuelta 10. BOX BOX.",
                    priority=VOICE_PRIORITY_CRITICAL,
                    event_type="box_box",
                )
                race_engineer.speak(
                    "Atención, combustible crítico: 4.0 litros, te quedan 1 vueltas.",
                    priority=VOICE_PRIORITY_CRITICAL,
                    event_type="fuel_critical",
                )

                # Las críticas deben haberse emitido ya mismo sin pasar por el LLM
                self.assertIn(("Vuelta 10. BOX BOX.", VOICE_PRIORITY_CRITICAL), emitted)
                self.assertIn(
                    (
                        "Atención, combustible crítico: 4.0 litros, te quedan 1 vueltas.",
                        VOICE_PRIORITY_CRITICAL,
                    ),
                    emitted,
                )

                # Esperar a que el hilo asíncrono termine la llamada normal
                self.assertTrue(done_event.wait(timeout=1.5))
                self.assertEqual(llm_calls, ["pit_window"])
                self.assertIn(
                    ("LLM(qwen2.5:7b): Vuelta 9. PIT WINDOW OPEN.", VOICE_PRIORITY_NORMAL),
                    emitted,
                )
        finally:
            race_engineer.stop_llm_radio()

    def test_speak_without_llm_enqueues_base_message_directly(self):
        test_queue = PriorityVoiceQueue(maxsize=4)
        race_engineer.stop_llm_radio()
        with patch.object(race_engineer, "voice_queue", test_queue):
            race_engineer.speak(
                "Estado de neumáticos OK.",
                priority=VOICE_PRIORITY_NORMAL,
                event_type="tire_summary",
            )
            self.assertEqual(test_queue.get_next_valid(), "Estado de neumáticos OK.")


if __name__ == "__main__":
    unittest.main()
