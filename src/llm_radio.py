"""Integración opcional con LLM local vía Ollama para llamadas de radio naturales."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_TIMEOUT_S = 1.8

SYSTEM_PROMPT = (
    "Sos un ingeniero de pista de resistencia (WEC/GT3) hablando por radio con tu piloto en plena carrera. "
    "Respondé únicamente en español, en máximo 1 o 2 frases cortas (menos de 20 palabras en total), "
    "directo al grano y con tono profesional de pit wall. "
    "Reglas estrictas: sin emojis, sin markdown, sin comillas, sin listas y sin inventar números, "
    "vueltas, litros, temperaturas ni porcentajes que no estén explícitamente en el contexto."
)

_MARKDOWN_RE = re.compile(r"[*_`#]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _sanitize_radio_text(text: str) -> str:
    """Limpia formato residual (markdown, saltos de línea, comillas) para salida TTS."""
    cleaned = _MARKDOWN_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _build_user_prompt(
    event_type: str,
    telemetry_context: dict[str, Any] | None,
    base_message: str,
) -> str:
    ctx_json = json.dumps(telemetry_context or {}, ensure_ascii=False, sort_keys=True)
    return (
        f"Evento: {event_type}\n"
        f"Contexto de telemetría: {ctx_json}\n"
        f"Mensaje base: {base_message}\n"
        "Reescribí el mensaje base como llamada de radio natural y breve manteniendo exactamente los datos del contexto."
    )


def generate_radio_call(
    event_type: str,
    telemetry_context: dict[str, Any] | None,
    base_message: str,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout_s: float = DEFAULT_OLLAMA_TIMEOUT_S,
) -> str:
    """
    Reescribe una llamada de radio usando Ollama (/api/chat) con fallback silencioso.

    Si Ollama no responde, devuelve error, responde vacío o supera `timeout_s`,
    devuelve `base_message` sin lanzar excepciones para no bloquear ni perder alertas.
    """
    if not base_message or not base_message.strip():
        return base_message

    endpoint = os.environ.get("OLLAMA_CHAT_URL", DEFAULT_OLLAMA_URL)
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _build_user_prompt(event_type, telemetry_context, base_message),
            },
        ],
        "options": {
            "temperature": 0.4,
            "num_predict": 60,
        },
    }

    try:
        resp = requests.post(endpoint, json=payload, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        if not isinstance(content, str):
            return base_message
        cleaned = _sanitize_radio_text(content)
        return cleaned if cleaned else base_message
    except Exception:
        # Fallback silencioso ante timeout, conexión rechazada, error HTTP o JSON inválido
        return base_message
