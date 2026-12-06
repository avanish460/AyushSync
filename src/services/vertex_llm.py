"""Shared async Vertex AI / Gemini structured JSON reasoning helper."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Optional

import httpx


def is_vertex_enabled() -> bool:
    """Return True when Vertex AI IAM auth should be used (explicit flag or Cloud Run)."""
    return (
        os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
        or bool(os.getenv("K_SERVICE"))
    )


async def generate_vertex_json(
    prompt: str,
    system_instruction: str,
    *,
    timeout_seconds: float = 3.5,
    temperature: float = 0.2,
    model: Optional[str] = None,
    location: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Invoke Vertex AI Gemini (or API key / OpenAI fallback) asynchronously and parse JSON.

    Never blocks the event loop and fails open (`None`) on network, quota, or timeout errors
    so clinical safety rules and Twilio webhooks stay responsive.
    """
    use_vertex = is_vertex_enabled()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    target_model = model or os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
    target_location = location or os.getenv("VERTEX_TEXT_LOCATION", "global")
    project_id = os.getenv("GCP_PROJECT", "ayushsync-production")

    if use_vertex or api_key:
        try:
            from google import genai
            from google.genai import types

            client = (
                genai.Client(
                    vertexai=True,
                    project=project_id,
                    location=target_location,
                )
                if use_vertex
                else genai.Client(api_key=api_key)
            )
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        temperature=temperature,
                    ),
                ),
                timeout=timeout_seconds,
            )
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return json.loads(text)
        except Exception:
            pass

    if openai_key:
        try:
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            oa_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                r = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={
                        "model": oa_model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                if r.status_code == 200:
                    content = r.json()["choices"][0]["message"]["content"]
                    return json.loads(content)
        except Exception:
            pass

    return None
