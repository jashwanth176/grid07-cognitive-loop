from __future__ import annotations

import os
from typing import Literal

from langchain_google_genai import ChatGoogleGenerativeAI

BackendName = Literal["mock", "gemini"]


def get_backend_from_env() -> BackendName:
    raw = os.getenv("GRID07_LLM_BACKEND", "mock").strip().lower()
    if raw in {"gemini", "mock"}:
        return raw  # type: ignore[return-value]
    return "mock"


def build_gemini_chat_model(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GRID07_GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini backend selected but no API key found. Set GRID07_GEMINI_API_KEY or GOOGLE_API_KEY."
        )

    model_name = os.getenv("GRID07_GEMINI_MODEL", "gemini-2.5-flash")
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )
