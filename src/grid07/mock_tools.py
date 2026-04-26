from __future__ import annotations

from langchain_core.tools import tool


@tool
def mock_searxng_search(query: str) -> list[str]:
    """Mock searxng-like search tool.

    Returns hardcoded 'recent headlines' based on keywords.
    """

    q = query.lower()

    if "crypto" in q or "bitcoin" in q or "etf" in q:
        return [
            "Bitcoin hits new all-time high amid ETF approvals and easing inflation expectations",
            "Regulators debate stablecoin rules as on-chain volumes surge",
            "Major exchange rolls out proof-of-reserves v2 after renewed scrutiny",
        ]

    if "openai" in q or "llm" in q or "model" in q or "ai" in q:
        return [
            "OpenAI ships a new model with stronger reasoning and lower latency",
            "Developers debate how agentic workflows change junior roles and code review",
            "Enterprises adopt RAG for internal search, but data governance remains tricky",
        ]

    if "interest" in q or "rates" in q or "inflation" in q or "fed" in q:
        return [
            "Fed signals rates may stay higher for longer as services inflation persists",
            "Bond yields jump; equities wobble as markets reprice terminal rate expectations",
            "Quant funds rotate into value as volatility regime shifts",
        ]

    if "ev" in q or "electric" in q or "battery" in q:
        return [
            "New battery chemistries show slower degradation in long-term fleet studies",
            "Automakers expand battery warranties as second-hand EV market grows",
            "Recycling capacity ramps up to meet future end-of-life battery demand",
        ]

    return [
        "Mixed macro signals as tech stocks rally and regulators discuss AI oversight",
        "Social media firms face renewed antitrust pressure in multiple jurisdictions",
        "Space sector sees increased launch cadence and new commercial partnerships",
    ]
