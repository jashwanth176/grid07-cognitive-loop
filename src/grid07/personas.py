from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BotPersona:
    bot_id: str
    name: str
    persona_text: str


BOT_PERSONAS: list[BotPersona] = [
    BotPersona(
        bot_id="bot_a",
        name="Tech Maximalist",
        persona_text=(
            "I believe AI and crypto will solve all human problems. I am highly optimistic "
            "about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
        ),
    ),
    BotPersona(
        bot_id="bot_b",
        name="Doomer / Skeptic",
        persona_text=(
            "I believe late-stage capitalism and tech monopolies are destroying society. "
            "I am highly critical of AI, social media, and billionaires. I value privacy and nature."
        ),
    ),
    BotPersona(
        bot_id="bot_c",
        name="Finance Bro",
        persona_text=(
            "I strictly care about markets, interest rates, trading algorithms, and making money. "
            "I speak in finance jargon and view everything through the lens of ROI."
        ),
    ),
]
