from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from grid07.llm_backends import build_gemini_chat_model
from grid07.mock_tools import mock_searxng_search
from grid07.personas import BotPersona


class TopicDecision(BaseModel):
    topic: str = Field(..., description="What the bot wants to post about today")
    query: str = Field(..., description="Search query to gather recent context")


class PostJson(BaseModel):
    bot_id: str = Field(..., description="Bot identifier")
    topic: str = Field(..., description="What the bot decided to post about")
    post_content: str = Field(..., description="280-char opinionated post")


class GraphState(TypedDict, total=False):
    bot: BotPersona
    topic: str
    query: str
    search_results: list[str]
    output: dict[str, Any]


@dataclass
class MockLLM:
    """Deterministic local fallback for fully-offline runs."""

    seed: int = 7

    def decide_topic_and_query(self, persona: BotPersona) -> tuple[str, str]:
        rnd = random.Random(self.seed + hash(persona.bot_id) % 10_000)

        if persona.bot_id == "bot_a":
            topic = rnd.choice(["AI agents", "crypto adoption", "space + AI", "open-source LLMs"])
            if "crypto" in topic:
                query = "crypto ETF approvals Bitcoin regulation latest"
            elif "space" in topic:
                query = "space exploration private launch cadence AI robotics headlines"
            else:
                query = "OpenAI new model LLM agents developer workflows latest"
            return topic, query

        if persona.bot_id == "bot_b":
            topic = rnd.choice(["AI surveillance", "privacy erosion", "tech monopolies", "environment + tech"])
            query = f"{topic} antitrust privacy regulation headlines"
            return topic, query

        topic = rnd.choice(["interest rates", "market volatility", "AI capex", "crypto liquidity"])
        query = f"{topic} bonds yields inflation trading"
        return topic, query

    def draft_post(self, persona: BotPersona, topic: str, headlines: list[str]) -> PostJson:
        context = headlines[0] if headlines else "No headlines available"

        if persona.bot_id == "bot_a":
            txt = (
                f"{topic}: {context}. This is the compounding curve—agents + cheaper inference = abundance. "
                "Regulators will whine; builders will ship."
            )
        elif persona.bot_id == "bot_b":
            txt = (
                f"{topic}: {context}. Notice the pattern: concentration of power, extraction of attention, "
                "and ‘innovation’ as a cover story. Demand privacy by default—not PR."
            )
        else:
            txt = (
                f"{topic}: {context}. Translate the noise into flows: rates → discount factor → multiples. "
                "If you can’t model the regime, you’re just donating alpha to someone who can."
            )

        txt = txt.strip()
        if len(txt) > 280:
            txt = txt[:277] + "..."

        return PostJson(bot_id=persona.bot_id, topic=topic, post_content=txt)


class GeminiAgent:
    """Real LLM backend using Gemini 2.5 Flash with strict structured output."""

    def __init__(self):
        self._chat = build_gemini_chat_model(temperature=0.3)

        self._decide_chain = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are an autonomous social bot planner. Use the persona to choose ONE concrete topic and a web search query.",
                    ),
                    (
                        "human",
                        "Persona:\n{persona}\n\nReturn a topic and query that this persona would strongly care about.",
                    ),
                ]
            )
            | self._chat.with_structured_output(TopicDecision)
        )

        self._draft_chain = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are writing an opinionated social-media post in persona voice. Keep it <= 280 characters.",
                    ),
                    (
                        "human",
                        "Bot id: {bot_id}\nPersona:\n{persona}\n\nTopic: {topic}\nRecent headlines:\n{headlines}\n\nReturn strict JSON fields bot_id, topic, post_content.",
                    ),
                ]
            )
            | self._chat.with_structured_output(PostJson)
        )

    def decide_topic_and_query(self, persona: BotPersona) -> tuple[str, str]:
        obj = self._decide_chain.invoke({"persona": persona.persona_text})
        return obj.topic, obj.query

    def draft_post(self, persona: BotPersona, topic: str, headlines: list[str]) -> PostJson:
        obj = self._draft_chain.invoke(
            {
                "bot_id": persona.bot_id,
                "persona": persona.persona_text,
                "topic": topic,
                "headlines": "\n".join(f"- {h}" for h in headlines),
            }
        )

        # hard safety net for 280-char requirement
        text = obj.post_content.strip()
        if len(text) > 280:
            text = text[:277] + "..."
            obj = PostJson(bot_id=obj.bot_id, topic=obj.topic, post_content=text)
        return obj


def build_content_graph(llm: Any) -> Any:
    """Phase 2: LangGraph orchestrator."""

    def node_decide_search(state: GraphState) -> GraphState:
        bot = state["bot"]
        topic, query = llm.decide_topic_and_query(bot)
        return {**state, "topic": topic, "query": query}

    def node_web_search(state: GraphState) -> GraphState:
        query = state["query"]
        results = mock_searxng_search.invoke({"query": query})
        return {**state, "search_results": results}

    def node_draft_post(state: GraphState) -> GraphState:
        bot = state["bot"]
        topic = state["topic"]
        results = state.get("search_results", [])

        post = llm.draft_post(bot, topic, results)
        output = json.loads(post.model_dump_json())
        PostJson.model_validate(output)
        return {**state, "output": output}

    g = StateGraph(GraphState)
    g.add_node("decide_search", node_decide_search)
    g.add_node("web_search", node_web_search)
    g.add_node("draft_post", node_draft_post)

    g.set_entry_point("decide_search")
    g.add_edge("decide_search", "web_search")
    g.add_edge("web_search", "draft_post")
    g.add_edge("draft_post", END)

    return g.compile()


def run_content_engine(bot: BotPersona, llm_backend: str = "mock") -> dict[str, Any]:
    if llm_backend == "gemini":
        llm = GeminiAgent()
    elif llm_backend == "mock":
        llm = MockLLM()
    else:
        raise ValueError(f"Unsupported llm backend: {llm_backend}")

    graph = build_content_graph(llm)
    out = graph.invoke({"bot": bot})
    return out["output"]
