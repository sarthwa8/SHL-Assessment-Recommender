"""
LLM orchestration layer.

Backends:
  - Gemini Flash (default)   — set GEMINI_API_KEY
  - Groq llama-3.3-70b       — set GROQ_API_KEY and LLM_PROVIDER=groq

process_chat() is the only public entry point.
"""

import json
import logging
import os
import re
import time
from typing import List

from fastapi import HTTPException

import catalog as cat
from models import ChatResponse, Message, Recommendation
from prompts import build_system_prompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt singleton — built once after catalog is warm
# ---------------------------------------------------------------------------

_system_prompt: str | None = None


def _get_system_prompt() -> str:
    global _system_prompt
    if _system_prompt is None:
        _system_prompt = build_system_prompt(cat.get_compact_index())
    return _system_prompt


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _call_gemini(system_prompt: str, messages: List[Message]) -> str:
    from google import genai  # google-genai SDK (not the older google-generativeai)
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    # Build contents list: each message is a Content object
    # Gemini uses "model" for assistant turns, not "assistant"
    contents = [
        types.Content(
            role="model" if m.role == "assistant" else "user",
            parts=[types.Part(text=m.content)],
        )
        for m in messages
    ]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=1,
            max_output_tokens=2048,
            # thinking_budget=0 disables internal reasoning, dropping
            # latency from ~25s to ~3s with no quality loss for this task.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return response.text


# ---------------------------------------------------------------------------
# Groq backend
# ---------------------------------------------------------------------------

def _call_groq(system_prompt: str, messages: List[Message]) -> str:
    from groq import Groq  # lazy import

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    groq_messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m.role, "content": m.content} for m in messages
    ]
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=groq_messages,
        response_format={"type": "json_object"},
        temperature=0.1,
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Provider dispatch
# ---------------------------------------------------------------------------

def _call_llm(messages: List[Message], context_injection: str) -> str:
    """
    Inject retrieved catalog details into the last user message, then
    dispatch to the configured LLM backend.
    """
    system_prompt = _get_system_prompt()
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()

    # Inject retrieval context into the final user turn
    augmented = list(messages)
    if context_injection:
        last = augmented[-1]
        augmented[-1] = Message(
            role=last.role,
            content=f"{last.content}\n\n{context_injection}",
        )

    if provider == "groq":
        return _call_groq(system_prompt, augmented)
    return _call_gemini(system_prompt, augmented)


# ---------------------------------------------------------------------------
# JSON parsing + validation
# ---------------------------------------------------------------------------

def _parse_llm_output(raw: str) -> dict:
    """Parse JSON from LLM response, stripping any accidental markdown fences."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.rsplit("```", 1)[0]
    return json.loads(text.strip())


def _validate_recommendations(recs: list, valid_urls: set) -> list:
    """Keep only items whose URL is present in the catalog; cap at 10."""
    cleaned = []
    for r in recs:
        url = r.get("url", "")
        if url in valid_urls:
            cleaned.append(
                Recommendation(
                    name=r.get("name", ""),
                    url=url,
                    test_type=r.get("test_type", ""),
                )
            )
    return cleaned[:10]


# ---------------------------------------------------------------------------
# Multi-query retrieval
# ---------------------------------------------------------------------------

# Technical skill keywords to detect for per-skill retrieval
_SKILL_PATTERN = re.compile(
    r'\b(java|python|sql|javascript|typescript|react|angular|spring|aws|docker|'
    r'kubernetes|node|nodejs|go|golang|rust|c\+\+|c#|\.net|php|ruby|swift|'
    r'kafka|spark|hadoop|excel|word|powerpoint|hipaa|salesforce|sap|'
    r'networking|linux|git|rest|graphql|microservices|devops|terraform|'
    r'machine learning|ml|data science|analytics|tableau|power bi)\b',
    re.IGNORECASE,
)


def _multi_query_retrieve(query: str, top_k: int = 25) -> list:
    """
    Run TF-IDF retrieval for the full query plus each detected skill term.
    Merge and deduplicate by URL, preserving insertion order (full query first).
    Ensures multi-skill JDs surface a relevant test for each technology.
    """
    seen_urls: set = set()
    fused: list = []

    def _add(items: list) -> None:
        for item in items:
            if item["link"] not in seen_urls:
                seen_urls.add(item["link"])
                fused.append(item)

    # Full combined query — broadest signal, goes first
    _add(cat.retrieve(query, top_k=top_k // 2))

    # Per-skill queries for detected technologies
    skills = list(dict.fromkeys(m.group() for m in _SKILL_PATTERN.finditer(query)))
    per_skill_k = max(3, top_k // max(len(skills), 1))
    for skill in skills[:8]:  # cap at 8 skills to avoid token bloat
        _add(cat.retrieve(skill, top_k=per_skill_k))

    return fused[:top_k]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def process_chat(messages: List[Message]) -> ChatResponse:
    """
    Given the full stateless conversation history, return the next agent reply.

    Strategy:
    1. Build a TF-IDF query from the last 2 user turns (for context richness).
    2. Retrieve top-15 relevant catalog items.
    3. Inject their full details into the prompt alongside the last user message.
    4. Call the LLM with retry on JSON parse failure.
    5. Validate all recommendation URLs against the catalog.
    """
    if not messages:
        raise HTTPException(status_code=422, detail="messages must not be empty")

    # Build retrieval query from ALL user turns so domain context accumulates
    user_turns = [m.content for m in messages if m.role == "user"]
    query = " ".join(user_turns)

    # Multi-query retrieval: run one query per detected skill/technology term
    # plus the full combined query, then merge. This prevents long multi-skill
    # JDs from diluting TF-IDF scores for individual technologies.
    retrieved = _multi_query_retrieve(query, top_k=25)
    context_injection = cat.format_retrieved_items(retrieved)

    valid_urls = cat.get_valid_urls()

    raw = ""
    data: dict = {}
    # Up to 4 attempts total: retries for both transient LLM 503s and JSON parse errors
    for attempt in range(4):
        try:
            if attempt > 0:
                # Brief backoff so transient Gemini overload clears
                time.sleep(min(2 ** (attempt - 1), 8))

            if attempt >= 2:
                # Later retries: nudge model to produce clean JSON
                stricter = Message(
                    role=messages[-1].role,
                    content=messages[-1].content + "\n\nIMPORTANT: Respond with valid JSON only.",
                )
                msgs = list(messages[:-1]) + [stricter]
            else:
                msgs = messages

            raw = _call_llm(msgs, context_injection if attempt == 0 else "")
            if not raw or not raw.strip():
                raise json.JSONDecodeError("empty response", "", 0)
            data = _parse_llm_output(raw)
            break  # success

        except json.JSONDecodeError as exc:
            logger.warning("JSON parse error (attempt %d): %s", attempt + 1, exc)
            if attempt == 3:
                logger.error("LLM returned unparseable JSON after all retries: %s", raw[:500])
                return ChatResponse(
                    reply="I encountered a technical issue. Please try again.",
                    recommendations=[],
                    end_of_conversation=False,
                )

        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            # Check if it's a transient server error worth retrying
            msg = str(exc).lower()
            is_transient = "503" in msg or "unavailable" in msg or "overloaded" in msg
            if is_transient and attempt < 3:
                logger.warning("Transient LLM error, will retry (attempt %d)", attempt + 1)
                continue
            # Rate limit → surface to caller
            if "429" in msg or "quota" in msg:
                raise HTTPException(status_code=429, detail="LLM rate limit reached. Please retry.")
            raise HTTPException(status_code=503, detail="LLM service unavailable.")

    recs = _validate_recommendations(data.get("recommendations") or [], valid_urls)
    return ChatResponse(
        reply=data.get("reply", ""),
        recommendations=recs,
        end_of_conversation=bool(data.get("end_of_conversation", False)),
    )
