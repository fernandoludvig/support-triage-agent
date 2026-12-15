"""OpenAI and Gemini drafts behind the same `Agent` protocol as `ClaudeAgent`.

Same system prompt, same user prompt, same JSON schema: the only thing that
changes between providers is the model. Each adapter leaves its provider's
reasoning settings at their defaults and records `last_usage` as
(input tokens, output tokens including reasoning) so the runner can price it.
"""

from __future__ import annotations

import json
import time

from triage.agent import DRAFT_SCHEMA, SYSTEM, build_prompt
from triage.schemas import Action, AgentDraft, Retrieved, Ticket


def _refusal(provider: str) -> AgentDraft:
    return AgentDraft(action=Action.ESCALATE, reason=f"model_refusal:{provider}")


class OpenAIAgent:
    def __init__(self, model: str, client) -> None:
        self.model = model
        self.client = client
        self.last_usage: tuple[int, int] = (0, 0)

    def draft(self, ticket: Ticket, retrieved: list[Retrieved]) -> AgentDraft:
        r = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM,
            input=build_prompt(ticket, retrieved),
            text={"format": {"type": "json_schema", "name": "draft", "schema": DRAFT_SCHEMA, "strict": True}},
            max_output_tokens=16000,
            store=False,
        )
        self.last_usage = (r.usage.input_tokens, r.usage.output_tokens)
        if r.status == "incomplete":
            raise RuntimeError(f"incomplete response: {r.incomplete_details}")
        refused = any(
            c.type == "refusal" for item in r.output if item.type == "message" for c in item.content
        )
        if refused or not r.output_text:
            return _refusal("openai")
        return AgentDraft.model_validate(json.loads(r.output_text))


class GeminiAgent:
    def __init__(self, model: str, client, retries: int = 6) -> None:
        self.model = model
        self.client = client
        self.retries = retries
        self.last_usage: tuple[int, int] = (0, 0)

    def draft(self, ticket: Ticket, retrieved: list[Retrieved]) -> AgentDraft:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM,
            response_mime_type="application/json",
            response_json_schema=DRAFT_SCHEMA,
            max_output_tokens=16000,
        )
        for attempt in range(self.retries + 1):
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=build_prompt(ticket, retrieved), config=config
                )
                break
            except (errors.ClientError, errors.ServerError) as e:
                # 429: free-tier per-minute quota. 503: "high demand", transient.
                # Back off instead of recording the case as an error.
                if e.code not in (429, 503) or attempt == self.retries:
                    raise
                time.sleep(20 * (attempt + 1))
        u = r.usage_metadata
        self.last_usage = (
            u.prompt_token_count or 0,
            (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
        )
        if not r.text:  # blocked by safety filters or empty candidate
            return _refusal("gemini")
        return AgentDraft.model_validate(json.loads(r.text))
