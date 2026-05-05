"""Slot Extractor — the Observation Pipeline.

Decomposes a raw agent turn transcript into a StructuredTurnRecord with
four semantic slots: Observation, Reasoning, Action, Outcome.
"""

from __future__ import annotations

from stm.llm import LLMClient
from stm.schema import (
    ActionSlot,
    CompressionLevel,
    Decision,
    ObservationSlot,
    OutcomeSlot,
    ReasoningSlot,
    RecalledEvidence,
    StructuredTurnRecord,
    ToolCall,
    ToolResult,
    WorkMutation,
)

_SYSTEM_PROMPT = """\
You are extracting a structured record from a completed agent turn.
Given the raw turn transcript, tool calls, and execution context,
produce a JSON object with exactly four keys:
"observation", "reasoning", "action", "outcome".

observation:
  user_message: string — the human's input
  tool_results: [{tool_name, input_summary, output_summary}] — outputs from tools
  environment_signals: [string] — system events, errors before reasoning
  recalled_evidence: [{evidence_id, reason}] — evidence injected into context

reasoning:
  intent_resolution: string — what the turn is about (1 sentence)
  plan_assessment: string — plan state before/after
  decision_trace: [{choice, rationale}] — key decisions made
  constraint_notes: [string] — binding constraints

action:
  response_summary: string — compressed agent reply
  tool_calls: [{name, input_summary, output_summary}]
  work_mutations: [{mutation_type, target, new_state}]
  artifact_mutations: [string]

outcome:
  success_signal: true | false | null
  user_feedback: string
  error_events: [string]
  open_threads: [string]

Rules:
- Preserve EVERY tool call and work mutation. Never omit actions.
- Keep the action section at least 40 tokens.
- Output valid JSON only. No markdown fences, no commentary.
"""


class SlotExtractor:
    """Decomposes raw turn transcripts into StructuredTurnRecords."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    def extract(
        self,
        raw_transcript: str,
        session_id: str = "",
        workspace_id: str = "",
        work_item_ids: list[str] | None = None,
        turn_index: int = 0,
    ) -> StructuredTurnRecord:
        """Extract a structured record from a raw turn transcript.

        If the LLM is unavailable (no API key), falls back to a minimal
        heuristic extraction that places the entire transcript in the
        observation slot.
        """
        data = self.llm.chat_json(
            system=_SYSTEM_PROMPT,
            user=raw_transcript,
        )

        record = StructuredTurnRecord(
            session_id=session_id,
            workspace_id=workspace_id,
            work_item_ids=work_item_ids or [],
            turn_index=turn_index,
            compression_level=CompressionLevel.RAW,
            original_token_count=LLMClient.count_tokens(raw_transcript),
        )

        # Parse observation
        obs = data.get("observation", {})
        if isinstance(obs, dict):
            record.observation = ObservationSlot(
                user_message=obs.get("user_message", ""),
                tool_results=[
                    ToolResult(**tr)
                    for tr in obs.get("tool_results", [])
                    if isinstance(tr, dict)
                ],
                environment_signals=obs.get("environment_signals", []),
                recalled_evidence=[
                    RecalledEvidence(**re)
                    for re in obs.get("recalled_evidence", [])
                    if isinstance(re, dict)
                ],
            )

        # Parse reasoning
        rea = data.get("reasoning", {})
        if isinstance(rea, dict):
            record.reasoning = ReasoningSlot(
                intent_resolution=rea.get("intent_resolution", ""),
                plan_assessment=rea.get("plan_assessment", ""),
                decision_trace=[
                    Decision(**d)
                    for d in rea.get("decision_trace", [])
                    if isinstance(d, dict)
                ],
                constraint_notes=rea.get("constraint_notes", []),
            )

        # Parse action
        act = data.get("action", {})
        if isinstance(act, dict):
            record.action = ActionSlot(
                response_summary=act.get("response_summary", ""),
                tool_calls=[
                    ToolCall(**tc)
                    for tc in act.get("tool_calls", [])
                    if isinstance(tc, dict)
                ],
                work_mutations=[
                    WorkMutation(**wm)
                    for wm in act.get("work_mutations", [])
                    if isinstance(wm, dict)
                ],
                artifact_mutations=act.get("artifact_mutations", []),
            )

        # Parse outcome
        out = data.get("outcome", {})
        if isinstance(out, dict):
            record.outcome = OutcomeSlot(
                success_signal=out.get("success_signal"),
                user_feedback=out.get("user_feedback", ""),
                error_events=out.get("error_events", []),
                open_threads=out.get("open_threads", []),
            )

        # Fallback: if extraction produced empty action, stuff transcript there
        if not data or not data.get("action"):
            record.observation.user_message = raw_transcript

        return record