"""Core data schema for Structured Turn Memory.

Defines the StructuredTurnRecord and all supporting types. Each agent turn
is decomposed into four semantically typed slots: Observation, Reasoning,
Action, and Outcome.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Slot(str, enum.Enum):
    OBSERVATION = "observation"
    REASONING = "reasoning"
    ACTION = "action"
    OUTCOME = "outcome"


class CompressionLevel(int, enum.Enum):
    RAW = 0
    SLOT_SUMMARIZED = 1
    EPISODE_MERGED = 2
    ARCHIVED = 3


class LifecycleState(str, enum.Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


# ---------------------------------------------------------------------------
# Slot content models
# ---------------------------------------------------------------------------

class ToolResult(BaseModel):
    tool_name: str
    input_summary: str
    output_summary: str


class RecalledEvidence(BaseModel):
    evidence_id: str
    reason: str


class ObservationSlot(BaseModel):
    """What the agent perceived at the start of this turn."""
    user_message: str = ""
    tool_results: list[ToolResult] = Field(default_factory=list)
    environment_signals: list[str] = Field(default_factory=list)
    recalled_evidence: list[RecalledEvidence] = Field(default_factory=list)


class Decision(BaseModel):
    choice: str
    rationale: str


class ReasoningSlot(BaseModel):
    """What the agent thought, decided, and planned during this turn."""
    intent_resolution: str = ""
    plan_assessment: str = ""
    decision_trace: list[Decision] = Field(default_factory=list)
    constraint_notes: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    name: str
    input_summary: str
    output_summary: str


class WorkMutation(BaseModel):
    mutation_type: str  # created | advanced | blocked | closed
    target: str
    new_state: str


class ActionSlot(BaseModel):
    """What the agent did, produced, or committed during this turn."""
    response_summary: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    work_mutations: list[WorkMutation] = Field(default_factory=list)
    artifact_mutations: list[str] = Field(default_factory=list)


class OutcomeSlot(BaseModel):
    """The result of the agent's actions."""
    success_signal: bool | None = None  # True / False / None for partial
    user_feedback: str = ""
    error_events: list[str] = Field(default_factory=list)
    open_threads: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Structured turn record
# ---------------------------------------------------------------------------

class StructuredTurnRecord(BaseModel):
    """A single agent turn decomposed into four semantic slots.

    This is the canonical storage unit for STM. Each record is written to
    the evidence store after a turn completes, with per-slot chunks indexed
    independently for slot-scoped retrieval.
    """

    turn_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    session_id: str = ""
    workspace_id: str = ""
    work_item_ids: list[str] = Field(default_factory=list)
    turn_index: int = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    observation: ObservationSlot = Field(default_factory=ObservationSlot)
    reasoning: ReasoningSlot = Field(default_factory=ReasoningSlot)
    action: ActionSlot = Field(default_factory=ActionSlot)
    outcome: OutcomeSlot = Field(default_factory=OutcomeSlot)

    compression_level: CompressionLevel = CompressionLevel.RAW
    lifecycle_state: LifecycleState = LifecycleState.ACTIVE
    original_token_count: int = 0

    def get_slot(self, slot: Slot) -> BaseModel:
        return getattr(self, slot.value)

    def slot_text(self, slot: Slot) -> str:
        """Render a slot as a flat string for embedding / retrieval."""
        obj = self.get_slot(slot)
        return obj.model_dump_json(indent=None)


# ---------------------------------------------------------------------------
# Evidence chunk (per-slot index unit)
# ---------------------------------------------------------------------------

class EvidenceChunk(BaseModel):
    """A single slot chunk stored in the evidence index.

    Each StructuredTurnRecord produces up to four chunks (one per slot).
    Chunks are the atomic unit for retrieval and embedding.
    """

    chunk_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    turn_id: str
    session_id: str = ""
    work_item_ids: list[str] = Field(default_factory=list)
    slot: Slot
    content: str
    summary: str = ""
    token_count: int = 0
    compression_level: CompressionLevel = CompressionLevel.RAW
    turn_index: int = 0
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    embedding: list[float] | None = None
    lifecycle_state: LifecycleState = LifecycleState.ACTIVE


# ---------------------------------------------------------------------------
# Work episode summary (Level 2 compression output)
# ---------------------------------------------------------------------------

class WorkEpisodeSummary(BaseModel):
    """Merged summary of adjacent turns sharing the same work item."""

    episode_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    work_item_id: str
    session_id: str = ""
    source_turn_ids: list[str] = Field(default_factory=list)
    net_observation: str = ""
    net_decision_chain: str = ""
    net_state_change: str = ""
    final_outcome: str = ""
    compression_level: CompressionLevel = CompressionLevel.EPISODE_MERGED
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Retrieval request / response
# ---------------------------------------------------------------------------

class RetrievalRequest(BaseModel):
    query: str
    session_id: str = ""
    work_item_ids: list[str] = Field(default_factory=list)
    target_slots: list[Slot] | None = None  # None = all slots
    max_compression: CompressionLevel = CompressionLevel.EPISODE_MERGED
    top_k: int = 20
    reconstruct_action_chain: bool = False


class ScoredChunk(BaseModel):
    chunk: EvidenceChunk
    score: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)