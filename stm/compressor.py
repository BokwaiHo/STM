"""Slot-Aware Compressor — graduated compression with slot-specific strategies.

Implements four compression levels:
  Level 0 (raw)            → no compression, full record retained
  Level 1 (slot-summarized) → each slot independently compressed
  Level 2 (episode-merged)  → adjacent turns with shared work items merged
  Level 3 (archived)        → reduced to a single memory record
"""

from __future__ import annotations

from stm.llm import LLMClient
from stm.schema import (
    CompressionLevel,
    EvidenceChunk,
    Slot,
    StructuredTurnRecord,
    WorkEpisodeSummary,
)

# Minimum token count for the action slot after compression.
DEFAULT_ACTION_FLOOR = 40

# ---------------------------------------------------------------------------
# Per-slot compression prompts
# ---------------------------------------------------------------------------

_SLOT_PROMPTS: dict[Slot, str] = {
    Slot.OBSERVATION: (
        "Compress this observation record. Extract user intent and key entities. "
        "Retain all evidence IDs with one-line recall reasons. "
        "Drop verbose tool outputs except numerical results. "
        "Output compressed JSON only."
    ),
    Slot.REASONING: (
        "Compress this reasoning record. Retain each decision and its one-sentence "
        "rationale. Drop deliberation alternatives and intermediate evaluation steps. "
        "Output compressed JSON only."
    ),
    Slot.ACTION: (
        "Compress this action record. Preserve EVERY tool call with name, "
        "one-line input summary, one-line output summary. Preserve EVERY work "
        "mutation with type, target, and new state. Minimum output: 40 tokens. "
        "Output compressed JSON only."
    ),
    Slot.OUTCOME: (
        "Compress this outcome record. Retain success signal, user feedback "
        "verbatim if present, and open threads. Output compressed JSON only."
    ),
}

_MERGE_PROMPT = (
    "You are merging multiple compressed turn records that share the same work item "
    "into a single episode summary. Produce a JSON object with keys: "
    "net_observation, net_decision_chain, net_state_change, final_outcome. "
    "Retain the first significant input and the last significant input. "
    "Retain the net decision chain (not intermediate deliberation). "
    "Retain the net state change and final artifacts. "
    "Output valid JSON only."
)

_ARCHIVE_PROMPT = (
    "Reduce this work episode to an archival memory record. Produce a JSON "
    "object with keys: goal, decisions, produced, outcome, corrections. "
    "Each value is a concise string. Output valid JSON only."
)


class SlotCompressor:
    """Compresses structured turn records through graduated levels."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        action_floor: int = DEFAULT_ACTION_FLOOR,
    ):
        self.llm = llm or LLMClient()
        self.action_floor = action_floor

    # ------------------------------------------------------------------
    # Level 0 → 1: Slot-summarized
    # ------------------------------------------------------------------

    def compress_to_level1(
        self, record: StructuredTurnRecord
    ) -> dict[Slot, str]:
        """Compress each slot independently. Returns slot → compressed content."""
        results: dict[Slot, str] = {}
        for slot in Slot:
            raw_content = record.slot_text(slot)
            if not raw_content or raw_content in ('{}', '""'):
                results[slot] = raw_content
                continue

            compressed = self.llm.chat(
                system=_SLOT_PROMPTS[slot],
                user=raw_content,
                max_tokens=1024,
            )

            # Enforce action floor
            if slot == Slot.ACTION:
                token_count = LLMClient.count_tokens(compressed)
                if token_count < self.action_floor:
                    # If compression was too aggressive, keep the original
                    compressed = raw_content

            results[slot] = compressed

        return results

    def compress_chunk_to_level1(self, chunk: EvidenceChunk) -> EvidenceChunk:
        """Compress a single chunk in-place to Level 1."""
        if chunk.compression_level >= CompressionLevel.SLOT_SUMMARIZED:
            return chunk  # Already compressed

        compressed = self.llm.chat(
            system=_SLOT_PROMPTS[chunk.slot],
            user=chunk.content,
            max_tokens=1024,
        )

        # Enforce action floor
        if chunk.slot == Slot.ACTION:
            token_count = LLMClient.count_tokens(compressed)
            if token_count < self.action_floor:
                compressed = chunk.content

        chunk.summary = chunk.content[:200]  # Keep first 200 chars as summary
        chunk.content = compressed
        chunk.token_count = LLMClient.count_tokens(compressed)
        chunk.compression_level = CompressionLevel.SLOT_SUMMARIZED
        return chunk

    # ------------------------------------------------------------------
    # Level 1 → 2: Episode-merged
    # ------------------------------------------------------------------

    def merge_to_episode(
        self,
        turns: list[StructuredTurnRecord],
        work_item_id: str,
    ) -> WorkEpisodeSummary:
        """Merge adjacent turns sharing a work item into an episode summary."""
        # Assemble all slot-summarized content for the merge prompt
        turn_summaries = []
        for t in turns:
            entry = {
                "turn_index": t.turn_index,
                "observation": t.slot_text(Slot.OBSERVATION),
                "reasoning": t.slot_text(Slot.REASONING),
                "action": t.slot_text(Slot.ACTION),
                "outcome": t.slot_text(Slot.OUTCOME),
            }
            turn_summaries.append(entry)

        import json

        user_content = json.dumps(turn_summaries, indent=2)
        merged = self.llm.chat_json(
            system=_MERGE_PROMPT,
            user=user_content,
            max_tokens=2048,
        )

        return WorkEpisodeSummary(
            work_item_id=work_item_id,
            session_id=turns[0].session_id if turns else "",
            source_turn_ids=[t.turn_id for t in turns],
            net_observation=merged.get("net_observation", ""),
            net_decision_chain=merged.get("net_decision_chain", ""),
            net_state_change=merged.get("net_state_change", ""),
            final_outcome=merged.get("final_outcome", ""),
        )

    # ------------------------------------------------------------------
    # Level 2 → 3: Archived
    # ------------------------------------------------------------------

    def archive_episode(self, episode: WorkEpisodeSummary) -> dict[str, str]:
        """Reduce an episode to an archival memory record."""
        import json

        user_content = json.dumps(
            {
                "net_observation": episode.net_observation,
                "net_decision_chain": episode.net_decision_chain,
                "net_state_change": episode.net_state_change,
                "final_outcome": episode.final_outcome,
            }
        )
        return self.llm.chat_json(
            system=_ARCHIVE_PROMPT,
            user=user_content,
            max_tokens=512,
        )