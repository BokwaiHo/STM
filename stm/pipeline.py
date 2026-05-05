"""STM Pipeline — the top-level orchestrator that ties together extraction,
storage, compression, and retrieval.

This is the main entry point for integrating STM into an agent loop:

    pipeline = STMPipeline()

    # After each turn completes:
    record = pipeline.ingest(raw_transcript, session_id=..., work_item_ids=[...])

    # At retrieval time:
    results = pipeline.retrieve("why did we choose WebSocket?", target_slots=[Slot.REASONING])

    # Maintenance (end of session or periodic):
    pipeline.compress_session(session_id)
"""

from __future__ import annotations

from pathlib import Path

from stm.compressor import SlotCompressor
from stm.extractor import SlotExtractor
from stm.llm import LLMClient
from stm.retriever import SlotRetriever
from stm.schema import (
    CompressionLevel,
    EvidenceChunk,
    RetrievalRequest,
    ScoredChunk,
    Slot,
    StructuredTurnRecord,
    WorkEpisodeSummary,
)
from stm.store import EvidenceStore


class STMPipeline:
    """Top-level orchestrator for Structured Turn Memory.

    Lifecycle:
      1. ingest()    — extract slots from raw transcript, store, embed
      2. retrieve()  — slot-scoped retrieval with action-chain support
      3. compress_*  — background compression triggers

    Parameters:
        db_path: Path to SQLite database (":memory:" for in-memory)
        raw_retention: Number of recent turns to keep at Level 0 per session
        action_floor: Minimum token count for action slot after compression
        chat_model: LLM model name for extraction and compression
        embedding_model: Model name for embeddings
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        raw_retention: int = 8,
        action_floor: int = 40,
        chat_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        api_key: str | None = None,
    ):
        self.raw_retention = raw_retention
        self.llm = LLMClient(
            chat_model=chat_model,
            embedding_model=embedding_model,
            api_key=api_key,
        )
        self.store = EvidenceStore(db_path=db_path, llm=self.llm)
        self.extractor = SlotExtractor(llm=self.llm)
        self.compressor = SlotCompressor(llm=self.llm, action_floor=action_floor)
        self.retriever = SlotRetriever(store=self.store, llm=self.llm)

        self._turn_counters: dict[str, int] = {}  # session_id → next turn index

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------
    # 1. Ingestion
    # ------------------------------------------------------------------

    def ingest(
        self,
        raw_transcript: str,
        session_id: str = "default",
        workspace_id: str = "",
        work_item_ids: list[str] | None = None,
    ) -> StructuredTurnRecord:
        """Extract slots from a raw turn transcript, store, and index.

        This is called after each agent turn completes. It:
          1. Runs the slot extractor to decompose the transcript
          2. Writes the StructuredTurnRecord and per-slot chunks to the store
          3. Triggers compression if the raw buffer exceeds the retention window

        Returns the stored StructuredTurnRecord.
        """
        # Assign turn index
        turn_index = self._turn_counters.get(session_id, 0)
        self._turn_counters[session_id] = turn_index + 1

        # Extract
        record = self.extractor.extract(
            raw_transcript=raw_transcript,
            session_id=session_id,
            workspace_id=workspace_id,
            work_item_ids=work_item_ids,
            turn_index=turn_index,
        )

        # Store
        chunks = self.store.write_turn(record)

        # Embed chunks eagerly
        self._embed_chunks(chunks)

        # Check if compression is needed
        active_count = self.store.count_active_turns(session_id)
        if active_count > self.raw_retention:
            self._compress_oldest(session_id)

        return record

    # ------------------------------------------------------------------
    # 2. Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        target_slots: list[Slot] | None = None,
        work_item_ids: list[str] | None = None,
        top_k: int = 20,
        reconstruct_action_chain: bool = False,
    ) -> list[ScoredChunk]:
        """Retrieve relevant evidence chunks with slot-scoped scoring.

        Args:
            query: Natural language retrieval query
            target_slots: Restrict to specific slots (None = all)
            work_item_ids: Boost chunks linked to these work items
            top_k: Number of results to return
            reconstruct_action_chain: If True, prepend the full action chain
                for the specified work items

        Returns:
            List of ScoredChunk results, highest score first.
        """
        request = RetrievalRequest(
            query=query,
            work_item_ids=work_item_ids or [],
            target_slots=target_slots,
            top_k=top_k,
            reconstruct_action_chain=reconstruct_action_chain,
        )
        return self.retriever.retrieve(request)

    def get_action_chain(self, work_item_id: str) -> list[EvidenceChunk]:
        """Retrieve the full action chain for a work item."""
        return self.retriever.retrieve_action_chain(work_item_id)

    def get_decision_history(self, work_item_id: str) -> list[EvidenceChunk]:
        """Retrieve all reasoning chunks for a work item."""
        return self.retriever.retrieve_decision_history(work_item_id)

    # ------------------------------------------------------------------
    # 3. Compression
    # ------------------------------------------------------------------

    def compress_session(self, session_id: str) -> int:
        """Compress all raw turns in a session to Level 1.

        Call this at session end or as a periodic maintenance task.
        Returns the number of turns compressed.
        """
        raw_turns = self.store.get_oldest_raw_turns(session_id, limit=1000)
        count = 0
        for record in raw_turns:
            self._compress_turn_to_level1(record)
            count += 1
        return count

    def merge_work_episodes(
        self, session_id: str, work_item_id: str
    ) -> WorkEpisodeSummary | None:
        """Merge Level-1 turns sharing a work item into a Level-2 episode.

        Call this at session end or when a work item changes state.
        """
        # Find all turns for this work item in this session
        action_chunks = self.store.get_action_chain(work_item_id)
        session_chunks = [c for c in action_chunks if c.session_id == session_id]

        if len(session_chunks) < 2:
            return None  # Not enough turns to merge

        # Load the full turn records
        turns = []
        for chunk in session_chunks:
            record = self.store.get_turn(chunk.turn_id)
            if record:
                turns.append(record)

        if len(turns) < 2:
            return None

        # Merge
        episode = self.compressor.merge_to_episode(turns, work_item_id)

        # Mark source turns as superseded
        for t in turns:
            self.store.supersede_turn(t.turn_id)

        return episode

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compress_oldest(self, session_id: str) -> None:
        """Compress the oldest raw turns beyond the retention window."""
        excess = self.store.count_active_turns(session_id) - self.raw_retention
        if excess <= 0:
            return

        oldest = self.store.get_oldest_raw_turns(session_id, limit=excess)
        for record in oldest:
            self._compress_turn_to_level1(record)

    def _compress_turn_to_level1(self, record: StructuredTurnRecord) -> None:
        """Compress a single turn's chunks to Level 1."""
        chunks = self.store.get_chunks_for_turn(record.turn_id)
        for chunk in chunks:
            if chunk.compression_level == CompressionLevel.RAW:
                compressed = self.compressor.compress_chunk_to_level1(chunk)
                self.store.update_chunk(compressed)

    def _embed_chunks(self, chunks: list[EvidenceChunk]) -> None:
        """Compute and store embeddings for a batch of chunks."""
        texts = [c.content[:2000] for c in chunks]
        if not texts:
            return
        embeddings = self.llm.embed(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
            self.store.update_chunk(chunk)