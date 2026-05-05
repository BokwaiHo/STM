"""Slot-Scoped Retriever — retrieval with slot targeting, action-chain
reconstruction, and compression-aware reranking.

Implements the retrieval pipeline from Section 3.4 of the paper:
  1. Lexical candidate pass (BM25 via FTS5)
  2. Dense candidate pass (embedding similarity)
  3. Slot-scoped filtering
  4. Compression-aware reranking
  5. Action-chain reconstruction (optional)
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from stm.llm import LLMClient
from stm.schema import (
    CompressionLevel,
    EvidenceChunk,
    RetrievalRequest,
    ScoredChunk,
    Slot,
)
from stm.store import EvidenceStore


class SlotRetriever:
    """Retrieves evidence chunks with slot-aware scoring and action-chain support."""

    def __init__(
        self,
        store: EvidenceStore,
        llm: LLMClient | None = None,
        alpha: float = 0.35,  # similarity weight
        beta: float = 0.30,   # work-relevance weight
        gamma: float = 0.15,  # recency weight
        delta: float = 0.20,  # slot-bonus weight
    ):
        self.store = store
        self.llm = llm or LLMClient()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def retrieve(self, request: RetrievalRequest) -> list[ScoredChunk]:
        """Run the full retrieval pipeline.

        Steps:
          1. Gather lexical candidates (FTS5)
          2. Gather dense candidates (embedding similarity)
          3. Filter by target slots and max compression
          4. Score and rerank
          5. Optionally prepend the action chain
          6. Return top-k
        """
        candidates: dict[str, EvidenceChunk] = {}

        # 1. Lexical candidates
        for slot in (request.target_slots or list(Slot)):
            fts_results = self.store.search_fts(
                request.query, slot=slot, limit=50
            )
            for c in fts_results:
                candidates[c.chunk_id] = c

        # 2. Dense candidates
        dense_results = self._dense_search(request.query, top_n=100)
        for c in dense_results:
            candidates[c.chunk_id] = c

        # 3. Filter
        filtered = self._filter(
            list(candidates.values()),
            target_slots=request.target_slots,
            max_compression=request.max_compression,
        )

        # 4. Score and rank
        scored = self._score(
            filtered,
            query=request.query,
            work_item_ids=request.work_item_ids,
            target_slots=request.target_slots,
        )
        scored.sort(key=lambda sc: sc.score, reverse=True)

        # 5. Action-chain reconstruction
        if request.reconstruct_action_chain and request.work_item_ids:
            chain_chunks = []
            for wid in request.work_item_ids:
                chain = self.store.get_action_chain(wid)
                for c in chain:
                    if c.chunk_id not in {sc.chunk.chunk_id for sc in scored}:
                        chain_chunks.append(
                            ScoredChunk(
                                chunk=c,
                                score=1.0,  # Action chain gets top priority
                                score_breakdown={"action_chain": 1.0},
                            )
                        )
            # Prepend action chain before ranked results
            scored = chain_chunks + scored

        # 6. Top-k
        return scored[: request.top_k]

    # ------------------------------------------------------------------
    # Dense search
    # ------------------------------------------------------------------

    def _dense_search(self, query: str, top_n: int = 100) -> list[EvidenceChunk]:
        """Embedding-based retrieval over all active chunks."""
        query_emb = self.llm.embed([query])[0]
        query_vec = np.array(query_emb, dtype=np.float32)

        all_chunks = self.store.get_all_active_chunks()
        if not all_chunks:
            return []

        # Embed chunks that don't have embeddings yet
        needs_embedding = [c for c in all_chunks if c.embedding is None]
        if needs_embedding:
            texts = [c.content[:2000] for c in needs_embedding]  # Truncate for embedding
            embeddings = self.llm.embed(texts)
            for chunk, emb in zip(needs_embedding, embeddings):
                chunk.embedding = emb
                self.store.update_chunk(chunk)

        # Compute similarities
        scored_chunks: list[tuple[EvidenceChunk, float]] = []
        for chunk in all_chunks:
            if chunk.embedding is None:
                continue
            chunk_vec = np.array(chunk.embedding, dtype=np.float32)
            sim = float(np.dot(query_vec, chunk_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec) + 1e-9
            ))
            scored_chunks.append((chunk, sim))

        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored_chunks[:top_n]]

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _filter(
        self,
        chunks: list[EvidenceChunk],
        target_slots: list[Slot] | None,
        max_compression: CompressionLevel,
    ) -> list[EvidenceChunk]:
        result = []
        for c in chunks:
            if c.compression_level.value > max_compression.value:
                continue
            if target_slots and c.slot not in target_slots:
                continue
            result.append(c)
        return result

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        chunks: list[EvidenceChunk],
        query: str,
        work_item_ids: list[str],
        target_slots: list[Slot] | None,
    ) -> list[ScoredChunk]:
        """Compute the composite reranking score for each chunk.

        Score(c) = α·Sim(q,c) + β·WorkRel(c,g) + γ·Recency(c) + δ·SlotBonus(c,S)
        """
        if not chunks:
            return []

        # Pre-compute query embedding for similarity
        query_emb = np.array(self.llm.embed([query])[0], dtype=np.float32)

        # Find the most recent turn index for recency computation
        max_turn = max((c.turn_index for c in chunks), default=0)

        results: list[ScoredChunk] = []
        for c in chunks:
            # Similarity
            if c.embedding is not None:
                c_vec = np.array(c.embedding, dtype=np.float32)
                sim = float(np.dot(query_emb, c_vec) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(c_vec) + 1e-9
                ))
            else:
                sim = 0.0

            # Work relevance
            if work_item_ids:
                overlap = set(c.work_item_ids) & set(work_item_ids)
                work_rel = 1.0 if overlap else 0.0
            else:
                work_rel = 0.5  # Neutral when no work item specified

            # Recency (exponential decay based on turn distance)
            turn_distance = max_turn - c.turn_index
            recency = math.exp(-turn_distance / 50.0)  # τ = 50 steps

            # Slot bonus
            slot_bonus = 1.0 if (target_slots and c.slot in target_slots) else 0.0

            # Composite score
            score = (
                self.alpha * sim
                + self.beta * work_rel
                + self.gamma * recency
                + self.delta * slot_bonus
            )

            results.append(
                ScoredChunk(
                    chunk=c,
                    score=score,
                    score_breakdown={
                        "similarity": round(sim, 4),
                        "work_relevance": round(work_rel, 4),
                        "recency": round(recency, 4),
                        "slot_bonus": round(slot_bonus, 4),
                    },
                )
            )

        return results

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def retrieve_action_chain(self, work_item_id: str) -> list[EvidenceChunk]:
        """Retrieve the full action chain for a work item, ordered by turn index."""
        return self.store.get_action_chain(work_item_id)

    def retrieve_decision_history(self, work_item_id: str) -> list[EvidenceChunk]:
        """Retrieve all reasoning-slot chunks linked to a work item."""
        all_reasoning = self.store.get_chunks_by_slot(Slot.REASONING, limit=500)
        return [
            c for c in all_reasoning
            if work_item_id in c.work_item_ids
        ]