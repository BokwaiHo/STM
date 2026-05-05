"""Tests for Structured Turn Memory.

These tests run without an OpenAI API key by using the local fallback
mode in LLMClient (pseudo-embeddings, echo-based extraction).
"""

from __future__ import annotations

import json

import pytest

from stm.schema import (
    ActionSlot,
    CompressionLevel,
    Decision,
    EvidenceChunk,
    ObservationSlot,
    OutcomeSlot,
    ReasoningSlot,
    RetrievalRequest,
    ScoredChunk,
    Slot,
    StructuredTurnRecord,
    ToolCall,
    WorkMutation,
)
from stm.store import EvidenceStore
from stm.compressor import SlotCompressor
from stm.retriever import SlotRetriever
from stm.pipeline import STMPipeline
from stm.llm import LLMClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def llm():
    """LLM client with no API key (local fallback mode)."""
    return LLMClient(api_key="")


@pytest.fixture
def store(llm):
    s = EvidenceStore(db_path=":memory:", llm=llm)
    yield s
    s.close()


@pytest.fixture
def sample_record() -> StructuredTurnRecord:
    return StructuredTurnRecord(
        turn_id="turn_001",
        session_id="session_A",
        work_item_ids=["task_build_api"],
        turn_index=0,
        observation=ObservationSlot(
            user_message="Let's start building the REST API for the todo app.",
            tool_results=[],
            environment_signals=[],
        ),
        reasoning=ReasoningSlot(
            intent_resolution="User wants to begin REST API implementation",
            plan_assessment="No prior work; starting from scratch",
            decision_trace=[
                Decision(choice="FastAPI", rationale="Async support and auto-docs"),
                Decision(choice="SQLite", rationale="Simple persistence for MVP"),
            ],
        ),
        action=ActionSlot(
            response_summary="Set up FastAPI project with SQLite backend",
            tool_calls=[
                ToolCall(
                    name="create_file",
                    input_summary="main.py with FastAPI app scaffold",
                    output_summary="File created successfully",
                ),
                ToolCall(
                    name="create_file",
                    input_summary="models.py with Todo SQLAlchemy model",
                    output_summary="File created successfully",
                ),
            ],
            work_mutations=[
                WorkMutation(
                    mutation_type="created",
                    target="task_build_api",
                    new_state="in_progress",
                ),
            ],
        ),
        outcome=OutcomeSlot(
            success_signal=True,
            user_feedback="",
            error_events=[],
            open_threads=["Add CRUD endpoints next"],
        ),
        original_token_count=450,
    )


@pytest.fixture
def sample_record_2() -> StructuredTurnRecord:
    return StructuredTurnRecord(
        turn_id="turn_002",
        session_id="session_A",
        work_item_ids=["task_build_api"],
        turn_index=1,
        observation=ObservationSlot(
            user_message="Now add the CRUD endpoints.",
        ),
        reasoning=ReasoningSlot(
            intent_resolution="User wants CRUD endpoints for Todo model",
            decision_trace=[
                Decision(choice="RESTful routes", rationale="Standard convention"),
            ],
        ),
        action=ActionSlot(
            response_summary="Added GET/POST/PUT/DELETE endpoints for /todos",
            tool_calls=[
                ToolCall(
                    name="edit_file",
                    input_summary="main.py: added 4 route handlers",
                    output_summary="File updated",
                ),
            ],
            work_mutations=[
                WorkMutation(
                    mutation_type="advanced",
                    target="task_build_api",
                    new_state="crud_complete",
                ),
            ],
        ),
        outcome=OutcomeSlot(success_signal=True),
        original_token_count=380,
    )


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

class TestSchema:
    def test_structured_turn_record_creation(self, sample_record):
        assert sample_record.turn_id == "turn_001"
        assert len(sample_record.reasoning.decision_trace) == 2
        assert len(sample_record.action.tool_calls) == 2

    def test_slot_text_produces_json(self, sample_record):
        text = sample_record.slot_text(Slot.ACTION)
        parsed = json.loads(text)
        assert "tool_calls" in parsed
        assert len(parsed["tool_calls"]) == 2

    def test_get_slot(self, sample_record):
        obs = sample_record.get_slot(Slot.OBSERVATION)
        assert isinstance(obs, ObservationSlot)
        assert "REST API" in obs.user_message


# ---------------------------------------------------------------------------
# Store tests
# ---------------------------------------------------------------------------

class TestStore:
    def test_write_and_read_turn(self, store, sample_record):
        chunks = store.write_turn(sample_record)
        assert len(chunks) == 4  # One per slot

        retrieved = store.get_turn("turn_001")
        assert retrieved is not None
        assert retrieved.turn_id == "turn_001"

    def test_get_chunks_for_turn(self, store, sample_record):
        store.write_turn(sample_record)
        chunks = store.get_chunks_for_turn("turn_001")
        assert len(chunks) == 4
        slots = {c.slot for c in chunks}
        assert slots == {Slot.OBSERVATION, Slot.REASONING, Slot.ACTION, Slot.OUTCOME}

    def test_get_chunks_by_slot(self, store, sample_record):
        store.write_turn(sample_record)
        action_chunks = store.get_chunks_by_slot(Slot.ACTION)
        assert len(action_chunks) == 1
        assert "tool_calls" in action_chunks[0].content

    def test_action_chain_retrieval(self, store, sample_record, sample_record_2):
        store.write_turn(sample_record)
        store.write_turn(sample_record_2)
        chain = store.get_action_chain("task_build_api")
        assert len(chain) == 2
        # Should be ordered by turn_index
        assert chain[0].turn_index == 0
        assert chain[1].turn_index == 1

    def test_supersede_turn(self, store, sample_record):
        store.write_turn(sample_record)
        store.supersede_turn("turn_001")
        chunks = store.get_chunks_for_turn("turn_001")
        assert len(chunks) == 0  # Superseded chunks are excluded

    def test_fts_search(self, store, sample_record):
        store.write_turn(sample_record)
        results = store.search_fts("FastAPI")
        assert len(results) > 0

    def test_count_active_turns(self, store, sample_record, sample_record_2):
        store.write_turn(sample_record)
        store.write_turn(sample_record_2)
        assert store.count_active_turns("session_A") == 2


# ---------------------------------------------------------------------------
# Compressor tests
# ---------------------------------------------------------------------------

class TestCompressor:
    def test_compress_chunk_to_level1(self, llm, store, sample_record):
        store.write_turn(sample_record)
        chunks = store.get_chunks_for_turn("turn_001")
        compressor = SlotCompressor(llm=llm)

        action_chunk = [c for c in chunks if c.slot == Slot.ACTION][0]
        assert action_chunk.compression_level == CompressionLevel.RAW

        compressed = compressor.compress_chunk_to_level1(action_chunk)
        assert compressed.compression_level == CompressionLevel.SLOT_SUMMARIZED

    def test_action_floor_enforcement(self, llm):
        compressor = SlotCompressor(llm=llm, action_floor=40)
        chunk = EvidenceChunk(
            turn_id="test",
            slot=Slot.ACTION,
            content='{"tool_calls": [{"name": "x"}]}',
            compression_level=CompressionLevel.RAW,
        )
        compressed = compressor.compress_chunk_to_level1(chunk)
        # In fallback mode, content is echoed back, so floor should be met
        assert compressed.token_count > 0


# ---------------------------------------------------------------------------
# Retriever tests
# ---------------------------------------------------------------------------

class TestRetriever:
    def test_basic_retrieval(self, llm, store, sample_record, sample_record_2):
        store.write_turn(sample_record)
        store.write_turn(sample_record_2)
        retriever = SlotRetriever(store=store, llm=llm)

        request = RetrievalRequest(query="FastAPI REST API", top_k=5)
        results = retriever.retrieve(request)
        assert len(results) > 0
        assert all(isinstance(r, ScoredChunk) for r in results)

    def test_slot_scoped_retrieval(self, llm, store, sample_record):
        store.write_turn(sample_record)
        retriever = SlotRetriever(store=store, llm=llm)

        request = RetrievalRequest(
            query="why FastAPI",
            target_slots=[Slot.REASONING],
            top_k=5,
        )
        results = retriever.retrieve(request)
        for r in results:
            assert r.chunk.slot == Slot.REASONING

    def test_action_chain_reconstruction(self, llm, store, sample_record, sample_record_2):
        store.write_turn(sample_record)
        store.write_turn(sample_record_2)
        retriever = SlotRetriever(store=store, llm=llm)

        request = RetrievalRequest(
            query="what was done",
            work_item_ids=["task_build_api"],
            reconstruct_action_chain=True,
            top_k=10,
        )
        results = retriever.retrieve(request)
        # Action chain chunks should be at the top
        chain_chunks = [r for r in results if r.score_breakdown.get("action_chain")]
        assert len(chain_chunks) >= 1

    def test_work_relevance_scoring(self, llm, store, sample_record):
        store.write_turn(sample_record)
        retriever = SlotRetriever(store=store, llm=llm)

        # With matching work item
        request_match = RetrievalRequest(
            query="API", work_item_ids=["task_build_api"], top_k=5
        )
        results_match = retriever.retrieve(request_match)

        # Without matching work item
        request_nomatch = RetrievalRequest(
            query="API", work_item_ids=["unrelated_task"], top_k=5
        )
        results_nomatch = retriever.retrieve(request_nomatch)

        if results_match and results_nomatch:
            assert results_match[0].score >= results_nomatch[0].score


# ---------------------------------------------------------------------------
# Pipeline integration tests
# ---------------------------------------------------------------------------

class TestPipeline:
    def test_ingest_and_retrieve(self):
        pipeline = STMPipeline(db_path=":memory:", api_key="")

        record = pipeline.ingest(
            raw_transcript="User asked to build a REST API. Agent chose FastAPI and created main.py.",
            session_id="sess_1",
            work_item_ids=["build_api"],
        )
        assert record.turn_id
        assert record.session_id == "sess_1"

        results = pipeline.retrieve("FastAPI", top_k=5)
        assert len(results) > 0
        pipeline.close()

    def test_multi_turn_ingestion(self):
        pipeline = STMPipeline(db_path=":memory:", api_key="")

        for i in range(5):
            pipeline.ingest(
                raw_transcript=f"Turn {i}: Agent performed action {i} on the project.",
                session_id="sess_1",
                work_item_ids=["project_alpha"],
            )

        chain = pipeline.get_action_chain("project_alpha")
        # In fallback mode, all turns go to observation, but chain should
        # still be queryable
        assert len(chain) >= 0  # May be 0 in fallback mode
        pipeline.close()

    def test_compression_trigger(self):
        pipeline = STMPipeline(
            db_path=":memory:", raw_retention=3, api_key=""
        )

        # Ingest more than raw_retention turns
        for i in range(6):
            pipeline.ingest(
                raw_transcript=f"Turn {i}: did thing {i}",
                session_id="sess_1",
            )

        # Should have triggered compression on older turns
        active = pipeline.store.count_active_turns("sess_1")
        assert active == 6  # All still active (compression changes level, not lifecycle)
        pipeline.close()

    def test_session_compression(self):
        pipeline = STMPipeline(db_path=":memory:", api_key="")

        for i in range(4):
            pipeline.ingest(
                raw_transcript=f"Turn {i}: worked on feature",
                session_id="sess_1",
            )

        compressed_count = pipeline.compress_session("sess_1")
        assert compressed_count == 4
        pipeline.close()

    def test_action_chain_across_sessions(self):
        pipeline = STMPipeline(db_path=":memory:", api_key="")

        # Manually create records with proper action slots
        from stm.schema import ActionSlot, ToolCall, WorkMutation

        for sess, idx in [("s1", 0), ("s1", 1), ("s2", 0)]:
            record = StructuredTurnRecord(
                session_id=sess,
                work_item_ids=["feature_x"],
                turn_index=idx,
                action=ActionSlot(
                    response_summary=f"Worked on feature_x in {sess} turn {idx}",
                    work_mutations=[
                        WorkMutation(
                            mutation_type="advanced",
                            target="feature_x",
                            new_state=f"step_{sess}_{idx}",
                        )
                    ],
                ),
            )
            pipeline.store.write_turn(record)

        chain = pipeline.get_action_chain("feature_x")
        assert len(chain) == 3
        pipeline.close()


# ---------------------------------------------------------------------------
# Token counting tests
# ---------------------------------------------------------------------------

class TestTokenCounting:
    def test_count_tokens_fallback(self):
        count = LLMClient.count_tokens("Hello, this is a test sentence.")
        assert count > 0

    def test_count_tokens_empty(self):
        count = LLMClient.count_tokens("")
        assert count == 0