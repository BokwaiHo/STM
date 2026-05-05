# Structured Turn Memory (STM)

**Slot-Aware Storage, Compression, and Retrieval for Long-Horizon Agent**

## Overview

STM decomposes each agent turn into four semantically typed slots: **Observation**, **Reasoning**, **Action**, **Outcome**, and applies independent, slot-specific strategies for storage, compression, and retrieval. This preserves the structural spine of agent workflows (especially action chains and decision provenance) that monolithic memory systems lose during compression.

## Quick Start

```python
from stm import STMPipeline, Slot

# Initialize (works without API key in local fallback mode)
pipeline = STMPipeline(db_path="agent_memory.db")

# After each agent turn completes:
record = pipeline.ingest(
    raw_transcript="User asked to build a REST API. Agent chose FastAPI...",
    session_id="session_1",
    work_item_ids=["build_api"],
)

# Retrieve with slot targeting:
results = pipeline.retrieve(
    "why did we choose FastAPI?",
    target_slots=[Slot.REASONING],
    work_item_ids=["build_api"],
)

# Reconstruct the full action chain for a work item:
chain = pipeline.get_action_chain("build_api")

# Compress at session end:
pipeline.compress_session("session_1")

pipeline.close()
```

## Architecture

```
Raw Turn Transcript
        │
        ▼
┌─────────────────┐
│  SlotExtractor   │  LLM-based decomposition into O/R/A/U
└────────┬────────┘
         ▼
┌─────────────────┐
│  EvidenceStore   │  SQLite + FTS5 + embeddings
│  (per-slot       │  Each slot → independent EvidenceChunk
│   chunks)        │
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌──────────────┐
│Compress│ │  Retrieve     │
│Pipeline│ │  (slot-scoped │
│ L0→L3  │ │   + rerank)   │
└────────┘ └──────────────┘
```

## Module Reference

| Module | Purpose |
|---|---|
| `stm.schema` | Pydantic data models: `StructuredTurnRecord`, `EvidenceChunk`, `Slot`, etc. |
| `stm.extractor` | Observation Pipeline: LLM-based slot decomposition |
| `stm.store` | SQLite-backed storage with FTS5 and per-slot indexing |
| `stm.compressor` | Four-level graduated compression with slot-specific strategies |
| `stm.retriever` | Slot-scoped retrieval with BM25 + dense + reranking |
| `stm.pipeline` | Top-level orchestrator tying everything together |
| `stm.llm` | Thin OpenAI client wrapper with local fallback |

## Compression Levels

| Level | Name | Trigger | Strategy |
|---|---|---|---|
| 0 | Raw | Default | Full record retained |
| 1 | Slot-Summarized | Turn count > N | Each slot independently compressed; action floor enforced |
| 2 | Episode-Merged | Session end / work-item change | Adjacent turns with shared work item merged |
| 3 | Archived | Maintenance cycle | Reduced to goal/decisions/outcome record |

## Retrieval Scoring

```
Score(c) = α·Sim(q,c) + β·WorkRel(c,g) + γ·Recency(c) + δ·SlotBonus(c,S)
```

Default weights: α=0.35, β=0.30, γ=0.15, δ=0.20

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Tests run entirely offline using the local fallback mode (no API key needed).

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `raw_retention` | 8 | Number of recent turns kept at Level 0 per session |
| `action_floor` | 40 | Minimum token count for action slot after compression |
| `top_k` | 20 | Default number of retrieval results |
| `alpha/beta/gamma/delta` | 0.35/0.30/0.15/0.20 | Retrieval scoring weights |

## License

MIT