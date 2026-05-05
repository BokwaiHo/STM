"""Evidence Store — SQLite-backed storage for structured turn records and chunks.

Provides write, read, query, and lifecycle management for StructuredTurnRecords
and their per-slot EvidenceChunks.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Sequence

from stm.llm import LLMClient
from stm.schema import (
    CompressionLevel,
    EvidenceChunk,
    LifecycleState,
    Slot,
    StructuredTurnRecord,
)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS turn_records (
    turn_id          TEXT PRIMARY KEY,
    session_id       TEXT NOT NULL,
    workspace_id     TEXT NOT NULL DEFAULT '',
    work_item_ids    TEXT NOT NULL DEFAULT '[]',
    turn_index       INTEGER NOT NULL DEFAULT 0,
    timestamp        TEXT NOT NULL,
    content_json     TEXT NOT NULL,
    compression_level INTEGER NOT NULL DEFAULT 0,
    lifecycle_state  TEXT NOT NULL DEFAULT 'active',
    original_token_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS evidence_chunks (
    chunk_id          TEXT PRIMARY KEY,
    turn_id           TEXT NOT NULL,
    session_id        TEXT NOT NULL DEFAULT '',
    work_item_ids     TEXT NOT NULL DEFAULT '[]',
    slot              TEXT NOT NULL,
    content           TEXT NOT NULL,
    summary           TEXT NOT NULL DEFAULT '',
    token_count       INTEGER NOT NULL DEFAULT 0,
    compression_level INTEGER NOT NULL DEFAULT 0,
    turn_index        INTEGER NOT NULL DEFAULT 0,
    timestamp         TEXT NOT NULL,
    embedding         BLOB,
    lifecycle_state   TEXT NOT NULL DEFAULT 'active',
    FOREIGN KEY (turn_id) REFERENCES turn_records(turn_id)
);

CREATE INDEX IF NOT EXISTS idx_chunks_turn ON evidence_chunks(turn_id);
CREATE INDEX IF NOT EXISTS idx_chunks_slot ON evidence_chunks(slot);
CREATE INDEX IF NOT EXISTS idx_chunks_session ON evidence_chunks(session_id);
CREATE INDEX IF NOT EXISTS idx_chunks_compression ON evidence_chunks(compression_level);
CREATE INDEX IF NOT EXISTS idx_chunks_lifecycle ON evidence_chunks(lifecycle_state);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
    USING fts5(chunk_id, content, slot);
"""


class EvidenceStore:
    """SQLite-backed store for structured turn records and slot chunks."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        llm: LLMClient | None = None,
    ):
        self.db_path = str(db_path)
        self.llm = llm or LLMClient()
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def write_turn(self, record: StructuredTurnRecord) -> list[EvidenceChunk]:
        """Persist a StructuredTurnRecord and its per-slot chunks.

        Returns the list of created EvidenceChunks (one per non-empty slot).
        """
        # Write the parent record
        self._conn.execute(
            """INSERT OR REPLACE INTO turn_records
               (turn_id, session_id, workspace_id, work_item_ids,
                turn_index, timestamp, content_json,
                compression_level, lifecycle_state, original_token_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.turn_id,
                record.session_id,
                record.workspace_id,
                json.dumps(record.work_item_ids),
                record.turn_index,
                record.timestamp.isoformat(),
                record.model_dump_json(),
                record.compression_level.value,
                record.lifecycle_state.value,
                record.original_token_count,
            ),
        )

        # Create per-slot chunks
        chunks: list[EvidenceChunk] = []
        for slot in Slot:
            content = record.slot_text(slot)
            if not content or content in ('{}', '""', 'null'):
                continue
            token_count = LLMClient.count_tokens(content)
            chunk = EvidenceChunk(
                turn_id=record.turn_id,
                session_id=record.session_id,
                work_item_ids=record.work_item_ids,
                slot=slot,
                content=content,
                token_count=token_count,
                compression_level=record.compression_level,
                turn_index=record.turn_index,
                timestamp=record.timestamp,
            )
            self._write_chunk(chunk)
            chunks.append(chunk)

        self._conn.commit()
        return chunks

    def _write_chunk(self, chunk: EvidenceChunk) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO evidence_chunks
               (chunk_id, turn_id, session_id, work_item_ids, slot,
                content, summary, token_count, compression_level,
                turn_index, timestamp, embedding, lifecycle_state)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                chunk.chunk_id,
                chunk.turn_id,
                chunk.session_id,
                json.dumps(chunk.work_item_ids),
                chunk.slot.value,
                chunk.content,
                chunk.summary,
                chunk.token_count,
                chunk.compression_level.value,
                chunk.turn_index,
                chunk.timestamp.isoformat(),
                json.dumps(chunk.embedding) if chunk.embedding else None,
                chunk.lifecycle_state.value,
            ),
        )
        # Update FTS index
        self._conn.execute(
            "INSERT OR REPLACE INTO chunks_fts (chunk_id, content, slot) VALUES (?, ?, ?)",
            (chunk.chunk_id, chunk.content, chunk.slot.value),
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_turn(self, turn_id: str) -> StructuredTurnRecord | None:
        row = self._conn.execute(
            "SELECT content_json FROM turn_records WHERE turn_id = ?",
            (turn_id,),
        ).fetchone()
        if row is None:
            return None
        return StructuredTurnRecord.model_validate_json(row["content_json"])

    def get_chunks_for_turn(self, turn_id: str) -> list[EvidenceChunk]:
        rows = self._conn.execute(
            """SELECT * FROM evidence_chunks
               WHERE turn_id = ? AND lifecycle_state = 'active'
               ORDER BY slot""",
            (turn_id,),
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunks_by_slot(
        self,
        slot: Slot,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[EvidenceChunk]:
        query = "SELECT * FROM evidence_chunks WHERE slot = ? AND lifecycle_state = 'active'"
        params: list = [slot.value]
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        query += " ORDER BY turn_index DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_action_chain(self, work_item_id: str) -> list[EvidenceChunk]:
        """Retrieve all action-slot chunks linked to a work item, ordered by turn index."""
        rows = self._conn.execute(
            """SELECT * FROM evidence_chunks
               WHERE slot = 'action'
                 AND lifecycle_state = 'active'
                 AND work_item_ids LIKE ?
               ORDER BY turn_index ASC""",
            (f'%"{work_item_id}"%',),
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_all_active_chunks(self) -> list[EvidenceChunk]:
        rows = self._conn.execute(
            """SELECT * FROM evidence_chunks
               WHERE lifecycle_state = 'active'
               ORDER BY turn_index ASC""",
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    # ------------------------------------------------------------------
    # FTS search
    # ------------------------------------------------------------------

    def search_fts(
        self,
        query: str,
        slot: Slot | None = None,
        limit: int = 50,
    ) -> list[EvidenceChunk]:
        """Lexical search over chunk content using SQLite FTS5."""
        fts_query = query.replace('"', '""')
        if slot:
            where = f"chunks_fts MATCH '\"{fts_query}\"' AND chunks_fts.slot = ?"
            params: list = [slot.value, limit]
        else:
            where = f"chunks_fts MATCH '\"{fts_query}\"'"
            params = [limit]

        sql = f"""
            SELECT ec.* FROM evidence_chunks ec
            JOIN chunks_fts ON ec.chunk_id = chunks_fts.chunk_id
            WHERE {where}
              AND ec.lifecycle_state = 'active'
            LIMIT ?
        """
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [self._row_to_chunk(r) for r in rows]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def supersede_turn(self, turn_id: str) -> None:
        self._conn.execute(
            "UPDATE turn_records SET lifecycle_state = 'superseded' WHERE turn_id = ?",
            (turn_id,),
        )
        self._conn.execute(
            "UPDATE evidence_chunks SET lifecycle_state = 'superseded' WHERE turn_id = ?",
            (turn_id,),
        )
        self._conn.commit()

    def update_chunk(self, chunk: EvidenceChunk) -> None:
        """Update an existing chunk (e.g. after compression)."""
        self._write_chunk(chunk)
        self._conn.commit()

    def count_active_turns(self, session_id: str = "") -> int:
        if session_id:
            row = self._conn.execute(
                "SELECT COUNT(*) as c FROM turn_records WHERE session_id = ? AND lifecycle_state = 'active'",
                (session_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) as c FROM turn_records WHERE lifecycle_state = 'active'",
            ).fetchone()
        return row["c"] if row else 0

    def get_oldest_raw_turns(
        self, session_id: str, limit: int = 10
    ) -> list[StructuredTurnRecord]:
        rows = self._conn.execute(
            """SELECT content_json FROM turn_records
               WHERE session_id = ?
                 AND compression_level = 0
                 AND lifecycle_state = 'active'
               ORDER BY turn_index ASC
               LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        return [
            StructuredTurnRecord.model_validate_json(r["content_json"])
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_chunk(self, row: sqlite3.Row) -> EvidenceChunk:
        emb_raw = row["embedding"]
        embedding = json.loads(emb_raw) if emb_raw else None
        return EvidenceChunk(
            chunk_id=row["chunk_id"],
            turn_id=row["turn_id"],
            session_id=row["session_id"],
            work_item_ids=json.loads(row["work_item_ids"]),
            slot=Slot(row["slot"]),
            content=row["content"],
            summary=row["summary"],
            token_count=row["token_count"],
            compression_level=CompressionLevel(row["compression_level"]),
            turn_index=row["turn_index"],
            timestamp=row["timestamp"],
            embedding=embedding,
            lifecycle_state=LifecycleState(row["lifecycle_state"]),
        )