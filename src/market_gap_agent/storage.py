from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import SourceDocument


class DocumentStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                platform TEXT NOT NULL,
                url TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    def put_many(self, documents: list[SourceDocument]) -> None:
        self.connection.executemany(
            "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    d.document_id,
                    d.company,
                    d.platform,
                    d.url,
                    d.content_hash,
                    d.model_dump_json(),
                )
                for d in documents
            ],
        )
        self.connection.commit()

    def get(self, document_id: str) -> SourceDocument | None:
        row = self.connection.execute(
            "SELECT payload FROM documents WHERE document_id = ?", (document_id,)
        ).fetchone()
        return SourceDocument.model_validate_json(row[0]) if row else None

    def get_many(self, document_ids: list[str]) -> list[SourceDocument]:
        return [document for document_id in document_ids if (document := self.get(document_id))]

    def close(self) -> None:
        self.connection.close()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
