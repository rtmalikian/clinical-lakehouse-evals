"""A minimal Unity-Catalog-style registry.

Databricks Unity Catalog governs tables with three-part names, owners,
descriptions, tags, and lineage. Locally we keep the same metadata in a
JSON registry next to the Delta tables so governance is part of the
platform, not an afterthought.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TableRecord:
    table_id: str  # catalog.schema.table
    path: str
    owner: str = "clinical-ai-platform"
    description: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  # upstream table ids (lineage)
    row_count: int = 0


class Catalog:
    def __init__(self, root: Path) -> None:
        self._path = root / "_catalog.json"
        self._tables: dict[str, TableRecord] = {}
        if self._path.exists():
            raw = json.loads(self._path.read_text())
            self._tables = {tid: TableRecord(**rec) for tid, rec in raw.items()}

    def register(self, record: TableRecord) -> None:
        self._tables[record.table_id] = record
        self._save()

    def get(self, table_id: str) -> TableRecord | None:
        return self._tables.get(table_id)

    def all(self) -> list[TableRecord]:
        return sorted(self._tables.values(), key=lambda r: r.table_id)

    def lineage(self, table_id: str) -> list[str]:
        """Transitive upstream table ids for a table."""
        seen: list[str] = []
        queue = list(self._tables.get(table_id, TableRecord(table_id, "")).inputs)
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.append(current)
            rec = self._tables.get(current)
            if rec:
                queue.extend(rec.inputs)
        return seen

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({tid: asdict(rec) for tid, rec in self._tables.items()}, indent=2)
        )
