"""The document model: a page as typed blocks in reading order.

The model is stored, not just passed around. A scraper writes
``Document.to_dict()`` into its GCS record; ingest rebuilds it with
``Document.from_dict()`` and chunks it. This module and ``chunking`` import
nothing beyond the standard library, so ingest needs no parsing dependency.

``IR_VERSION`` is written into every stored document. Bump it on any change a
stored record could not be read back through.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

IR_VERSION = 1


class BlockKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"


@dataclass(frozen=True)
class Block:
    """One unit of document structure.

    Which fields carry content depends on ``kind``: a heading or paragraph uses
    ``text``, a list uses ``items``, and a table uses ``rows`` (the first
    ``header_rows`` of which are its header).
    """

    kind: BlockKind
    text: str = ""
    level: int | None = None
    items: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    header_rows: int = 0

    def __post_init__(self) -> None:
        if self.kind is BlockKind.HEADING and not (self.level and 1 <= self.level <= 6):
            raise ValueError(f"a heading needs a level in 1..6, got {self.level!r}")
        if not 0 <= self.header_rows <= len(self.rows):
            raise ValueError(f"header_rows={self.header_rows} but the table has {len(self.rows)} row(s)")

    def is_empty(self) -> bool:
        """True when the block carries nothing worth indexing."""
        if self.kind is BlockKind.LIST:
            return not any(item.strip() for item in self.items)
        if self.kind is BlockKind.TABLE:
            return not any(cell.strip() for row in self.rows for cell in row)
        return not self.text.strip()

    def to_dict(self) -> dict:
        """JSON-safe form. Fields at their default are omitted to keep records small."""
        out: dict = {"kind": self.kind.value}
        if self.text:
            out["text"] = self.text
        if self.level is not None:
            out["level"] = self.level
        if self.items:
            out["items"] = list(self.items)
        if self.rows:
            out["rows"] = [list(row) for row in self.rows]
        if self.header_rows:
            out["header_rows"] = self.header_rows
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Block:
        return cls(
            kind=BlockKind(data["kind"]),
            text=data.get("text", ""),
            level=data.get("level"),
            items=tuple(data.get("items", ())),
            rows=tuple(tuple(row) for row in data.get("rows", ())),
            header_rows=data.get("header_rows", 0),
        )


@dataclass
class Document:
    """A parsed page: where it came from, and its blocks in reading order."""

    source: str
    media_type: str
    blocks: list[Block] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ir_version": IR_VERSION,
            "source": self.source,
            "media_type": self.media_type,
            "blocks": [b.to_dict() for b in self.blocks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Document:
        version = data.get("ir_version")
        if version != IR_VERSION:
            raise ValueError(f"stored document has ir_version={version!r}; this code reads {IR_VERSION}")
        return cls(
            source=data.get("source", ""),
            media_type=data.get("media_type", ""),
            blocks=[Block.from_dict(b) for b in data.get("blocks", ())],
        )
