"""The document model (preprocessing/documents/ir.py): storage round trip and validation."""

from __future__ import annotations

import json
import sys

import pytest

from preprocessing.documents.ir import IR_VERSION, Block, BlockKind, Document


def test_document_round_trips_through_json():
    doc = Document(
        "https://catalog.example/bscs/",
        "text/html",
        blocks=[
            Block(BlockKind.HEADING, text="Title", level=1),
            Block(BlockKind.PARAGRAPH, text="Some prose."),
            Block(BlockKind.LIST, items=("a", "b")),
            Block(BlockKind.TABLE, rows=(("A", "B"), ("1", "2")), header_rows=1),
        ],
    )
    stored = json.loads(json.dumps(doc.to_dict()))
    assert stored["ir_version"] == IR_VERSION
    assert Document.from_dict(stored) == doc


def test_ir_rejects_malformed_blocks_and_unknown_versions():
    with pytest.raises(ValueError, match="level"):
        Block(BlockKind.HEADING, text="x")
    with pytest.raises(ValueError, match="header_rows"):
        Block(BlockKind.TABLE, rows=(("a",),), header_rows=2)
    with pytest.raises(ValueError, match="ir_version"):
        Document.from_dict({"ir_version": IR_VERSION + 1, "blocks": []})


def test_records_stored_with_the_old_parse_fields_still_read():
    """Program records already in GCS carry ``routes``/``review`` keys; reading ignores them."""
    stored = {
        "ir_version": IR_VERSION,
        "source": "u",
        "media_type": "text/html",
        "blocks": [{"kind": "paragraph", "text": "x"}],
        "routes": [],
        "review": [],
    }
    assert Document.from_dict(stored).blocks == [Block(BlockKind.PARAGRAPH, text="x")]


def test_ingest_rebuilds_and_chunks_documents_without_any_parsing_dependency():
    """The ingest image installs no HTML parser.

    Run in a subprocess with those imports blocked, so an accidental top-level
    import in ir.py, chunking.py or sources/base.py fails here rather than as a
    boot failure of the ingest Job.
    """
    import subprocess
    import textwrap

    script = textwrap.dedent('''
        import importlib.abc, sys
        BLOCKED = {"trafilatura", "bs4"}
        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCKED or name.startswith("google.generativeai"):
                    raise ImportError("blocked: " + name)
        sys.meta_path.insert(0, Blocker())
        import preprocessing.ingest.runner
        from preprocessing.documents.ir import Document
        from preprocessing.sources.base import section_chunks
        doc = Document.from_dict({"ir_version": 1, "source": "x", "media_type": "text/html",
            "blocks": [{"kind": "heading", "text": "T", "level": 1},
                       {"kind": "table", "rows": [["a", "b"], ["1", "2"]], "header_rows": 1}]})
        [chunk] = section_chunks("d#body", "Doc", "Body", doc, {})
        assert chunk.text == "Doc\\nBody > T:\\n| a | b |\\n| --- | --- |\\n| 1 | 2 |", chunk.text
    ''')
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
