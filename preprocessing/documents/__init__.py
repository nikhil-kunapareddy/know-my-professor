"""Structured documents and structure-aware chunking.

A source that has more structure than "one string per section" (today: degree
programs) turns its pages into a ``Document`` of typed blocks -- heading,
paragraph, list, table -- and hands it to ``preprocessing.sources.base.section_chunks``,
which cuts it along its headings when it outgrows the chunk budget.

Modules:

- ``ir``        the ``Document`` / ``Block`` model, JSON round-trippable
- ``chunking``  the structure-aware chunker
- ``config``    the chunk size budget

Where it runs: a scraper builds the ``Document`` and stores ``Document.to_dict()``
in its GCS record; ingest rebuilds it with ``Document.from_dict()``. Both modules
are pure standard library, so the ingest image needs no HTML parser.

This package imports nothing from ``preprocessing.sources``; the dependency runs
one way, sources -> documents.
"""
