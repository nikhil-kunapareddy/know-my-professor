"""Chunking threshold."""

from __future__ import annotations

#: Default size budget for one chunk's body, in characters (~400 tokens at the
#: usual ~4 characters per token). Characters rather than tokens so chunking
#: needs no tokenizer and is identical everywhere it runs. Most of the corpus
#: sits far below it (median chunk ~320 characters).
DEFAULT_MAX_CHARS = 1600
