"""Canonical text-tokenization regexes shared by every feature extractor.

Every module that needs to split text into words/sentences/paragraphs must
import these instead of defining its own copy — a second copy invites subtle
inconsistencies (e.g. two different sentence counts for the same text).
"""
from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z0-9']+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
PARAGRAPH_RE = re.compile(r"\n\s*\n")
