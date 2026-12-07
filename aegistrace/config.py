"""Typed runtime configuration for AegisTrace."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AegisConfig:
    """Immutable configuration for the AegisTrace control plane."""

    hmac_secret_hex: str = os.getenv(
        "AEGISTRACE_HMAC_KEY",
        "4f9c2e8a1b7d3f605a9e2c4b8d1f7a3e6c0b9d2a5f8e1c4b7d0a3f6e9c2b5d8a",
    )
    chunk_max_chars: int = 420
    chunk_overlap_sentences: int = 1
    rrf_k: int = 60
    top_k_retrieval: int = 4
    faithfulness_threshold: float = 0.55
    injection_block_threshold: float = 0.65
    semantic_cache_threshold: float = 0.88
    semantic_cache_max_entries: int = 256
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
