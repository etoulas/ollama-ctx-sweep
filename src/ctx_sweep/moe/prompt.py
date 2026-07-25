"""Deterministic synthetic prompt generation for the benchmark request (§4.3).

The prompt must be identical across every run so throughput numbers are comparable, yet
non-repetitive so it doesn't interact unrealistically with caching or speculative decoding. We
build it from a fixed word list with a seeded RNG. Length is measured in *approximate* tokens: we
have no tokenizer here, so we use a words-per-token heuristic and let the server report the true
token count back via ``timings.prompt_n``.
"""

from __future__ import annotations

import random

# A compact but varied vocabulary — enough to avoid obvious repetition without pulling in a corpus.
_VOCAB = (
    "the quantum lattice observed a distant harbor while seventeen curious engineers measured "
    "gradients across the northern ridge and recorded every anomalous reading in a leather "
    "notebook that smelled faintly of cedar and old rain the river carried fragments of glass "
    "toward the estuary where herons waited patiently for the tide to turn and reveal soft mud "
    "beneath which small creatures burrowed against the coming cold meanwhile in a warm library "
    "a scholar traced the migration of forgotten verbs through centuries of borrowed grammar and "
    "wondered whether meaning itself could drift like sediment along the slow bends of language "
    "far above the clouds rearranged themselves into improbable architectures of light and shadow "
    "that no cartographer could ever hope to chart with ink or confidence or steady patient hands"
)
_WORDS = _VOCAB.split()

# Rough words-per-token for natural-language English under typical BPE tokenizers.
_WORDS_PER_TOKEN = 0.75


def synthetic_prompt(n_tokens: int, seed: int) -> str:
    """Return a deterministic, non-repetitive prompt of roughly ``n_tokens`` tokens.

    Same ``(n_tokens, seed)`` always yields the same string. The true token count is whatever the
    server tokenizes it to; this only needs to be close enough to stress the configured context.
    """
    n_words = max(1, round(n_tokens * _WORDS_PER_TOKEN))
    rng = random.Random(seed)
    words = [rng.choice(_WORDS) for _ in range(n_words)]
    return " ".join(words)


def prompt_tokens_for_context(context: int, prompt_fill: float) -> int:
    """Target prompt length in tokens: ``prompt_fill`` of the context, leaving room to generate."""
    return max(1, int(context * prompt_fill))
