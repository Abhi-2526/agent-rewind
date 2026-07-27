"""Similarity: how "close" two requests/responses are.

Default backend is lexical (difflib ratio blended with token Jaccard) --
stdlib-only, deterministic, surprisingly effective for prompt drift, and
keeps the zero-dependency promise. Semantic matching is one call away:

    pip install agent-rewind[embeddings]
    rewind.use_embedding_similarity()      # paraphrases now match by meaning

or plug in anything else via `set_similarity(fn)`.
"""

from __future__ import annotations

import difflib
import functools
import json
import re
from typing import Any, Callable

SimilarityFn = Callable[[Any, Any], float]

_token_re = re.compile(r"\w+", re.UNICODE)

# difflib's matcher is O(n*m) in the worst case, and `autojunk=False` (which we
# need -- autojunk discards any element appearing in >1% of a long string,
# which for prose means discarding most of the alphabet and wildly inflating
# the ratio) removes the heuristic that would otherwise cut it short. On a
# 40 KB prompt one comparison measured ~18 SECONDS, and `match="fuzzy"` runs up
# to `window` comparisons per call, so a realistic trace effectively hangs.
#
# Bound what the quadratic half sees: compare a head+tail sample instead of the
# whole string. Prompts share a long boilerplate head and drift at the tail, so
# both ends are exactly where the signal is. The token-Jaccard half still reads
# the FULL text (it is linear), so nothing in the middle is ignored outright.
#
# 2000 measured against the 40 KB case above: 18 s -> 59 ms, with the blended
# score moving 0.8556 -> 0.8541 (0.2%), far inside any usable threshold. Raising
# it to 4000 costs 4x the time to recover that 0.2%.
_RATIO_SAMPLE_CHARS = 2000


def _sampled(s: str) -> str:
    if len(s) <= _RATIO_SAMPLE_CHARS:
        return s
    half = _RATIO_SAMPLE_CHARS // 2
    return s[:half] + s[-half:]


def canonicalize(value: Any) -> str:
    """Stable text form of a request/response for similarity comparison."""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=repr)


def lexical_similarity(a: Any, b: Any) -> float:
    """Blend of character-level ratio and token-set Jaccard, in [0, 1].

    The blend covers both failure modes: pure difflib over-rewards long
    shared substrings (boilerplate prompts), pure Jaccard ignores order
    and repetition. Neither needs a model.
    """
    ca, cb = canonicalize(a), canonicalize(b)
    if ca == cb:
        return 1.0
    ratio = difflib.SequenceMatcher(
        None, _sampled(ca), _sampled(cb), autojunk=False
    ).ratio()
    ta = set(_token_re.findall(ca.lower()))
    tb = set(_token_re.findall(cb.lower()))
    union = ta | tb
    jaccard = (len(ta & tb) / len(union)) if union else 1.0
    return 0.5 * ratio + 0.5 * jaccard


_active: SimilarityFn = lexical_similarity


def set_similarity(fn: SimilarityFn) -> None:
    """Install a custom similarity backend (e.g., local embeddings)."""
    global _active
    _active = fn


def get_similarity() -> SimilarityFn:
    return _active


def similarity(a: Any, b: Any) -> float:
    return _active(a, b)


def use_embedding_similarity(
    model_name: str = "all-MiniLM-L6-v2", *, cache_size: int = 2048
) -> SimilarityFn:
    """Switch fuzzy matching to semantic (embedding) similarity.

    The lexical default fails on paraphrases: "weather in SF" vs "SF
    weather please" mean the same thing but share few characters. This
    backend scores by cosine similarity of sentence embeddings instead,
    so refactored prompts match by meaning. Requires the optional extra:

        pip install agent-rewind[embeddings]

    Embeddings are cached per canonicalized request (`cache_size` entries),
    so replaying a long trace encodes each unique request once. Installs
    itself via `set_similarity` and returns the scorer (handy for tests).
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as e:
        raise ImportError(
            "use_embedding_similarity() requires sentence-transformers; "
            "install it with: pip install agent-rewind[embeddings]"
        ) from e

    model = SentenceTransformer(model_name)

    @functools.lru_cache(maxsize=cache_size)
    def _encode(text: str) -> Any:
        return model.encode(text)

    def embedding_similarity(a: Any, b: Any) -> float:
        va, vb = _encode(canonicalize(a)), _encode(canonicalize(b))
        num = float(sum(x * y for x, y in zip(va, vb)))
        den = (
            float(sum(x * x for x in va)) ** 0.5
            * float(sum(y * y for y in vb)) ** 0.5
        )
        if den == 0.0:
            return 0.0
        return float(max(0.0, min(1.0, num / den)))  # cosine, clamped to [0, 1]

    set_similarity(embedding_similarity)
    return embedding_similarity
