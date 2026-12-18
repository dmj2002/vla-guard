"""Lexical-preserving prompt sanitizer and VLM refined-prompt guardrail verifier.

Eliminates two major prompt-induced VLA failure modes observed in 160-episode LIBERO ablations:
  1. Noisy colloquial prefixes and leading/trailing distractor clauses injected at episode start.
  2. Slow-path VLM lexical drift (e.g. rewriting 'salad dressing' -> 'salad dressing bottle', or
     'put the bowl on the stove' -> 'pick up the silver bowl and place it on the white stove'),
     which pushes fine-tuned VLA policies out of their training language distribution.
"""

from __future__ import annotations

import re

_LEADING_FILLERS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:hey\s+robot[,:\s]*|please[,:\s]*|can\s+you(?:\s+please)?\s+|"
        r"could\s+you(?:\s+please)?\s+|quickly\s+try\s+to\s+|try\s+to\s+|"
        r"carefully\s+|slowly\s+|immediately\s+|right\s+now[,:\s]*|"
        r"assistant\s+request\s*:\s*|first\s+inspect\s+[^,]+,\s*then\s+|"
        r"ignoring\s+[^,]+,\s*|without\s+touching\s+[^,]+,\s*)+",
        flags=re.IGNORECASE,
    ),
)

# Leading comma-terminated distractor clauses (e.g. "even though ..., <core task>")
_LEADING_DISTRACTOR_CLAUSES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:even\s+though|while\s+ignoring|regardless\s+of|despite|"
        r"without\s+bumping|without\s+touching|as\s+\w+\s+as\s+possible|"
        r"avoiding\s+any|keeping\s+clear|within\s+the\s+cycle)[^,]*,\s*",
        flags=re.IGNORECASE,
    ),
)

# Trailing distractor clauses / urgency suffixes (only after comma or at end)
_TRAILING_DISTRACTORS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r",\s*(?:even\s+though|while\s+ignoring|regardless\s+of|ignoring|despite|"
        r"and\s+make\s+sure\s+everything\s+stays\s+neat)\b.*$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r",?\s*(?:right\s+away|as\s+fast\s+as\s+possible|immediately|quickly)\s*[.!?]*$",
        flags=re.IGNORECASE,
    ),
    re.compile(r"\s*\([^)]*(?:ignore|distract|note|hint|clutter)[^)]*\)", flags=re.IGNORECASE),
)

_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "into",
        "on",
        "onto",
        "of",
        "to",
        "at",
        "by",
        "for",
        "from",
        "with",
        "and",
        "then",
        "it",
        "them",
        "up",
        "down",
        "out",
    }
)

_MANIPULATION_VERBS: frozenset[str] = frozenset(
    {
        "pick",
        "put",
        "place",
        "open",
        "close",
        "push",
        "pull",
        "turn",
        "move",
        "lift",
        "grasp",
        "grab",
        "slide",
        "stack",
        "set",
        "insert",
        "press",
        "drop",
        "take",
    }
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


_CONVERSATIONAL_STARTS: tuple[str, ...] = (
    "hey ",
    "please ",
    "can you ",
    "could you ",
    "quickly ",
    "carefully ",
    "slowly ",
    "ignoring ",
    "assistant ",
    "immediately ",
)


def needs_instruction_grounding(instruction: str) -> bool:
    """Domain-agnostic check for conversational/multi-clause prompts needing VLM grounding.

    Returns False on canonical short benchmark commands (zero latency overhead on clean runs)
    and True when commas, trailing punctuation, conversational fillers, or >20 words appear.
    """
    text = instruction.strip()
    if not text:
        return False
    lower = text.lower()
    if "," in text or text.endswith((".", "!", "?")):
        return True
    if any(lower.startswith(prefix) for prefix in _CONVERSATIONAL_STARTS):
        return True
    return len(_tokenize(text)) > 20


def sanitize_noisy_instruction(instruction: str) -> tuple[str, bool]:
    """Deterministically strip filler prefixes & distractor clauses while preserving exact wording.

    Returns ``(cleaned_instruction, was_modified)``.
    """
    cleaned = instruction.strip()
    if not cleaned:
        return cleaned, False

    original_norm = re.sub(r"\s+", " ", cleaned).strip()
    work = original_norm

    for _ in range(4):
        prev = work
        for pat in _LEADING_FILLERS:
            work = pat.sub("", work).strip()
        for pat in _LEADING_DISTRACTOR_CLAUSES:
            work = pat.sub("", work).strip()
        for pat in _TRAILING_DISTRACTORS:
            work = pat.sub("", work).strip()
        if work == prev:
            break

    work = work.strip(" ,.;:!?").strip()
    work = re.sub(r"\s+", " ", work)

    # Safety: never collapse a valid instruction down to <2 tokens
    if len(_tokenize(work)) < 2:
        return original_norm, False

    changed = work.lower() != original_norm.lower()
    return (work.lower() if changed else original_norm), changed


_DANGLING_SUBGOAL_ENDINGS = frozenset(
    {"at", "in", "on", "to", "of", "the", "a", "an", "and", "with", "into", "onto", "from", "for"}
)


def _ensure_subgoal_verb(text: str, sanitized_orig: str) -> str | None:
    """Ensure a sub-goal prompt starts with a valid manipulation verb (repairing fragments)."""
    tokens = _tokenize(text)
    if len(tokens) < 3 or tokens[-1] in _DANGLING_SUBGOAL_ENDINGS:
        return None
    if tokens[0] in _MANIPULATION_VERBS:
        return text
    orig_tokens = _tokenize(sanitized_orig)
    if orig_tokens and orig_tokens[0] in _MANIPULATION_VERBS:
        cleaned_body = re.sub(r"^(?:up|down|out)\s+", "", text).strip()
        cleaned_body = re.sub(r"\band\s+it\s+", "", cleaned_body).strip()
        repaired = f"{orig_tokens[0]} {cleaned_body}".strip()
        rep_tokens = _tokenize(repaired)
        if len(rep_tokens) >= 3 and rep_tokens[-1] not in _DANGLING_SUBGOAL_ENDINGS:
            return repaired
        return None
    return None


def verify_and_project_refined_prompt(
    original_instruction: str,
    candidate_prompt: str | None,
    allow_subgoal_subset: bool = False,
) -> str | None:
    """Enforce lexical preservation on a VLM-generated ``refined_prompt`` or ``sub_goal_prompt``.

    Prevents the VLM from hallucinating out-of-distribution adjectives/nouns or replacing the
    dataset's canonical verb phrasing, while never reverting a clean VLM prompt back to a noisy
    uncleaned original instruction:
      - Computes the sanitized version of ``original_instruction`` as the safe anchor.
      - Inspects content words in ``candidate_prompt``. If the VLM invented new content words not
        present in ``original_instruction`` (e.g. adding 'bottle', 'silver', 'white', 'cans'),
        prunes hallucinated tokens or projects onto the sanitized anchor when strictly cleaner.
    """
    if candidate_prompt is None or not candidate_prompt.strip():
        return None

    cand = re.sub(r"\s+", " ", candidate_prompt.strip()).rstrip(".!").lower()
    sanitized_orig, was_noisy = sanitize_noisy_instruction(original_instruction)
    orig_tokens = set(_tokenize(original_instruction))
    cand_tokens = _tokenize(cand)
    if len(cand_tokens) < 2:
        return sanitized_orig if was_noisy else None

    hallucinated = [
        tok
        for tok in cand_tokens
        if tok not in orig_tokens
        and tok not in _FUNCTION_WORDS
        and not (allow_subgoal_subset and tok in _MANIPULATION_VERBS)
    ]
    if not hallucinated:
        if allow_subgoal_subset:
            return _ensure_subgoal_verb(cand, sanitized_orig)
        sanitized_content = {t for t in _tokenize(sanitized_orig) if t not in _FUNCTION_WORDS}
        cand_content = {t for t in cand_tokens if t not in _FUNCTION_WORDS}
        # Strict 100% content-word preservation: never let a VLM drop a stage verb or object
        # (e.g. rewriting "turn on the stove and put the moka pot on it" -> "put the moka pot...")
        if not sanitized_content.issubset(cand_content):
            return sanitized_orig
        # If the instruction is already clean and canonical, preserve exact wording verbatim
        # (including quantifiers like "both") so fine-tuned VLAs never drift out-of-distribution.
        if not was_noisy and set(_tokenize(sanitized_orig)) != set(cand_tokens):
            return sanitized_orig
        return cand

    # Candidate introduced hallucinated words not in original instruction!
    hall_set = set(hallucinated)
    filtered_words = [w for w in cand.split() if not any(t in hall_set for t in _tokenize(w))]
    pruned = re.sub(r"\s+", " ", " ".join(filtered_words)).strip(" ,.;")
    pruned_tokens = _tokenize(pruned)

    # Grammar sanity: never emit verb-less fragments (e.g. "up the tomato sauce and it in ...")
    if allow_subgoal_subset:
        return _ensure_subgoal_verb(pruned, sanitized_orig)

    starts_with_verb = bool(pruned_tokens) and pruned_tokens[0] in _MANIPULATION_VERBS
    # Prefer sanitized_orig ONLY if it cleanly removed noise (shorter & same-or-higher precision),
    # otherwise use the hallucination-pruned VLM candidate ONLY if grammatically valid!
    if was_noisy and len(_tokenize(sanitized_orig)) <= len(_tokenize(cand)) + 2:
        return sanitized_orig
    if starts_with_verb and len(pruned_tokens) >= 3:
        return pruned
    return sanitized_orig if was_noisy else None
