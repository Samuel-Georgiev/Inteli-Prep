"""
Rolling conversation buffer with automatic summarization.

Keeps the active conversation context under a token budget.
When the context approaches the limit, the oldest turns are summarized
and replaced with a compact system-level summary turn.

Token counting uses the Mistral SentencePiece tokenizer directly
(NOT tiktoken, which is approximate for Mistral).

Usage:
    from agent.memory.buffer import RollingConversationBuffer
    buf = RollingConversationBuffer(tokenizer)
    buf.add_turn("user", "Here is my solution: ...")
    buf.add_turn("assistant", "Good attempt. However...")
    context = buf.get_context()  # List[Dict[str, str]]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Dict

if TYPE_CHECKING:
    # Avoid a hard import at module load so this module is importable
    # even before the model is loaded (e.g., in tests).
    from transformers import PreTrainedTokenizerBase

_SUMMARY_PREFIX = "Previous conversation summary: "


class RollingConversationBuffer:
    """
    Maintains a sliding-window conversation history within a token budget.

    Args:
        tokenizer:          Mistral tokenizer used for exact token counting.
        max_tokens:         Hard cap on total context tokens (default: 4096).
        summary_threshold:  Token count at which summarization is triggered
                            before hitting the hard cap (default: 3000).
    """

    def __init__(
        self,
        tokenizer: "PreTrainedTokenizerBase",
        max_tokens: int = 4096,
        summary_threshold: int = 3000,
    ):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.summary_threshold = summary_threshold
        self._history: List[Dict[str, str]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_turn(self, role: str, content: str) -> None:
        """Append a turn and enforce the token budget."""
        assert role in {"system", "user", "assistant"}, f"Unknown role: {role}"
        self._history.append({"role": role, "content": content})
        self._enforce_limit()

    def get_context(self) -> List[Dict[str, str]]:
        """Return the current message list (safe to pass to the prompt builder)."""
        return list(self._history)

    def reset(self) -> None:
        """Clear all history."""
        self._history = []

    def token_count(self) -> int:
        """Current total token count across all turns."""
        return self._count_tokens(self._history)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _count_tokens(self, turns: List[Dict[str, str]]) -> int:
        combined = " ".join(t["content"] for t in turns)
        sp = self.tokenizer.instruct_tokenizer.tokenizer  # SentencePiece handle
        return len(sp.encode(combined, bos=False, eos=False))

    def _enforce_limit(self) -> None:
        """
        If total tokens exceed summary_threshold, compress the oldest turns.

        Strategy:
        1. Identify all turns except the most recent user+assistant pair.
        2. If there are enough old turns to summarize (> 2), generate a summary.
        3. Replace the old turns with a single system turn containing the summary.
        4. If we are still over max_tokens after summarization, hard-truncate
           by dropping the oldest turns one at a time.
        """
        if self._count_tokens(self._history) <= self.summary_threshold:
            return

        # Separate old turns (to summarize) from the last Q&A pair (keep intact).
        preserve_count = 2  # last user + assistant turn
        if len(self._history) <= preserve_count:
            return

        old_turns = self._history[:-preserve_count]
        recent_turns = self._history[-preserve_count:]

        if len(old_turns) >= 2:
            summary_text = self._generate_summary(old_turns)
            summary_turn = {
                "role": "system",
                "content": _SUMMARY_PREFIX + summary_text,
            }
            self._history = [summary_turn] + recent_turns
        else:
            # Not enough old turns to summarize  - just drop the oldest one.
            self._history = self._history[1:]

        # Hard-truncate if still over max (edge case with very long single turns).
        while self._count_tokens(self._history) > self.max_tokens and len(self._history) > 1:
            self._history = self._history[1:]

    def _generate_summary(self, turns: List[Dict[str, str]]) -> str:
        """
        Summarize a list of conversation turns.

        Imports the model lazily to avoid circular imports and to allow
        this module to be used in tests without a GPU.
        """
        try:
            from agent.inference.model import get_model  # lazy import
            model = get_model()
            text_block = "\n".join(
                f"{t['role'].capitalize()}: {t['content']}" for t in turns
            )
            return model.summarize(text_block)
        except Exception as e:
            # Fallback: return a truncated concatenation if model is unavailable.
            fallback = " | ".join(t["content"][:120] for t in turns[-4:])
            return f"[Summary unavailable: {e}] Recent context: {fallback}"
