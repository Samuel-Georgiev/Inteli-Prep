"""
Question generation tool for the interview agent.

Loads verified questions from the static question bank (agent/data/question_bank.json)
rather than generating them on-the-fly, ensuring all examples and complexity claims
are mathematically correct.
"""

from __future__ import annotations

import json
import os
import random
from typing import List, Dict

VALID_TOPICS = {
    "arrays", "trees", "graphs", "dynamic programming",
    "strings", "binary search", "linked lists", "heaps",
    "hash tables", "recursion", "sorting",
}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_LEVELS = {"junior", "mid", "senior"}

# Map candidate level to preferred difficulty order (first match wins).
_LEVEL_DIFFICULTY = {
    "junior": ["easy", "medium"],
    "mid":    ["medium", "easy", "hard"],
    "senior": ["medium", "hard", "easy"],
}

_BANK: List[Dict] | None = None


def _load_bank() -> List[Dict]:
    global _BANK
    if _BANK is None:
        bank_path = os.path.join(
            os.path.dirname(__file__), "..", "data", "question_bank.json"
        )
        with open(os.path.normpath(bank_path), encoding="utf-8") as f:
            _BANK = json.load(f)
    return _BANK


def generate_question(topic: str, difficulty: str, candidate_level: str) -> str:
    """
    Return a verified interview question for the given topic, difficulty, and level.

    Pulls from the static question bank. Falls back to a different difficulty
    (based on candidate level) if no exact match exists for the requested topic.
    """
    topic = topic.lower().strip()
    difficulty = difficulty.lower().strip()
    candidate_level = candidate_level.lower().strip()

    if topic not in VALID_TOPICS:
        topic = "arrays"
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "medium"
    if candidate_level not in VALID_LEVELS:
        candidate_level = "mid"

    bank = _load_bank()

    # Try exact topic + difficulty match first.
    matches = [q for q in bank if q["topic"] == topic and q["difficulty"] == difficulty]

    # Fall back through the level's preferred difficulty order.
    if not matches:
        for fallback_diff in _LEVEL_DIFFICULTY[candidate_level]:
            matches = [q for q in bank if q["topic"] == topic and q["difficulty"] == fallback_diff]
            if matches:
                break

    # Last resort: any question for this topic.
    if not matches:
        matches = [q for q in bank if q["topic"] == topic]

    # If topic not in bank at all, fall back to arrays.
    if not matches:
        matches = [q for q in bank if q["topic"] == "arrays"]

    return random.choice(matches)["text"]
