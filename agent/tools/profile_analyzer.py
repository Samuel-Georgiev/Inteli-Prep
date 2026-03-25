"""
Keyword-based analysis of resume and job description text.

Extracts relevant interview topics and candidate/role level from free text,
then produces interview recommendations and prompt-ready summaries.
"""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# Keyword maps
# ---------------------------------------------------------------------------

_TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "arrays":               ["array", "subarray", "sliding window", "two pointer",
                             "prefix sum", "contiguous"],
    "strings":              ["string", "palindrome", "substring", "anagram",
                             "pattern matching", "regex"],
    "trees":                ["tree", "binary tree", "bst", "trie", "heap",
                             "binary search tree", "traversal"],
    "graphs":               ["graph", "bfs", "dfs", "connected component",
                             "topological", "shortest path", "network"],
    "dynamic programming":  ["dynamic programming", " dp ", "memoization",
                             "subsequence", "knapsack", "optimization"],
    "binary search":        ["binary search", "sorted array", "logarithmic",
                             "search space"],
    "linked lists":         ["linked list", "doubly linked", "singly linked"],
    "hash tables":          ["hash", "hashmap", "dictionary", "lookup table",
                             "collision", "key-value"],
    "recursion":            ["recursion", "recursive", "backtracking",
                             "divide and conquer", "base case"],
    "sorting":              ["sort", "merge sort", "quicksort", "heapsort",
                             "comparison sort"],
}

_LEVEL_SIGNALS: Dict[str, List[str]] = {
    "junior":  ["junior", "entry level", "entry-level", "graduate", "intern",
                "new grad", "0-2 years", "0 to 2 years", "1 year", "2 years"],
    "mid":     ["mid-level", "mid level", "intermediate", "2-5 years",
                "2 to 5 years", "3 years", "4 years", "5 years"],
    "senior":  ["senior", "lead", "principal", "staff engineer", "architect",
                "5+ years", "6+ years", "7+ years", "10 years", "experienced"],
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_text(text: str) -> Dict:
    """
    Score a document against known topics and detect seniority level.

    Returns:
        {
            "topics":  list of matched topics sorted by relevance score,
            "level":   "junior" | "mid" | "senior" | None,
        }
    """
    t = text.lower()

    topic_scores: Dict[str, int] = {}
    for topic, keywords in _TOPIC_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in t)
        if score:
            topic_scores[topic] = score

    topics = sorted(topic_scores, key=topic_scores.__getitem__, reverse=True)

    level = None
    for lvl, signals in _LEVEL_SIGNALS.items():
        if any(sig in t for sig in signals):
            level = lvl
            break

    return {"topics": topics[:6], "level": level}


def recommend_interview(resume_text: str, jd_text: str) -> Dict:
    """
    Combine resume and JD analysis into interview recommendations.

    JD signals take priority over resume signals for topic and level selection.

    Returns:
        {
            "topics":             list[str],   # recommended topics (≤6)
            "level":              str,          # "junior"|"mid"|"senior"
            "jd_summary":         str,          # truncated JD text for prompt
            "candidate_summary":  str,          # truncated resume text for prompt
        }
    """
    resume = analyze_text(resume_text) if resume_text.strip() else {"topics": [], "level": None}
    jd     = analyze_text(jd_text)     if jd_text.strip()     else {"topics": [], "level": None}

    # Merge: JD topics first, fill remaining slots from resume, deduplicate.
    merged_topics = list(dict.fromkeys(jd["topics"] + resume["topics"]))[:6]

    level = jd["level"] or resume["level"] or "mid"

    return {
        "topics":            merged_topics or ["arrays", "strings"],
        "level":             level,
        "jd_summary":        _truncate(jd_text, 500),
        "candidate_summary": _truncate(resume_text, 500),
    }


def _truncate(text: str, max_chars: int) -> str:
    text = " ".join(text.split())  # collapse whitespace
    return (text[:max_chars] + "…") if len(text) > max_chars else text
