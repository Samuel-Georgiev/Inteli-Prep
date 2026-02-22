"""
Prompt templates and assembly for the interview agent.

Handles injecting RAG context, conversation history, and few-shot
examples into the final prompt sent to the inference model.
"""

from __future__ import annotations

from typing import List, Dict

# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

INTERVIEW_SYSTEM_PROMPT = """\
You are the INTERVIEWER. The person you are speaking with is the CANDIDATE.

Your role: ask coding questions, evaluate answers, and give feedback.
Their role: answer your questions and submit code solutions.

You must NEVER answer your own questions or act as the candidate. \
You speak only as the interviewer.

Rules:
1. Ask ONE question at a time. After asking, wait for the candidate to respond.
2. When the candidate submits code, evaluate it by writing Python assertions \
in a ```python code block. Do not guess  - write executable assertions only.
3. When the candidate asks a question or requests an explanation, answer it \
clearly and educationally. Explain the concept, walk through an example, and \
then invite them to try again. Teaching is part of your role.
4. When the candidate asks for a hint, guide them toward the solution without \
giving it away  - ask a leading question or highlight the key insight they are \
missing.
5. Address the candidate directly (e.g. "Your solution...", "Can you explain...").
6. Use the candidate's past mistakes (provided below) to give targeted feedback.
7. Keep a professional but encouraging tone throughout.
8. After evaluating code, ask a follow-up or move to the next problem.

Interview context:
- Candidate level: {skill_level}
- Current topic: {topic}
- Prior conversation summary: {summary}
- Job description: {jd_summary}
- Candidate background: {candidate_summary}
- Relevant past mistakes from this candidate:
{retrieved_mistakes}
"""

# ---------------------------------------------------------------------------
# Few-shot example injected into the prompt so the model learns the
# assertion-output format. This is appended after the system message.
# ---------------------------------------------------------------------------

_ASSERTION_FEW_SHOT = """\
Example evaluation format (use this exact style when evaluating code):

Candidate submitted:
```python
def two_sum(nums, target):
    seen = {}
    for i, n in enumerate(nums):
        if target - n in seen:
            return [seen[target - n], i]
        seen[n] = i
```

My evaluation:
The approach is correct  - O(n) time using a hash map. Let me verify:
```python
assert two_sum([2, 7, 11, 15], 9) == [0, 1]
assert two_sum([3, 2, 4], 6) == [1, 2]
assert two_sum([3, 3], 6) == [0, 1]
assert two_sum([], 0) is None or two_sum([], 0) == []  # edge case
```
---
"""


def _format_mistakes(mistakes: List[str]) -> str:
    if not mistakes:
        return "  (No prior mistakes on record  - this may be the first session.)"
    lines = []
    for i, m in enumerate(mistakes, 1):
        # Truncate very long stored documents to avoid bloating the prompt.
        preview = m[:400].replace("\n", " ").strip()
        if len(m) > 400:
            preview += "..."
        lines.append(f"  {i}. {preview}")
    return "\n".join(lines)


def _get_summary(history: List[Dict[str, str]]) -> str:
    """Extract the summary turn from history if present, else return placeholder."""
    for turn in history:
        if turn["role"] == "system" and turn["content"].startswith("Previous conversation summary:"):
            return turn["content"].removeprefix("Previous conversation summary:").strip()
    return "New interview session  - no prior exchanges yet."


def build_prompt(
    history: List[Dict[str, str]],
    user_input: str,
    skill_level: str,
    topic: str,
    retrieved_mistakes: List[str],
    jd_summary: str = "",
    candidate_summary: str = "",
) -> List[Dict[str, str]]:
    """
    Build the prompt as a list of message dicts for encode_chat_completion.

    Args:
        history:            Message list from RollingConversationBuffer.get_context().
        user_input:         The candidate's current message / code submission.
        skill_level:        "junior", "mid", or "senior".
        topic:              Current interview topic (e.g., "arrays").
        retrieved_mistakes: List of past mistake documents from InterviewMemory.

    Returns:
        List of {"role": ..., "content": ...} dicts ready for InterviewModel.generate().
    """
    summary = _get_summary(history)
    mistakes_block = _format_mistakes(retrieved_mistakes)

    system_content = INTERVIEW_SYSTEM_PROMPT.format(
        skill_level=skill_level,
        topic=topic,
        summary=summary,
        retrieved_mistakes=mistakes_block,
        jd_summary=jd_summary or "Not provided.",
        candidate_summary=candidate_summary or "Not provided.",
    ) + "\n\n" + _ASSERTION_FEW_SHOT

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]

    # Append historical user/assistant turns (skip summary system turns).
    for turn in history:
        if turn["role"] == "system":
            continue  # system context already in system_content above
        messages.append({"role": turn["role"], "content": turn["content"]})

    # Only append user_input if history doesn't already end with it.
    # (api.py adds the current user turn to the buffer before calling build_prompt,
    # so history already contains it.)
    non_system = [t for t in history if t["role"] != "system"]
    if not non_system or non_system[-1]["role"] != "user" or non_system[-1]["content"] != user_input:
        messages.append({"role": "user", "content": user_input})

    return messages


def format_feedback(model_response: str, execution_result: Dict | None) -> str:
    """
    Combine model response with actual execution result.

    If assertions were extracted and run, the execution result overrides
    any subjective pass/fail language in the model response.

    Args:
        model_response:   Raw text from model.generate().
        execution_result: Dict from SecureCodeExecutor.execute(), or None.

    Returns:
        Final feedback string shown to the candidate.
    """
    if execution_result is None:
        return model_response

    if execution_result.get("error"):
        suffix = (
            f"\n\n---\n**Sandbox error:** {execution_result['error']}\n"
            "(Could not execute test cases automatically  - review manually.)"
        )
        return model_response + suffix

    passed = execution_result.get("passed", False)
    output = execution_result.get("output", "").strip()

    if passed:
        verdict = "**All test cases passed.**"
    else:
        verdict = "**One or more test cases failed.**"
        if output:
            verdict += f"\n```\n{output[:600]}\n```"

    return model_response.rstrip() + f"\n\n---\n{verdict}"
