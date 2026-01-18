"""
Generate interview training data using the Anthropic API.

Produces 300-500 structured JSONL samples in Mistral instruct format covering:
  5 topics x 3 difficulties x 3 levels = 45 combos, ~7-10 examples each

Usage:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-...
    python generate_dataset.py --output interview_train.jsonl --samples_per_combo 8
"""

import argparse
import json
import os
import random
import sys
import time

import anthropic

TOPICS = ["arrays", "trees", "graphs", "dynamic_programming", "strings", "binary_search"]
DIFFICULTIES = ["easy", "medium", "hard"]
LEVELS = ["junior", "mid", "senior"]

SYSTEM_PROMPT = (
    "You are an expert technical interviewer who writes high-quality coding interview "
    "questions for software engineering candidates. You always provide clear problem "
    "statements, example inputs/outputs, follow-up questions that probe deeper understanding, "
    "and explicit evaluation criteria including expected time/space complexity."
)

GENERATION_PROMPT_TEMPLATE = """\
Generate a complete technical interview exchange for the following specification:

Topic: {topic}
Difficulty: {difficulty}
Candidate level: {level}

Output the three sections below using EXACTLY these delimiters. \
Do not add any text before <<<QUESTION>>> or after the last <<<END>>>.

<<<QUESTION>>>
Full problem statement with constraints and 2-3 example inputs/outputs.
<<<FOLLOW_UP>>>
One follow-up question that probes deeper (e.g., optimize, edge case, variation).
<<<EVAL>>>
Bullet list of what a correct solution must demonstrate: algorithm, complexity, edge cases.
<<<END>>>

Rules:
- The question must be original, not a verbatim copy of a well-known problem (inspired is fine).
- Complexity expectations must match the difficulty level.
- Code examples are welcome inside any section.
"""

TRAINING_SYSTEM_PROMPT = (
    "You are a technical interviewer conducting a structured coding interview. "
    "You ask focused questions, probe understanding with follow-ups, and evaluate "
    "solutions against explicit criteria including time and space complexity."
)


def build_user_turn(topic: str, difficulty: str, level: str) -> str:
    article = "an" if topic[0] in "aeiou" else "a"
    return (
        f"I'm ready for my interview. Please give me {article} {difficulty} {topic} "
        f"problem suitable for a {level}-level software engineering candidate."
    )


def build_assistant_turn(question: str, follow_up: str, evaluation_criteria: str) -> str:
    return (
        f"**Question:**\n{question}\n\n"
        f"**Follow-up (once you have a solution):**\n{follow_up}\n\n"
        f"**Evaluation criteria:**\n{evaluation_criteria}"
    )


def _extract_section(text: str, start_tag: str, end_tag: str) -> str:
    """Extract text between two delimiter tags."""
    start = text.find(start_tag)
    end = text.find(end_tag, start)
    if start == -1 or end == -1:
        return ""
    return text[start + len(start_tag):end].strip()


def generate_one(client: anthropic.Anthropic, topic: str, difficulty: str, level: str) -> dict | None:
    prompt = GENERATION_PROMPT_TEMPLATE.format(topic=topic, difficulty=difficulty, level=level)

    try:
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text

        question = _extract_section(raw, "<<<QUESTION>>>", "<<<FOLLOW_UP>>>")
        follow_up = _extract_section(raw, "<<<FOLLOW_UP>>>", "<<<EVAL>>>")
        evaluation_criteria = _extract_section(raw, "<<<EVAL>>>", "<<<END>>>")

        if not question or not follow_up or not evaluation_criteria:
            preview = raw[:300].replace("\n", "\\n")
            print(
                f"  [WARN] Missing section for {topic}/{difficulty}/{level}. "
                f"Tags found: Q={bool(question)}, F={bool(follow_up)}, E={bool(evaluation_criteria)}\n"
                f"  [DEBUG] Raw start: {preview!r}",
                file=sys.stderr,
            )
            return None

        return {"question": question, "follow_up": follow_up, "evaluation_criteria": evaluation_criteria}

    except anthropic.APIError as e:
        print(f"  [WARN] API error for {topic}/{difficulty}/{level}: {e}", file=sys.stderr)
        return None


def to_training_sample(topic: str, difficulty: str, level: str, data: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": TRAINING_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_turn(topic, difficulty, level)},
            {
                "role": "assistant",
                "content": build_assistant_turn(
                    data["question"], data["follow_up"], data["evaluation_criteria"]
                ),
            },
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Generate interview training data")
    parser.add_argument("--output", default="interview_train.jsonl", help="Output JSONL file path")
    parser.add_argument("--samples_per_combo", type=int, default=8, help="Examples per topic/difficulty/level combo")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between API calls (rate limiting)")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    combos = [(t, d, l) for t in TOPICS for d in DIFFICULTIES for l in LEVELS]
    random.shuffle(combos)  # Shuffle so partial runs are diverse

    total_target = len(combos) * args.samples_per_combo
    print(f"Generating {total_target} samples across {len(combos)} combos ({args.samples_per_combo} each)...")
    print(f"Output: {args.output}\n")

    generated = 0
    failed = 0

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for idx, (topic, difficulty, level) in enumerate(combos):
            print(f"[{idx+1}/{len(combos)}] {topic} / {difficulty} / {level} ...", end=" ", flush=True)
            combo_ok = 0

            for sample_i in range(args.samples_per_combo):
                data = generate_one(client, topic, difficulty, level)
                if data:
                    record = to_training_sample(topic, difficulty, level, data)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    combo_ok += 1
                    generated += 1
                else:
                    failed += 1

                if sample_i < args.samples_per_combo - 1:
                    time.sleep(args.delay)

            print(f"{combo_ok}/{args.samples_per_combo} ok")
            time.sleep(args.delay)

    print(f"\nDone. {generated} samples written to {output_path}. {failed} failed.")
    if generated < total_target * 0.8:
        print("WARNING: Generated fewer than 80% of target samples. Check API key and rate limits.", file=sys.stderr)


if __name__ == "__main__":
    main()
