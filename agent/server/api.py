"""
FastAPI server for the technical interview agent.

Endpoints:
  POST /start_interview   - Start a new session, returns session_id + first question.
  WS   /ws/{session_id}   - WebSocket for the live interview loop.
  GET  /health            - Health check.

Run with:
    uvicorn agent.server.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
import uuid
from typing import Dict, List, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.inference.model import get_model
from agent.rag.vector_store import InterviewMemory
from agent.memory.buffer import RollingConversationBuffer
from agent.tools.registry import InterviewAgentTools
from agent.tools.question_gen import generate_question
from agent.tools.sandbox import SecureCodeExecutor, extract_assertions
from agent.prompts.templates import build_prompt, format_feedback

app = FastAPI(title="InteliPrep Interview Agent", version="1.0.0")

_STATIC = os.path.join(os.path.dirname(__file__), "static")

@app.get("/")
async def serve_ui():
    return FileResponse(os.path.join(_STATIC, "index.html"))

# ---------------------------------------------------------------------------
# Global singletons (loaded once at startup)
# ---------------------------------------------------------------------------

_model = None
_memory = InterviewMemory()
_executor = None
_tools = InterviewAgentTools()

# In-memory session store. For production, replace with Redis.
_sessions: Dict[str, Dict[str, Any]] = {}


@app.on_event("startup")
async def _startup():
    global _model, _executor
    _model = get_model()
    try:
        _executor = SecureCodeExecutor()
    except RuntimeError as e:
        print(f"[WARNING] Sandbox disabled: {e}")
        _executor = None

    # Register tools.
    _tools.register_tool(
        "generate_question",
        generate_question,
        "Generate a coding interview question for a given topic, difficulty, and candidate level.",
    )


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class InterviewConfig(BaseModel):
    candidate_name: str
    skill_level: str          # "junior" | "mid" | "senior"
    topics: List[str]         # e.g. ["arrays", "trees"]
    email: str = ""
    candidate_id: str = ""    # Optional stable ID for RAG continuity
    jd_summary: str = ""      # Truncated job description (from /parse_docs)
    candidate_summary: str = ""  # Truncated resume text (from /parse_docs)


class StartInterviewResponse(BaseModel):
    session_id: str
    first_question: str


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/parse_docs")
async def parse_docs(
    resume: UploadFile | None = File(None),
    job_description: UploadFile | None = File(None),
):
    """
    Extract text from uploaded resume / JD files and return interview recommendations.

    Returns suggested topics, skill level, and truncated summaries to pre-populate
    the start form and inject into the interview system prompt.
    """
    from agent.tools.doc_parser import extract_text
    from agent.tools.profile_analyzer import recommend_interview

    resume_text = ""
    jd_text = ""

    if resume and resume.filename:
        resume_text = extract_text(await resume.read(), resume.filename)
    if job_description and job_description.filename:
        jd_text = extract_text(await job_description.read(), job_description.filename)

    return recommend_interview(resume_text, jd_text)


@app.post("/start_interview", response_model=StartInterviewResponse)
async def start_interview(config: InterviewConfig):
    if not config.topics:
        raise HTTPException(status_code=400, detail="At least one topic is required.")

    skill_level = config.skill_level.lower().strip()
    if skill_level not in {"junior", "mid", "senior"}:
        raise HTTPException(status_code=400, detail="skill_level must be junior, mid, or senior.")

    session_id = str(uuid.uuid4())
    candidate_id = config.candidate_id or config.email or session_id

    tokenizer = _model.tokenizer
    buffer = RollingConversationBuffer(tokenizer)

    # Generate the opening question.
    first_topic = config.topics[0]
    first_question = _tools.execute_tool(
        "generate_question",
        topic=first_topic,
        difficulty="medium",
        candidate_level=skill_level,
    )

    buffer.add_turn("user", "I'm ready for my interview.")
    buffer.add_turn("assistant", first_question)

    _sessions[session_id] = {
        "config": config,
        "candidate_id": candidate_id,
        "buffer": buffer,
        "current_topic_idx": 0,
        "current_question": first_question,
        "turn_count": 0,
    }

    return StartInterviewResponse(session_id=session_id, first_question=first_question)


# ---------------------------------------------------------------------------
# WebSocket interview loop
# ---------------------------------------------------------------------------

@app.websocket("/ws/{session_id}")
async def interview_ws(websocket: WebSocket, session_id: str):
    if session_id not in _sessions:
        await websocket.close(code=4004)
        return

    await websocket.accept()
    session = _sessions[session_id]

    try:
        while True:
            candidate_message: str = await websocket.receive_text()
            session["turn_count"] += 1

            config: InterviewConfig = session["config"]
            buffer: RollingConversationBuffer = session["buffer"]
            candidate_id: str = session["candidate_id"]
            current_question: str = session["current_question"]
            topic_idx: int = session["current_topic_idx"]
            current_topic = config.topics[min(topic_idx, len(config.topics) - 1)]

            # 1. Add candidate turn to buffer.
            buffer.add_turn("user", candidate_message)

            # 2. RAG retrieval of similar past mistakes.
            retrieved = _memory.retrieve_similar_mistakes(
                current_question=current_question,
                current_code=candidate_message,
                candidate_id=candidate_id,
            )

            # 3. Build prompt with full context.
            prompt = build_prompt(
                history=buffer.get_context(),
                user_input=candidate_message,
                skill_level=config.skill_level,
                topic=current_topic,
                retrieved_mistakes=retrieved,
                jd_summary=config.jd_summary,
                candidate_summary=config.candidate_summary,
            )

            # 4. Generate model response.
            model_response = _model.generate(prompt, max_new_tokens=512)
            model_response = _trim_repetition(model_response)
            model_response = _strip_echoed_code(model_response, candidate_message)
            if not model_response.strip():
                model_response = "I've reviewed your solution. Let me verify it with some test cases."

            # 5. Extract assertions and execute in sandbox.
            assertions = extract_assertions(model_response)
            execution_result = None
            if assertions and _executor is not None:
                execution_result = _executor.execute(
                    code=candidate_message,
                    test_cases=assertions,
                )

                # 6. Classify the error type for RAG storage.
                if execution_result and not execution_result["passed"]:
                    output = execution_result.get("output", "")
                    error_type = _classify_error(output)
                    _memory.store_interaction(
                        question=current_question,
                        user_code=candidate_message,
                        feedback=model_response,
                        error_type=error_type,
                        candidate_id=candidate_id,
                    )

            # 7. Format final feedback (execution result overrides model scoring).
            feedback = format_feedback(model_response, execution_result)

            # 8. Add assistant turn to buffer.
            buffer.add_turn("assistant", feedback)

            # 9. Check if we should advance to the next topic.
            if execution_result and execution_result["passed"] and session["turn_count"] % 3 == 0:
                next_idx = topic_idx + 1
                if next_idx < len(config.topics):
                    session["current_topic_idx"] = next_idx
                    next_topic = config.topics[next_idx]
                    next_question = _tools.execute_tool(
                        "generate_question",
                        topic=next_topic,
                        difficulty="medium",
                        candidate_level=config.skill_level,
                    )
                    session["current_question"] = next_question
                    feedback += f"\n\n---\n**Moving to the next topic: {next_topic}**\n\n{next_question}"

            # 10. Send response back to client.
            await websocket.send_json({
                "feedback": feedback,
                "execution_result": execution_result,
                "turn": session["turn_count"],
            })

    except WebSocketDisconnect:
        pass
    finally:
        # Clean up session after disconnect.
        _sessions.pop(session_id, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trim_repetition(text: str, window: int = 3) -> str:
    """Cut output at the point where lines start repeating (handles model loops)."""
    lines = text.splitlines()
    seen: set[str] = set()
    result: list[str] = []
    repeat_count = 0
    for line in lines:
        key = line.strip().lower()
        if key and key in seen:
            repeat_count += 1
            if repeat_count >= window:
                break
        else:
            repeat_count = 0
            result.append(line)
            if key:
                seen.add(key)
    return "\n".join(result).strip()


def _strip_echoed_code(response: str, candidate_code: str) -> str:
    """
    Strip any leading echo of the candidate's code from the model response.

    The model often repeats the submitted code before its evaluation. This
    function detects that echo block (comparing stripped lines, ignoring
    indentation differences) and removes it, leaving only the evaluation text.
    """
    if not candidate_code.strip():
        return response

    # Build a set of meaningful code lines for fast lookup (stripped, non-empty, non-comment).
    candidate_lines: set[str] = set()
    for line in candidate_code.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            candidate_lines.add(s)

    if not candidate_lines:
        return response

    resp_lines = response.splitlines()
    echo_end_idx = 0
    consecutive_echo = 0

    for i, line in enumerate(resp_lines):
        s = line.strip()
        if not s or s.startswith("#"):
            continue  # skip blank / comment lines
        if s in candidate_lines:
            consecutive_echo += 1
            echo_end_idx = i + 1
        else:
            if consecutive_echo >= 3:
                break  # real content starts here
            else:
                break  # no significant echo at the top  - leave response alone

    if consecutive_echo >= 3:
        result = "\n".join(resp_lines[echo_end_idx:]).strip()
        if len(result) >= 20:
            return result

    return response


def _classify_error(output: str) -> str:
    """Classify failure output into a broad error category for RAG metadata."""
    output_lower = output.lower()
    if "assertionerror" in output_lower:
        return "logic"
    if "timeout" in output_lower or "time limit" in output_lower:
        return "timeout"
    if "syntaxerror" in output_lower or "indentationerror" in output_lower:
        return "syntax"
    if "typeerror" in output_lower or "attributeerror" in output_lower:
        return "algorithm"
    if "indexerror" in output_lower or "keyerror" in output_lower:
        return "edge_case"
    return "logic"
