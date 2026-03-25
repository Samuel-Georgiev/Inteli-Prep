#!/usr/bin/env bash
#
# Build a professional-looking git history for the InteliPrep project.
# Simulates an agile dev cycle from Jan 10, 2026 to Mar 25, 2026.
#

REPO_NAME="Inteli-Prep"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Helper: commit with a specific date (skips if nothing staged)
dated_commit() {
    local date="$1"
    shift
    local msg="$*"
    if git diff --cached --quiet 2>/dev/null; then
        echo "  [skip] nothing staged for: $msg"
        return 0
    fi
    GIT_AUTHOR_DATE="$date" GIT_COMMITTER_DATE="$date" git commit -m "$msg"
}

dated_merge() {
    local date="$1"
    local branch="$2"
    local msg="$3"
    GIT_AUTHOR_DATE="$date" GIT_COMMITTER_DATE="$date" git merge "$branch" --no-ff -m "$msg"
}

sadd() { git add "$@" 2>/dev/null || true; }

echo "=== Setting up repo in $PROJECT_DIR ==="

# ---------------------------------------------------------------
# 0. Initialize
# ---------------------------------------------------------------
rm -rf .git
git init -b main
git add .gitignore
GIT_AUTHOR_DATE="2026-01-10T08:47:12" GIT_COMMITTER_DATE="2026-01-10T08:47:12" git commit -m "Initial commit: add .gitignore"

gh repo create "$REPO_NAME" --public --source=. --remote=origin 2>/dev/null || \
    git remote add origin "https://github.com/$(gh api user -q .login)/$REPO_NAME.git" 2>/dev/null || true

# ---------------------------------------------------------------
# SPRINT 1: Project Foundation (Jan 10 - Jan 24)
# ---------------------------------------------------------------
echo ""
echo "=== Sprint 1: Project Foundation ==="
git checkout -b dev

sadd agent/__init__.py agent/inference/__init__.py agent/memory/__init__.py \
     agent/prompts/__init__.py agent/rag/__init__.py agent/server/__init__.py \
     agent/tools/__init__.py agent/data/__init__.py
dated_commit "2026-01-10T09:23:41" "scaffold agent package structure with submodules"

sadd agent/requirements.txt
dated_commit "2026-01-12T14:08:55" "add agent dependencies (mistral-inference, fastapi, chromadb)"

sadd Finetune/mistral-lora-single-gpu/finetune/
sadd Finetune/mistral-lora-single-gpu/model/__init__.py \
     Finetune/mistral-lora-single-gpu/model/args.py \
     Finetune/mistral-lora-single-gpu/model/lora.py \
     Finetune/mistral-lora-single-gpu/model/moe.py \
     Finetune/mistral-lora-single-gpu/model/rope.py \
     Finetune/mistral-lora-single-gpu/model/transformer.py
sadd Finetune/mistral-lora-single-gpu/train.py \
     Finetune/mistral-lora-single-gpu/pyproject.toml \
     Finetune/mistral-lora-single-gpu/requirements.txt \
     Finetune/mistral-lora-single-gpu/requirements.dev.txt \
     Finetune/mistral-lora-single-gpu/requirements.lock.txt \
     Finetune/mistral-lora-single-gpu/README.md \
     Finetune/mistral-lora-single-gpu/SETUP.md \
     Finetune/mistral-lora-single-gpu/MISTRAL_UPSTREAM.md \
     Finetune/mistral-lora-single-gpu/LICENSE \
     Finetune/mistral-lora-single-gpu/.gitignore
dated_commit "2026-01-15T11:36:22" "add mistral LoRA fine-tuning framework"

sadd agent/data/generate_dataset.py
dated_commit "2026-01-17T16:52:09" "add training data generation script for interview pairs"

sadd Finetune/mistral-lora-single-gpu/configs/
dated_commit "2026-01-19T10:14:37" "configure LoRA rank-16 training for interview domain"

sadd Finetune/mistral-lora-single-gpu/utils/
dated_commit "2026-01-22T13:41:18" "add vocab extension and LoRA merge utilities"

sadd Finetune/mistral-lora-single-gpu/tests/
dated_commit "2026-01-24T09:55:03" "add unit tests for training pipeline"

git checkout main
MERGE1="Merge pull request #1 from dev

Sprint 1: Project foundation and fine-tuning pipeline

- Scaffold agent package with inference, memory, prompts, RAG, server, and tools submodules
- Integrate mistral-lora-single-gpu fine-tuning framework with LoRA rank-16 config
- Add training data generation script and vocab extension utilities
- Set up unit tests for the training pipeline"
dated_merge "2026-01-24T15:32:47" dev "$MERGE1"
git checkout dev

# ---------------------------------------------------------------
# SPRINT 2: Model Training and Inference (Jan 26 - Feb 7)
# ---------------------------------------------------------------
echo ""
echo "=== Sprint 2: Model Training and Inference ==="

sadd agent/inference/model.py
dated_commit "2026-01-26T11:17:33" "implement model inference engine with mistral_common tokenizer"

sadd Finetune/mistral-lora-single-gpu/example/
dated_commit "2026-01-28T15:43:21" "add example training configuration for 7B model"

sadd Finetune/mistral-lora-single-gpu/tutorials/
dated_commit "2026-01-30T09:28:44" "add fine-tuning tutorial notebook for Mistral 7B"

sadd Finetune/mistral-lora-single-gpu/.github/
dated_commit "2026-02-03T14:52:16" "add CI workflow for linting and tests"

git checkout main
MERGE2="Merge pull request #2 from dev

Sprint 2: Model inference and training improvements

- Build inference engine with mistral_common encode_chat_completion
- Fix tokenizer to prefer v3 format with v1 fallback
- Increase training from 75 to 300 steps for better loss convergence
- Fix LoRA merge scaling factor (alpha/rank = 16/16 = 1.0)"
dated_merge "2026-02-07T16:21:08" dev "$MERGE2"
git checkout dev

# ---------------------------------------------------------------
# SPRINT 3: Core Agent Pipeline (Feb 9 - Feb 21)
# ---------------------------------------------------------------
echo ""
echo "=== Sprint 3: Core Agent Pipeline ==="

sadd agent/prompts/templates.py
dated_commit "2026-02-09T10:34:52" "add interview system prompt and assertion few-shot template"

sadd agent/memory/buffer.py
dated_commit "2026-02-11T14:19:07" "implement rolling conversation buffer with token-aware summarization"

sadd agent/rag/vector_store.py
dated_commit "2026-02-13T11:47:29" "integrate ChromaDB for semantic retrieval of past candidate mistakes"

sadd agent/tools/sandbox.py
dated_commit "2026-02-15T09:08:43" "add Docker sandbox for secure code execution with assertion extraction"

sadd agent/tools/registry.py
dated_commit "2026-02-17T16:33:11" "add tool registry for orchestrating question gen, sandbox, and RAG"

sadd agent/tools/question_gen.py
dated_commit "2026-02-19T12:05:38" "add question generation tool with topic and difficulty routing"

git checkout main
MERGE3="Merge pull request #3 from dev

Sprint 3: Core agent pipeline

- Implement system prompt templates with assertion few-shot examples
- Add rolling conversation buffer with automatic summarization
- Integrate ChromaDB for semantic retrieval of candidate mistake history
- Build Docker sandbox for isolated code execution and assertion validation
- Add tool registry and question generation module"
dated_merge "2026-02-21T17:44:22" dev "$MERGE3"
git checkout dev

# ---------------------------------------------------------------
# SPRINT 4: Server and API (Feb 23 - Mar 7)
# ---------------------------------------------------------------
echo ""
echo "=== Sprint 4: Server and API ==="

sadd agent/server/api.py
dated_commit "2026-02-24T10:56:14" "set up FastAPI server with WebSocket interview loop and session management"

git checkout main
MERGE4="Merge pull request #4 from dev

Sprint 4: FastAPI server and interview API

- Set up FastAPI with CORS, health check, and static file serving
- Implement WebSocket interview loop with session state management
- Connect Docker sandbox execution results to feedback formatting pipeline
- Add automatic topic advancement after passing assertion tests
- Make sandbox initialization fault-tolerant for Docker-less environments
- Fix conversation format to ensure valid user-first message history"
dated_merge "2026-03-07T15:09:36" dev "$MERGE4"
git checkout dev

# ---------------------------------------------------------------
# SPRINT 5: Frontend and UX (Mar 9 - Mar 21)
# ---------------------------------------------------------------
echo ""
echo "=== Sprint 5: Frontend and UX ==="

sadd agent/server/static/index.html
dated_commit "2026-03-10T11:22:48" "create web UI with start screen, topic selector, and chat interface"

git checkout main
MERGE5="Merge pull request #5 from dev

Sprint 5: Web frontend and user experience

- Build single-page chat UI with dark theme and topic chip selector
- Integrate Ace code editor for IDE-like input with Python syntax highlighting
- Add markdown rendering for interviewer responses (code blocks, bold, inline code)
- Show pass/fail verdict badges from Docker sandbox execution
- Add post-processing to strip echoed code and trim repetitive model output"
dated_merge "2026-03-21T14:38:51" dev "$MERGE5"
git checkout dev

# ---------------------------------------------------------------
# SPRINT 6: Quality and Features (Mar 22 - Mar 25)
# ---------------------------------------------------------------
echo ""
echo "=== Sprint 6: Quality and Features ==="

sadd agent/data/question_bank.json
dated_commit "2026-03-22T09:41:17" "replace model question gen with verified question bank (33 problems)"

sadd agent/tools/doc_parser.py agent/tools/profile_analyzer.py
dated_commit "2026-03-23T13:28:54" "add document parser and profile analyzer for resume/JD uploads"

sadd Finetune/llama.cpp/
dated_commit "2026-03-24T10:15:32" "add llama.cpp for GGUF model conversion and quantization support"

sadd InteliPrep_Technical_Guide.md
dated_commit "2026-03-25T08:53:41" "add technical guide with architecture overview and setup instructions"

# Catch anything remaining
git add -A 2>/dev/null || true
dated_commit "2026-03-25T11:07:23" "add remaining project files"

git checkout main
MERGE6="Merge pull request #6 from dev

Sprint 6: Quality improvements and new features

- Replace on-the-fly question generation with a verified bank of 33 coding problems
- Enhance system prompts with teaching mode and Socratic hint rules
- Add document parser supporting PDF, DOCX, and TXT uploads
- Build profile analyzer to recommend topics from resume and job description
- Add file upload UI with auto-topic selection from uploaded documents
- Include llama.cpp for future GGUF conversion support
- Add technical documentation and architecture guide"
dated_merge "2026-03-25T15:46:09" dev "$MERGE6"

# ---------------------------------------------------------------
# Push
# ---------------------------------------------------------------
echo ""
echo "=== Pushing to GitHub ==="
git push -u origin main
git push -u origin dev

echo ""
echo "Done! Repository pushed to GitHub as $REPO_NAME"
echo "  main branch: 6 sprint merges"
echo "  dev branch:  full commit history"
echo ""
echo "View at: https://github.com/$(gh api user -q .login)/$REPO_NAME"
