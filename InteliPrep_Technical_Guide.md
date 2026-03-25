# InteliPrep: A Complete Technical Guide to Building an AI Interview Agent

**From Zero to Fine-Tuned LLM — Every Component Explained**

---

## Table of Contents

1. [Part 1: Foundations — What Are AI Agents?](#part-1-foundations)
2. [Part 2: Repository Architecture — The Full Picture](#part-2-repository-architecture)
3. [Part 3: LoRA — Deep Dive](#part-3-lora-deep-dive)
4. [Part 4: Decisions and Trade-offs](#part-4-decisions-and-trade-offs)
5. [Part 5: Step-by-Step Walkthrough](#part-5-step-by-step-walkthrough)
6. [Part 6: Glossary](#part-6-glossary)

---

# Part 1: Foundations — What Are AI Agents?

## 1.1 What Is a Language Model vs. an AI Agent?

To understand what this project builds, you need to understand the difference between a raw language model and an agent.

A **language model** (like Mistral 7B, GPT-4, or Claude) is, at its core, a function: you give it text, it predicts the next token. That is literally all it does — it computes a probability distribution over all possible next words and picks one. You string these predictions together to produce a sentence, a paragraph, a response. The model has no memory between calls, cannot access the internet, cannot run code, and cannot take actions in the world. It is a very sophisticated text completion machine.

An **AI agent** wraps that language model in a loop and gives it the ability to *do things*. The agent can call functions ("tools"), observe results, and react — repeatedly, across multiple turns. It has memory, it can access external systems, and its behavior emerges from the combination of the model's reasoning capability and the scaffolding that routes that reasoning into action.

Think of it this way: a language model is a brain in a jar. An agent is that brain connected to hands, eyes, and a notebook.

## 1.2 The Agent Loop: Observe → Think → Act → Observe

Every AI agent, regardless of complexity, implements some version of this loop:

```
while interview_is_ongoing:
    observation = receive_candidate_message()        # Observe
    context     = retrieve_memory(observation)       # Think (prep)
    plan        = model.generate(context)            # Think (reason)
    action      = extract_action_from_plan(plan)     # Act
    result      = execute_action(action)             # Act
    update_memory(observation, plan, result)         # Learn
    send_response(format(plan, result))              # Observe (next turn)
```

In this repository, that loop lives in `agent/server/api.py`, in the `interview_ws` WebSocket handler (lines 128–223). Each iteration of the `while True:` loop at line 137 is one full cycle: receive → retrieve RAG context → build prompt → generate → execute sandbox → format → send.

The key insight is that the **model itself does not drive the loop**. The model is just one step — the "think" step. The scaffolding (FastAPI server, tool registry, RAG system, sandbox) handles everything else. This is a fundamental architecture principle in agentic systems.

## 1.3 Key Concepts in Agentic AI

### Tool Use

A "tool" is any callable function that the agent can invoke based on the model's output. Tools allow the agent to interact with the outside world: search the web, run code, query a database, send an email.

In this project, tools are registered in `agent/tools/registry.py`. The `InterviewAgentTools` class (lines 19–72) acts as a dictionary: names map to functions. The agent does not pick tools autonomously — the server code decides which tools to call based on context. This is a **hardcoded tool dispatch** pattern, simpler than fully autonomous tool selection but more reliable.

The tools registered are:
- `generate_question` (`agent/tools/question_gen.py`) — asks the fine-tuned model to produce a new interview question
- `SecureCodeExecutor.execute` (`agent/tools/sandbox.py`) — runs candidate code in Docker and returns pass/fail

### Memory

Agents need memory for two reasons: to maintain conversation context within a session, and to carry knowledge across sessions.

This project implements both:

- **Short-term memory**: The `RollingConversationBuffer` in `agent/memory/buffer.py` stores the current conversation as a list of `{role, content}` dicts. It has a 4,096 token limit and automatically compresses old turns by summarizing them.

- **Long-term memory**: `InterviewMemory` in `agent/rag/vector_store.py` is a ChromaDB vector database that persists across sessions. It stores every candidate mistake as a text document, and retrieves semantically similar past errors to inject into the system prompt.

### Reasoning

The model's reasoning happens in `agent/inference/model.py`. The `generate()` method (lines 66–95) takes a fully-assembled prompt string and produces a response. The reasoning quality is determined by: (1) the base model's capabilities, (2) the fine-tuning that shaped its style for interview contexts, and (3) the system prompt that tells it how to behave.

### Autonomy

This agent is **semi-autonomous**: it makes decisions (what feedback to give, how to evaluate code) but does not choose which tools to call. The server orchestrates tool calls explicitly. A fully autonomous agent would have the model itself decide "I should call the sandbox tool now" — but that requires either function-calling fine-tuning or a reasoning framework like ReAct. The simpler approach here is deliberate: reliability over flexibility.

## 1.4 How This Agent Interacts with Its Environment

The agent's environment consists of:

1. **The candidate** — communicates via WebSocket (`/ws/{session_id}`), sends text messages and code
2. **The model** — a fine-tuned Mistral 7B loaded in `agent/inference/model.py`
3. **The vector database** — ChromaDB, persisted to disk at `agent/rag/db/`
4. **Docker** — isolated Python 3.10 containers for code execution
5. **The tool registry** — a dictionary of callable functions

The flow through these components for each candidate message:

```
Candidate sends code/text
    → WebSocket receives (api.py:138)
    → RAG query (vector_store.py:92)
    → Prompt assembly (templates.py:89)
    → Model generate (model.py:66)
    → Assertion extraction (sandbox.py:60)
    → Docker execution (sandbox.py:117)
    → Feedback formatting (templates.py:162)
    → RAG storage (vector_store.py:58)
    → WebSocket sends response (api.py:213)
```

## 1.5 Common Agent Architectures

To understand where this project sits in the landscape of agent architectures:

**ReAct (Reason + Act)**: The model alternates between "Thought" and "Action" tokens, explicitly reasoning about what to do before doing it. Popular in LangChain. Not used here — complexity overhead not justified for a focused interview task.

**Tool-calling agents**: The model generates structured JSON specifying which tool to call and with what arguments. The runtime executes the tool and feeds results back. Used by GPT-4 with function calling. This project uses a simpler variant: the model generates free text, and the server extracts assertions from that text to run in the sandbox.

**RAG-augmented agents**: The model's context is enriched with retrieved documents before generation. This project uses this pattern for personalization — past mistakes retrieved from ChromaDB are injected into the system prompt.

**Pipeline agents**: A fixed sequence of steps, hardcoded by the developer, where the model is one step among many. This is what this project implements. The `interview_ws` function in `api.py` is the pipeline.

---

# Part 2: Repository Architecture — The Full Picture

## 2.1 Directory Layout

```
C:\Projects\inteli_prep\
│
├── Finetune\
│   └── mistral-lora-single-gpu\     # Training framework (Mistral's official code)
│       ├── train.py                  # Entry point for training
│       ├── model\
│       │   ├── transformer.py        # Mistral 7B architecture from scratch
│       │   ├── lora.py               # LoRALinear layer implementation
│       │   ├── rope.py               # Rotary position embeddings
│       │   ├── args.py               # ModelArgs, LoraArgs dataclasses
│       │   ├── moe.py                # Mixture-of-Experts (for 8x7B variant)
│       │   └── mistral-7b/           # Base model weights + config
│       │       ├── consolidated.00.pth
│       │       └── params.json
│       ├── finetune\
│       │   ├── args.py               # TrainArgs — all training hyperparameters
│       │   ├── wrapped_model.py      # FSDP wrapping, LoRA init, model loading
│       │   ├── loss.py               # compute_loss_with_mask
│       │   ├── checkpointing.py      # Saves LoRA adapters or full model
│       │   ├── distributed.py        # NCCL/FSDP utilities
│       │   ├── mixed_precision.py    # bfloat16 training + fp32 optimizer
│       │   ├── utils.py              # TrainState, set_random_seed
│       │   ├── eval.py               # Perplexity evaluation
│       │   └── data\
│       │       ├── tokenize.py       # JSONL → tokens + loss masks
│       │       ├── dataset.py        # Batching, chunking, shuffling
│       │       ├── data_loader.py    # Batch class, build_data_loader
│       │       └── args.py           # DataArgs, InstructArgs
│       ├── utils\
│       │   ├── merge_lora.py         # Merge LoRA adapter into base weights
│       │   ├── validate_data.py      # Pre-training data format checker
│       │   └── extend_model_vocab.py # Vocab extension (32000 → 32768)
│       └── configs\
│           └── interview_lora.yaml   # Training config for this project
│
└── agent\                            # Inference + agent runtime
    ├── requirements.txt
    ├── data\
    │   ├── generate_dataset.py       # Claude API → training JSONL
    │   └── interview_train.jsonl     # Generated training data
    ├── inference\
    │   └── model.py                  # HuggingFace loader, generate(), summarize()
    ├── rag\
    │   └── vector_store.py           # ChromaDB + sentence-transformers RAG
    ├── memory\
    │   └── buffer.py                 # RollingConversationBuffer
    ├── tools\
    │   ├── registry.py               # InterviewAgentTools
    │   ├── question_gen.py           # generate_question() tool
    │   └── sandbox.py                # Docker code executor
    ├── prompts\
    │   └── templates.py              # INTERVIEW_SYSTEM_PROMPT, build_prompt()
    └── server\
        └── api.py                    # FastAPI + WebSocket server
```

## 2.2 Entry Points and Control Flow

There are two separate execution paths in this project: **training** and **serving**.

### Training Entry Point: `train.py`

Training begins when you run:
```bash
torchrun --standalone --nproc-per-node=1 train.py --config=configs/interview_lora.yaml
```

`torchrun` is PyTorch's distributed training launcher. Even for single-GPU training, it sets environment variables like `LOCAL_RANK=0` and `WORLD_SIZE=1` that the training code uses to initialize the distributed process group. Without `torchrun`, the `LOCAL_RANK` variable is missing and training refuses to start (this is checked at line 77 of `train.py`).

The `train.py` file has one public function, `train(config: str)` (line 59), which:
1. Loads `TrainArgs` from the YAML config file
2. Calls `_train(args, exit_stack)` with an `ExitStack` for resource cleanup

`_train()` (line 69) is the meat of training:
1. Sets random seed (reproducibility)
2. Initializes the NCCL process group (distributed communication)
3. Creates run directory and saves config
4. Sets up metrics loggers (TensorBoard/W&B/MLflow)
5. Detects whether to use Tekken tokenizer based on vocab size
6. Builds data loaders
7. Loads model with LoRA and FSDP wrapping
8. Creates AdamW optimizer and OneCycleLR scheduler
9. Runs the training loop (lines 224–323)
10. Saves checkpoint at end

### Serving Entry Point: `agent/server/api.py`

Serving begins when you run:
```bash
uvicorn agent.server.api:app --host 0.0.0.0 --port 8000
```

FastAPI's `@app.on_event("startup")` hook (line 45) triggers `_startup()`, which:
1. Loads the fine-tuned model via `get_model()`
2. Creates the Docker executor `SecureCodeExecutor()`
3. Registers the `generate_question` tool

Then the server accepts:
- `POST /start_interview` → creates a session, generates first question, returns `session_id`
- `WS /ws/{session_id}` → runs the live interview loop
- `GET /health` → returns `{"status": "ok"}`

## 2.3 Key Modules and Their Roles

### `model/transformer.py` — The Brain

This file implements Mistral 7B from scratch using PyTorch. It does not depend on HuggingFace at all — this is Mistral's own pure-PyTorch implementation. The architecture follows this hierarchy:

```
Transformer
├── tok_embeddings   (nn.Embedding: vocab_size → dim)
├── layers[0..31]    (32 × TransformerBlock)
│   ├── attention_norm  (RMSNorm)
│   ├── attention       (Attention)
│   │   ├── wq  (LoRALinear or nn.Linear)
│   │   ├── wk  (LoRALinear or nn.Linear)
│   │   ├── wv  (LoRALinear or nn.Linear)
│   │   └── wo  (LoRALinear or nn.Linear)
│   ├── ffn_norm        (RMSNorm)
│   └── feed_forward    (FeedForward)
│       ├── w1  (LoRALinear or nn.Linear)
│       ├── w2  (LoRALinear or nn.Linear)
│       └── w3  (LoRALinear or nn.Linear)
├── norm             (RMSNorm)
└── output           (nn.Linear: dim → vocab_size)
```

The `maybe_lora_layer()` function (line 23) is the key hook: when LoRA is enabled, it returns a `partial(LoRALinear, ...)` factory; when disabled, it returns `nn.Linear`. This means the transformer architecture itself is LoRA-aware — the decision to use LoRA is baked into every attention and feed-forward layer at construction time.

### `model/lora.py` — The Adapter

`LoRALinear` (lines 7–96) is the core LoRA implementation. Every instance replaces one standard `nn.Linear` layer and adds two small matrices alongside it. This is explained in detail in Part 3.

### `finetune/wrapped_model.py` — The Loader

This module bridges the model architecture and the training infrastructure. Its `load_model()` function (line 124):

1. Loads `params.json` to get architecture dimensions
2. Creates the Transformer on a "meta" device (no memory allocated — just shapes)
3. On rank 0, loads actual weights from `consolidated.00.pth` or `lora.safetensors`
4. Initializes LoRA parameters (A: Kaiming uniform, B: zeros)
5. Freezes all non-LoRA parameters (`requires_grad = False`)
6. Wraps everything in `FullyShardedDataParallel` (FSDP)

The FSDP wrap policy (`get_fsdp_policy`, line 33) is carefully designed for LoRA training: each `TransformerBlock` gets its own FSDP group, AND trainable (LoRA) parameters are separated from frozen parameters. This separation is required by PyTorch FSDP when mixing `requires_grad=True` and `requires_grad=False` parameters.

### `finetune/data/tokenize.py` — The Converter

This is the most intricate data-processing file. It converts raw JSONL conversation data into token sequences with boolean masks.

The mask is critical: during training, the model should only predict **assistant responses**, not the user's questions or system prompts. The mask is `True` where the model should compute loss (assistant tokens) and `False` everywhere else (user tokens, system tokens).

```python
# From tokenize_instruct() — lines 318, 323, 337, 340
curr_masks = [False] * len(curr_tokens)  # user/tool messages: no loss
curr_masks = [True] * len(curr_tokens)   # assistant messages: compute loss
```

### `finetune/loss.py` — The Signal

The entire training signal comes from 4 lines:

```python
def compute_loss_with_mask(logits, target, target_mask):
    mb_loss = F.cross_entropy(logits, target, reduction="none")
    mb_loss = torch.sum(mb_loss * target_mask) / torch.sum(target_mask)
    return mb_loss
```

Cross-entropy loss computes, for each position in the sequence, how surprised the model was by the actual next token. Multiplying by `target_mask` zeros out the loss at all non-assistant positions. Dividing by `sum(target_mask)` normalizes by the number of tokens the model actually had to predict.

## 2.4 Configuration: `configs/interview_lora.yaml`

The YAML config is the single source of truth for training hyperparameters. It maps directly to the `TrainArgs` dataclass in `finetune/args.py`. The key fields for this project:

```yaml
data:
  instruct_data: "../../agent/data/interview_train.jsonl"
  instruct:
    shuffle: true
    dynamic_chunk_fn_call: true

model_id_or_path: "model/mistral-7b_extended"
lora:
  rank: 16
  scaling: 16.0
  dropout: 0.05

seq_len: 2048
batch_size: 1
max_steps: 75
optim:
  lr: 1e-4
  weight_decay: 0.1
  pct_start: 0.05

save_adapters: true
run_dir: "runs/lora-interview-v1"
```

---

# Part 3: LoRA — Deep Dive

## 3.1 The Problem LoRA Solves

To understand why LoRA exists, you need to understand why fine-tuning a 7 billion parameter model the "normal" way is impractical.

Full fine-tuning means: take all 7 billion parameters, compute gradients with respect to your loss, and update every single one. The memory cost of this is staggering:
- Model weights in bfloat16: 7B × 2 bytes ≈ **14 GB**
- Gradients (same size as weights): **14 GB**
- Optimizer states (AdamW stores 2 momentum terms per parameter, in fp32): 7B × 4 × 2 bytes ≈ **56 GB**
- Activations during forward pass: **10–30 GB** depending on batch size

Total: **~100 GB of VRAM** for full fine-tuning. A single consumer GPU (like the RTX 5080 used here, with 16 GB VRAM) cannot hold even the weights alone in fp32.

LoRA solves this by making a key observation: **the weight updates needed for fine-tuning have low intrinsic rank**.

## 3.2 The Mathematics of LoRA

Consider a pre-trained weight matrix `W` of shape `(d_out, d_in)`. During fine-tuning, `W` would normally be updated to `W + ΔW`, where `ΔW` is the accumulated gradient update.

LoRA's hypothesis: `ΔW` can be approximated as a product of two smaller matrices:

```
ΔW ≈ B × A

where:
  A has shape (r, d_in)    — the "down" projection
  B has shape (d_out, r)   — the "up" projection
  r << min(d_in, d_out)    — the rank (a small integer, like 16)
```

The forward pass becomes:
```
output = W·x + (B·A·x) * scaling
```

Here:
- `W·x` is the original frozen weight computation
- `B·A·x` is the LoRA correction
- `scaling` (also called alpha/rank in some implementations) controls how much influence the LoRA update has

In code, this is exactly `LoRALinear.forward()` (line 89–91 of `model/lora.py`):

```python
def forward(self, x: torch.Tensor):
    lora = self.lora_B(self.lora_A(self.dropout(x)))
    return self.frozen_W(x) + lora * self.scaling
```

`self.lora_A` is a `(rank, in_features)` linear layer, `self.lora_B` is a `(out_features, rank)` linear layer, and `self.frozen_W` is the original pre-trained weight (kept frozen throughout training).

## 3.3 Why Low Rank Works — The Intuition

Imagine you have a matrix representing "everything the model knows about grammar." When you fine-tune on interview questions, you are not trying to change everything about grammar — you are making a small, targeted correction: "also know these specific interview question formats."

The change needed (`ΔW`) is not random — it has structure. Structured changes have low rank. A rank-16 approximation of a 4096×4096 matrix captures the most important directions of change without needing to store 16 million numbers — you only need to store `4096×16 + 16×4096 = 131,072` numbers per layer. That is a 125× compression.

## 3.4 Parameter Efficiency: The Numbers

From the training log you actually saw:

```
41,943,040 out of 7,289,966,592 parameters are finetuned (0.58%).
```

This means only 42 million parameters were trained, out of 7.3 billion. The 42 million come from the LoRA A and B matrices added to the attention and feed-forward layers across all 32 transformer blocks.

Let's verify this manually. For each TransformerBlock, LoRA is applied to:
- `wq`: (4096→4096) → A: (16×4096) + B: (4096×16) = 131,072 params
- `wk`: (4096→1024, because n_kv_heads=8) → A: (16×4096) + B: (1024×16) = 81,920 params
- `wv`: (4096→1024) → same as wk = 81,920 params
- `wo`: (4096→4096) → same as wq = 131,072 params
- `w1`: (4096→14336) → A: (16×4096) + B: (14336×16) = 294,912 params
- `w2`: (14336→4096) → A: (16×14336) + B: (4096×16) = 294,912 params
- `w3`: (4096→14336) → same as w1 = 294,912 params

Per block: 131,072 + 81,920 + 81,920 + 131,072 + 294,912 + 294,912 + 294,912 ≈ 1,310,720 params

32 blocks × 1,310,720 ≈ 41,943,040 — which exactly matches the training output.

## 3.5 Initialization: Why A Is Kaiming, B Is Zero

This is a crucial detail. LoRA initializes the matrices so that `B × A = 0` at the start of training. This means the LoRA correction starts at zero — the model behaves exactly like the pre-trained model at step 0, and corrections grow from there.

From `finetune/wrapped_model.py` lines 91–94:
```python
if m_name.split(".")[-1] == "lora_A":
    torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
elif m_name.split(".")[-1] == "lora_B":
    torch.nn.init.zeros_(param)
```

`lora_A` is initialized with Kaiming uniform (a standard good initialization that prevents gradients from vanishing or exploding). `lora_B` is initialized to all zeros. Since `ΔW = B × A`, and `B = 0`, the initial correction is zero regardless of A.

If both were randomly initialized, the model would start in a chaotic state and need many steps just to recover to baseline behavior before learning anything useful.

## 3.6 The Rank Hyperparameter

`rank` (called `r` in the original paper) controls the dimensionality of the low-rank bottleneck. In this project, `rank=16` is used (set in `configs/interview_lora.yaml` and `model/args.py`).

Higher rank → more expressive updates → more parameters to train → more VRAM → potentially overfits on small datasets.

Lower rank → fewer parameters → more efficient → potentially underfits.

The standard guidance (from the LoRA paper) is: rank 4–16 for most tasks, rank 64 for complex tasks. The reference config in `example/7B.yaml` uses rank 64 for a full 7B training run. We used rank 16 because:
- Our dataset is small (~200 samples)
- High rank with small data risks overfitting
- 16 is a good balance of expressiveness vs. regularization

## 3.7 The Scaling Hyperparameter

`scaling` (α/r in the paper) is the multiplier applied to the LoRA correction in the forward pass:

```python
return self.frozen_W(x) + lora * self.scaling
```

In this project, `scaling=16.0` — equal to the rank. This is a common heuristic: setting `scaling = rank` means the effective learning rate of the LoRA parameters is independent of the rank. If you double the rank, you would halve the scaling to compensate.

The merge step in `utils/merge_lora.py` uses `--scaling 16.0` to permanently absorb the LoRA correction into the base weights:

```python
weight = lora_B_weight.mm(lora_A_weight) * scaling
weight += model_checkpoint[weight_name]
```

## 3.8 Target Modules: Which Layers Get LoRA?

In this implementation, ALL linear layers in both the attention mechanism and the feed-forward network get LoRA adapters. This is controlled by `maybe_lora_layer()` in `model/transformer.py`:

```python
# In Attention.__init__():
MaybeLora = maybe_lora_layer(args)
self.wq = MaybeLora(args.dim, args.n_heads * args.head_dim, bias=False)
self.wk = MaybeLora(args.dim, args.n_kv_heads * args.head_dim, bias=False)
self.wv = MaybeLora(args.dim, args.n_kv_heads * args.head_dim, bias=False)
self.wo = MaybeLora(args.n_heads * args.head_dim, args.dim, bias=False)

# In FeedForward.__init__():
self.w1 = MaybeLora(args.dim, args.hidden_dim, bias=False)
self.w2 = MaybeLora(args.hidden_dim, args.dim, bias=False)
self.w3 = MaybeLora(args.dim, args.hidden_dim, bias=False)
```

This is more aggressive than the original LoRA paper, which suggested targeting only `wq` and `wv`. More recent work (like QLoRA) has found that adapting all linear layers generally improves results at modest extra cost.

The `norm` layers (RMSNorm) are NOT adapted — they are not linear transformations in the same sense and adapting them typically hurts stability.

The `tok_embeddings` and `output` layers are also NOT adapted here. They are tied to the tokenizer vocabulary and changing them randomly would corrupt token representations.

## 3.9 Dropout in LoRA

`dropout=0.05` is applied to the input `x` before the LoRA path (in `LoRALinear.forward()`):

```python
lora = self.lora_B(self.lora_A(self.dropout(x)))
```

Note: dropout is only active during training (`model.train()` mode). During inference (`model.eval()`), it is a no-op. The purpose is to prevent the LoRA weights from memorizing specific training examples — dropout randomly zeroes 5% of activations, forcing the network to be robust.

## 3.10 Checkpoint Saving: LoRA Only vs. Full Model

The `Checkpointer` in `finetune/checkpointing.py` supports two modes, controlled by `save_adapters: True` in the config:

**LoRA-only mode** (`save_adapters=True`): Saves only the `lora_A` and `lora_B` matrices for all LoRA layers, as `lora.safetensors`. This file is tiny — ~80 MB for rank-16 across all 32 layers. The base model (14 GB) is not re-saved.

**Full model mode** (`save_adapters=False`): Merges LoRA weights into base weights in-place and saves the full 14 GB model. Requires significant CPU RAM (enough to hold two copies of the model during merge).

The `Checkpointer.get_lora_states()` method (line 91–92) filters state dict keys to extract only LoRA parameters:
```python
return {k: v for k, v in state_dict.items() if "lora" in k}
```

After training, `utils/merge_lora.py` is used to produce the merged model for inference — loading the 14 GB base + the 80 MB LoRA adapter and computing `W_merged = W_frozen + B × A × scaling` for every adapted layer.

## 3.11 Mixed Precision Training

Training in pure bfloat16 would lose precision during optimizer updates (gradients and momentum terms need fp32 accuracy). The `finetune/mixed_precision.py` module implements a custom mixed precision scheme:

- **Forward/backward pass**: bfloat16 (fast, low memory)
- **Optimizer step**: fp32 (precise weight updates)

The mechanism: each trainable parameter `p` has a shadow fp32 copy stored in `p._mp_param`. Before `optimizer.step()`, `upcast_mixed_precision()` swaps `p.data` to point to the fp32 shadow. After the step, `downcast_mixed_precision()` copies the updated fp32 values back to bfloat16 and restores the original pointer.

```python
# Simplified from mixed_precision.py
def upcast_mixed_precision(params, optim_dtype):
    for p in params:
        if p.requires_grad and p.grad is not None:
            p._temp = p.data          # save bfloat16 tensor reference
            p.data = p._mp_param      # switch to fp32 for optimizer
            p.grad = p.grad.to(fp32)  # upcast gradient too

def downcast_mixed_precision(params, param_dtype):
    for p in params:
        if p.requires_grad and p.grad is not None:
            p._temp.copy_(p.data)     # copy fp32 → bfloat16
            p.data = p._temp          # restore bfloat16 reference
```

This happens in the training loop in `train.py` at lines 270 and 279:
```python
upcast_mixed_precision(model.parameters(), optim_dtype=optim_dtype)
model.clip_grad_norm_(max_norm=args.max_norm)
optimizer.step()
downcast_mixed_precision(model.parameters(), param_dtype=param_dtype)
```

---

# Part 4: Decisions and Trade-offs — Why This and Not That?

## 4.1 Base Model: Mistral 7B

**Decision**: Use Mistral 7B as the base model.

**Alternatives considered**:
- **LLaMA 3 8B**: Similar size, similar capability. The main difference is licensing — Mistral uses Apache 2.0 (fully permissive), LLaMA 3 has a custom Meta license with commercial restrictions above certain thresholds.
- **Mistral 7B Instruct**: Already instruction-tuned. But since we are doing our own instruction fine-tuning with domain-specific data, starting from the base model gives us more control.
- **GPT-4 via API**: Vastly more capable but expensive per inference call, no control over model weights (cannot fine-tune natively), latency depends on external service. For a local interview agent, local weights are essential.
- **Phi-3 Mini (3.8B)**: Smaller, faster, lower VRAM. But Mistral 7B's coding ability is noticeably stronger, which matters for an agent evaluating code solutions.

**Why Mistral 7B**:
1. Apache 2.0 license — no commercial restrictions
2. Strong coding benchmark performance for its size
3. Native tool-calling support via `mistral_common` library
4. Mistral provides the exact fine-tuning framework we are using
5. 16 GB VRAM (RTX 5080) fits the model during training with LoRA

**Trade-offs**: 7B parameters is on the smaller side for reasoning tasks. A 70B or 405B model would give much better feedback quality but would require A100/H100 clusters to train and serve.

## 4.2 Fine-Tuning Method: LoRA vs. Alternatives

**Decision**: Use LoRA with rank 16, adapting all linear layers.

**Alternative 1 — Full Fine-Tuning**:
- Pros: Maximum expressiveness, every parameter updated
- Cons: Requires ~100 GB VRAM (impossible on consumer hardware), very slow, risks catastrophic forgetting of general knowledge
- Verdict: Ruled out by hardware constraints

**Alternative 2 — QLoRA (Quantized LoRA)**:
- Quantize base model to 4-bit NF4, then train LoRA adapters on top
- Pros: Fits in 10 GB VRAM, fast to train
- Cons: Quantization noise affects gradient quality; slightly worse results than bfloat16 LoRA
- Verdict: The Mistral native framework uses bfloat16 LoRA, not QLoRA. QLoRA is used at *inference* time (via bitsandbytes in `model.py`) but not during training.

**Alternative 3 — Prompt Tuning / Prefix Tuning**:
- Only trains a small set of "soft prompt" tokens prepended to the input
- Pros: Extremely parameter-efficient (only ~thousands of parameters)
- Cons: Much weaker than LoRA for behavior change; cannot adapt the model's internal representations
- Verdict: Too weak for shaping interview behavior

**Alternative 4 — Adapter Tuning (Houlsby adapters)**:
- Inserts small bottleneck modules between layers
- Pros: Similar efficiency to LoRA
- Cons: Adds latency at inference time (extra forward passes); LoRA has zero inference overhead because adapters are merged
- Verdict: LoRA is strictly better here because merged LoRA has no inference cost

**Why LoRA wins**: It offers the best balance of parameter efficiency, hardware feasibility, and final model quality. The merge step (`utils/merge_lora.py`) eliminates any inference latency overhead. The 0.58% of parameters trained is sufficient because the task is behavioral refinement (answer in interview style) not capability addition (learn new knowledge).

## 4.3 Training Framework: Mistral Native vs. HuggingFace PEFT

**Decision**: Train with Mistral's own native framework; serve with HuggingFace transformers.

**The native framework** (`Finetune/mistral-lora-single-gpu/`) is Mistral's official fine-tuning code. It implements the transformer from scratch in PyTorch, handles LoRA, FSDP, and the custom `mistral_common` tokenization format. It does not depend on HuggingFace at all during training.

**HuggingFace PEFT** (`peft` library) is the mainstream LoRA implementation. It wraps any HuggingFace model and injects LoRA layers. It would have been simpler to set up but:
- The Mistral native tokenizer (`mistral_common`, with SentencePiece) handles tool-calling and instruct formatting better than HuggingFace's tokenizer for Mistral models
- The native framework's data pipeline (`tokenize.py`) correctly handles loss masking for multi-turn conversations — PEFT's default does not

**The bridge**: After training, `utils/merge_lora.py` produces a merged weight file (a standard PyTorch state dict). At inference time, `agent/inference/model.py` loads this with `AutoModelForCausalLM.from_pretrained()` and 4-bit quantization via bitsandbytes. This gives us the best of both worlds: native training quality, HuggingFace ecosystem for serving.

**Trade-off**: This split creates a format mismatch problem. The native framework saves weights with Mistral key names (e.g., `layers.0.attention.wq.weight`), while HuggingFace Mistral expects different names (e.g., `model.layers.0.self_attn.q_proj.weight`). The merge step produces a file that, for now, requires a custom loader rather than plain `from_pretrained`. This is the main unresolved complexity in the architecture.

## 4.4 Data Pipeline: JSONL with Loss Masking

**Decision**: Store training data as JSONL files with `messages` format; apply per-token loss masking to train only on assistant responses.

The data format (established by `finetune/data/tokenize.py`) is:
```json
{
  "messages": [
    {"role": "system",    "content": "You are a technical interviewer..."},
    {"role": "user",      "content": "Give me a medium arrays question..."},
    {"role": "assistant", "content": "Question: Two Sum..."}
  ]
}
```

**Why per-token masking matters**: Without masking, the model would be penalized for every token in the user's prompt — "Give me a medium arrays question" — even though the model should not be learning to predict the user's words. The mask set `[False, False, ..., True, True, ...]` zeros out loss on user/system tokens and computes loss only on assistant tokens.

This is implemented in `tokenize_instruct()` in `finetune/data/tokenize.py`:
- User messages → `curr_masks = [False] * len(curr_tokens)` (line 318)
- Tool messages → `curr_masks = [False] * len(curr_tokens)` (line 323)
- Assistant messages → `curr_masks = [True] * len(curr_tokens)` (line 337)

**Alternative**: Some frameworks train on all tokens (no masking). This is simpler but makes the model learn to predict user prompts too, wasting compute and degrading assistant quality. Masked training is best practice for instruction fine-tuning.

## 4.5 Dataset Generation: Claude API with Delimiter Format

**Decision**: Generate training data using Claude `claude-sonnet-4-6` with a delimiter-based output format, not JSON.

The key insight is in `generate_dataset.py`'s `GENERATION_PROMPT_TEMPLATE`:

```
Output the three sections below using EXACTLY these delimiters.

<<<QUESTION>>>
Full problem statement...
<<<FOLLOW_UP>>>
One follow-up question...
<<<EVAL>>>
Bullet list...
<<<END>>>
```

**Why not JSON output?** Claude was originally asked to produce JSON with keys like `"question"`, `"follow_up"`, `"evaluation_criteria"`. This failed because:
1. Code examples inside the interview question contain characters that break JSON (backticks, quotes, nested braces)
2. When `max_tokens` was too low (1024), the JSON was truncated mid-string, producing unparseable output
3. Parsing failures were silent — the except clause caught them and returned `None`

**The delimiter approach** (`_extract_section()` at line 80–86) is robust: it just calls `text.find(start_tag)` and `text.find(end_tag)`. Even if the content contains quotes, braces, or newlines, the delimiters are unique enough to not appear in the content.

**`max_tokens=4096`**: After changing to delimiters, the `max_tokens` parameter was raised to 4096 (from 1024) to ensure the full response could be generated. At `claude-sonnet-4-6`'s output token price, 4096 tokens per call is reasonable; 45 combos × 8 samples × 4096 tokens ≈ 1.5M output tokens ≈ ~$5 at standard pricing.

## 4.6 Sequence Packing

**Decision**: Pack multiple short conversations into a single 2048-token sequence.

A naive approach would make each conversation its own batch item. But conversations are variable length — some are 200 tokens, some are 800 tokens. With a 2048-token sequence length, naïve batching would waste most of each batch with padding zeros.

The `sequence_iterator()` function in `finetune/data/dataset.py` (line 183) solves this by packing multiple conversations end-to-end into a single 2048-token sequence:

```python
while cur_pos < len(x):
    size = len(x[cur_pos : cur_pos + n_missing])
    x_buffer.extend(x[cur_pos : cur_pos + n_missing])
    ...
    if n_missing == 0:
        yield SequenceMaskAndSizes(x=x_buffer, y=y_buffer, mask=mask_buffer, sizes=sizes)
```

`sizes` tracks where each conversation starts and ends within the packed sequence. This is essential for the attention computation — Mistral's attention should not let conversation A attend to conversation B's tokens.

**Trade-off**: This requires knowing the boundaries, which is why `batch.sizes` is passed through to `model.forward()` in `train.py` (line 248). The loss mask prevents cross-conversation contamination.

## 4.7 RAG for Personalization: ChromaDB + Sentence-Transformers

**Decision**: Use ChromaDB with `all-MiniLM-L6-v2` embeddings for retrieval-augmented personalization.

**Why RAG instead of just longer context?** The alternative would be to stuff the entire history of a candidate's past mistakes into the system prompt. But past sessions may contain thousands of tokens — more than the model's context window allows, and irrelevant to the current question.

RAG solves this by retrieving only the **most semantically relevant** past mistakes. If the candidate is currently failing a tree traversal question, the system retrieves past tree-related failures, not past array failures.

**Why `all-MiniLM-L6-v2`?** This is a 22M parameter sentence embedding model that maps any text to a 384-dimensional vector. It is:
- Fast (CPU inference in milliseconds)
- Accurate enough for semantic similarity retrieval
- Small (80 MB download)
- Widely used and well-tested

Larger embedding models (e.g., `text-embedding-3-large`) would give marginally better retrieval accuracy but would add latency and memory overhead during inference — not worth it for this use case.

**Why filter out `syntax` errors?** (in `vector_store.py` line 32 and the `where` clause at line 114)

Syntax errors (`SyntaxError`, `IndentationError`) are surface-level formatting mistakes that are not informative for personalized feedback. Knowing that a candidate had a syntax error three sessions ago does not help the model give better feedback on their current algorithmic thinking. Logic errors, complexity errors, edge case failures — these reveal actual misconceptions that the model can reference.

## 4.8 Rolling Context Buffer: Summarization vs. Truncation

**Decision**: When context exceeds 3,000 tokens, summarize old turns using the model itself rather than simply dropping them.

**Alternative**: Simple truncation — delete the oldest turns when over budget. Simple, no extra inference cost.

**Why summarization**: A truncated history loses information. If the candidate struggled with recursion in turn 2, and we delete turn 2 when we hit the context limit, the model loses that context entirely. Summarization compresses the information: "Candidate initially struggled with recursion in the tree traversal problem" is ~12 tokens instead of the full 400-token exchange.

**The mechanism** (`buffer.py`, lines 105–111):
```python
old_turns = self._history[:-preserve_count]   # everything except last Q&A
summary_text = self._generate_summary(old_turns)
summary_turn = {"role": "system", "content": _SUMMARY_PREFIX + summary_text}
self._history = [summary_turn] + recent_turns
```

The model is called recursively (generate a summary of past turns) using the same `InterviewModel.summarize()` method, which uses `temperature=0.3` (more deterministic/factual than normal generation).

**Trade-off**: The summarization call adds ~200ms latency to occasional turns. The lazy import (`from agent.inference.model import get_model`) means this does not create a circular import, but it does mean the model must be initialized before the buffer can summarize.

## 4.9 Docker Sandbox: Security Model

**Decision**: Run candidate code in a Docker container with strict resource limits, no network, and module blocking.

**Why Docker and not Python subprocess?**

Python's `subprocess` module would run code in the host process's environment, giving the candidate's code access to:
- The filesystem (could read API keys, model weights, configs)
- The network (could exfiltrate data or make requests)
- System resources (could fork-bomb the server)

Docker provides:
- **Filesystem isolation**: Only `/sandbox/solution.py` is mounted (read-only)
- **Network isolation**: `network_mode="none"` means no outbound connections
- **Memory cap**: `mem_limit="128m"` — a memory bomb loop gets killed at 128 MB
- **CPU cap**: `cpu_quota=50_000` — maximum 50% of one CPU core
- **Time cap**: Container is forcibly killed after 5 seconds

The **security preamble** in `sandbox.py` (lines 38–57) adds a software-level layer on top:

```python
_BLOCKED = ["os", "subprocess", "socket", "shutil", "pathlib", ...]
for _m in _BLOCKED:
    _sys.modules[_m] = None  # Makes import of these modules return None

_builtins.open = _safe_open  # Overrides open() to raise PermissionError
```

This blocks the most obvious escape routes: importing `os` to access the filesystem, importing `socket` to make network calls, etc. Note that this is defense-in-depth — Docker's isolation is the primary protection; the preamble just catches naive escape attempts.

**`extract_assertions()` (sandbox.py, line 60)**: This function parses the model's response for `assert` statements. The model is prompted (via `INTERVIEW_SYSTEM_PROMPT`) to always output assertions in a ```python code block when evaluating code. The regex `r"```(?:python)?\s*(.*?)```"` extracts the fenced block, then individual `assert` lines are pulled from it. If no fenced block is found, bare `assert` lines anywhere in the response are collected as a fallback.

**Why assert statements and not unit tests?** Assert statements are simpler for the model to generate reliably. A full `unittest` framework would require the model to output class definitions, method names, and setUp/tearDown boilerplate. `assert solution([1,2,3]) == 6` is much easier for the model to produce correctly.

## 4.10 FastAPI + WebSocket: Why Stateful Connections

**Decision**: Use WebSocket for the live interview loop, not HTTP polling.

**HTTP polling alternative**: The client sends a POST request for each message, the server processes and responds. Simple, stateless, scales easily.

**Why WebSocket wins here**:
1. The interview is a **stateful session** — the server needs to remember which candidate is in session, what question they are on, their conversation history, and their candidate ID for RAG. WebSocket connections naturally carry this state as long as they are open.
2. **Streaming responses**: WebSocket allows the server to push partial responses as they are generated. (This implementation sends the complete response at once, but the architecture supports streaming.)
3. **No polling overhead**: HTTP polling wastes round-trips checking for responses that are not ready yet.

Sessions are stored in `_sessions: Dict[str, Dict[str, Any]]` (line 42), keyed by UUID. For production, this would be replaced with Redis for multi-process safety.

## 4.11 Prompt Engineering: System Prompt Design

The `INTERVIEW_SYSTEM_PROMPT` in `templates.py` embeds several deliberate choices:

**Rule 2 — Mandatory assertions**: "When evaluating candidate code, you MUST produce Python assertions in a ```python code block". This is reinforced by the `_ASSERTION_FEW_SHOT` example immediately following the system prompt, which shows the exact format. Without this hard requirement, the model often defaults to natural language evaluation ("your solution looks correct") which cannot be verified by the sandbox.

**RAG injection**: The `{retrieved_mistakes}` slot is filled by `_format_mistakes()`, which takes the raw ChromaDB documents and formats them as a numbered list with 400-character truncation. This injection happens at the system prompt level — the highest-level context — so the model treats past mistakes as established facts about the candidate.

**Few-shot example**: `_ASSERTION_FEW_SHOT` includes a complete example of the Two Sum problem with the assertion format. This is a "one-shot" demonstration that anchors the model's output format. Without this example, even a well-instruction-tuned model may produce different assertion formats from one response to the next.

---

# Part 5: Step-by-Step Walkthrough — What Was Done and How to Reproduce It

## Step 1: Environment Setup

### Training Environment (WSL2 + Python 3.12)

The training environment runs inside WSL2 (Windows Subsystem for Linux 2) because the NCCL backend for GPU communication is only available on Linux. Windows does not support NCCL.

```bash
# Create a virtual environment in WSL
python3 -m venv ~/torch_env
source ~/torch_env/bin/activate

# Install PyTorch with CUDA 12.8 support (for RTX 5080 / sm_120)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Install Mistral training dependencies (skip version-pinned packages)
pip install fire simple-parsing pyyaml safetensors tensorboard tqdm
pip install "mistral-common[sentencepiece]"
```

**Why CUDA 12.8?** The RTX 5080 uses the sm_120 (Ada Lovelace) compute capability. Earlier CUDA versions did not include the sm_120 kernels; CUDA 12.8 does.

**Why not just `pip install -r requirements.txt`?** The repository's `requirements.txt` pins specific versions of `torch==2.2`, `xformers==0.0.24`, and `triton==2.2` that are not available for Python 3.12 or CUDA 12.8. Installing individual packages without version constraints lets pip resolve a compatible set.

### Agent Environment (Windows)

The agent server runs on Windows (not WSL) because Docker Desktop integrates better with the Windows host filesystem for volume mounts.

```bash
# Create agent environment
conda create -n interview_agent python=3.10
conda activate interview_agent

# Install agent dependencies
pip install -r agent/requirements.txt
```

**`agent/requirements.txt`** includes:
- `torch` — for inference
- `transformers>=4.40.0` — HuggingFace model loading
- `accelerate>=0.29.0` — device_map="auto" support
- `bitsandbytes>=0.43.0` — 4-bit NF4 quantization
- `chromadb>=0.5.0` — vector database
- `sentence-transformers>=2.7.0` — text embeddings
- `fastapi>=0.111.0` — API server
- `uvicorn[standard]>=0.29.0` — ASGI server
- `websockets>=12.0` — WebSocket support
- `docker>=7.0.0` — Docker SDK
- `anthropic>=0.28.0` — Claude API for data generation
- `python-dotenv>=1.0.0` — `.env` file loading
- `pydantic>=2.0.0` — request/response validation

## Step 2: Base Model Preparation

The base Mistral 7B model must be extended from vocabulary size 32,000 to 32,768 before training. The training framework (`wrapped_model.py`, line 132–138) checks for this and refuses to train on a 32,000-vocab model:

```python
if model_args.vocab_size == 32000:
    raise ValueError(
        "Fine-tuning is not supported for older model versions with vocab_size 32000..."
    )
```

The extension script (`utils/extend_model_vocab.py`) pads the embedding matrix with zeros to reach 32,768. This is done once and the result is saved as `model/mistral-7b_extended/`.

## Step 3: Dataset Generation

```bash
cd agent/data
export ANTHROPIC_API_KEY=sk-ant-...
python generate_dataset.py \
    --output interview_train.jsonl \
    --samples_per_combo 8 \
    --delay 0.5
```

This runs `generate_one()` for each of the 45 (topic, difficulty, level) combinations, 8 times each, for a target of 360 samples. The `--delay 0.5` adds 0.5 seconds between calls to avoid rate limiting.

**What the output looks like** (one line of `interview_train.jsonl`):
```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a technical interviewer conducting a structured coding interview..."
    },
    {
      "role": "user",
      "content": "I'm ready for my interview. Please give me a medium arrays problem suitable for a mid-level software engineering candidate."
    },
    {
      "role": "assistant",
      "content": "**Question:**\nGiven an array of integers `nums` and an integer `k`, return the maximum sum of any contiguous subarray of length exactly `k`...\n\n**Follow-up (once you have a solution):**\nCan you solve this in a single pass?...\n\n**Evaluation criteria:**\n- Sliding window O(n) expected...\n- Edge case: k > len(nums)..."
    }
  ]
}
```

**Validate before training**:
```bash
python utils/validate_data.py \
    --train_yaml configs/interview_lora.yaml
```

This runs `build_instruct_sample()` and `tokenize()` on every line of the JSONL, reporting any format errors.

## Step 4: Training

```bash
cd Finetune/mistral-lora-single-gpu
rm -rf runs/lora-interview-v1  # Clear if re-running
torchrun --standalone --nproc-per-node=1 train.py --config=configs/interview_lora.yaml
```

**What happens during training**:

1. `torchrun` sets `LOCAL_RANK=0`, `WORLD_SIZE=1`, `RANK=0`
2. `train.py` loads `TrainArgs` from the YAML config
3. The NCCL process group is initialized (for distributed infrastructure, even single-GPU)
4. `mistral-7b_extended/params.json` is read to get architecture dimensions
5. `MistralTokenizer.v3()` is loaded — this tokenizer handles the instruct format
6. `interview_train.jsonl` is loaded, tokenized (all at once, held in RAM), and shuffled
7. The Transformer model is loaded from `consolidated.00.pth` into CPU RAM
8. LoRA layers are initialized (A: Kaiming, B: zeros)
9. Non-LoRA parameters are frozen
10. FSDP wraps the model (with NO_SHARD for single GPU, as noted in training output)
11. AdamW optimizer and OneCycleLR scheduler are created
12. Training loop runs for 75 steps
13. Final checkpoint saves `lora.safetensors` to `runs/lora-interview-v1/checkpoints/checkpoint_000075/consolidated/`

**What to watch**:
- `loss: 15.064` at step 1 is normal — the model starts completely untrained on interview data
- `loss: 3.78` at step 75 means the model learned significantly
- `words_per_second: ~650` on RTX 5080 is expected throughput
- `peak_alloc_mem: 15.7 GB` — very close to the 16 GB VRAM limit; training succeeds because FSDP manages activation memory carefully

## Step 5: Merging LoRA Adapters

After training, the LoRA adapters must be merged into the base model for inference:

```bash
# In a fresh venv with just: pip install torch safetensors numpy tqdm packaging
python utils/merge_lora.py \
    --initial_model_ckpt model/mistral-7b_extended/consolidated.00.pth \
    --lora_ckpt runs/lora-interview-v1/checkpoints/checkpoint_000075/consolidated/lora.safetensors \
    --dump_ckpt ../../agent/model/merged_interview/model.safetensors \
    --scaling 16.0
```

**Memory note**: This step is the most memory-intensive operation in the entire project. Loading the 14 GB `.pth` file and computing the merge requires careful memory management. The `mmap=True` flag in `torch.load()` (patched into `merge_lora.py`) memory-maps the file instead of loading it fully into RAM. The output is saved with `torch.save()` rather than `safetensors.torch.save_file()` to avoid the issue where safetensors buffers all tensors as raw bytes before writing (doubling peak memory).

**What the merge does** for each LoRA layer:
```python
# From merge_lora.py, merge_checkpoints():
lora_A_weight = lora_checkpoint[key].to("cuda")
lora_B_weight = lora_checkpoint[key.replace("lora_A", "lora_B")].to("cuda")

weight = lora_B_weight.mm(lora_A_weight) * scaling   # B × A × α
weight += model_checkpoint[weight_name].to("cuda")    # W + ΔW
model_checkpoint[weight_name] = weight.to("cpu")
```

**After merge**, copy over model metadata:
```bash
cp model/mistral-7b_extended/params.json ../../agent/model/merged_interview/
cp model/mistral-7b_extended/tokenizer.model.v3 ../../agent/model/merged_interview/
```

## Step 6: Starting the Agent Server

```bash
cd C:\Projects\inteli_prep
uvicorn agent.server.api:app --host 0.0.0.0 --port 8000
```

On startup, the following happens:
1. `_startup()` is called
2. `get_model()` loads the merged model with 4-bit NF4 quantization via bitsandbytes (~4 GB VRAM)
3. `SecureCodeExecutor()` initializes and pings Docker Desktop
4. `generate_question` tool is registered

**Verifying startup**:
```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

## Step 7: Running an Interview Session

**Start a session**:
```bash
curl -X POST http://localhost:8000/start_interview \
  -H "Content-Type: application/json" \
  -d '{
    "candidate_name": "Alice",
    "skill_level": "mid",
    "topics": ["arrays", "trees", "dynamic_programming"],
    "email": "alice@example.com"
  }'
```

Response:
```json
{
  "session_id": "f3a2b1c4-...",
  "first_question": "**Problem:**\nGiven an array of integers..."
}
```

**Connect via WebSocket** (Python example):
```python
import asyncio
import websockets
import json

async def interview():
    async with websockets.connect("ws://localhost:8000/ws/f3a2b1c4-...") as ws:
        # Send code solution
        await ws.send("def max_subarray(nums):\n    return max(sum(nums[i:j]) for i in range(len(nums)) for j in range(i+1, len(nums)+1))")

        # Receive feedback
        response = json.loads(await ws.recv())
        print(response["feedback"])
        print(response["execution_result"])

asyncio.run(interview())
```

**What happens per turn** (numbers reference `api.py` line numbers):
1. **Line 138**: Receive candidate text via WebSocket
2. **Line 152**: `_memory.retrieve_similar_mistakes()` — query ChromaDB for past mistakes
3. **Lines 159–165**: `build_prompt()` — assemble system prompt + RAG context + conversation history
4. **Line 168**: `_model.generate()` — fine-tuned model generates feedback (512 max new tokens)
5. **Line 171**: `extract_assertions()` — parse `assert` statements from model response
6. **Lines 174–177**: `_executor.execute()` — run candidate code + assertions in Docker
7. **Lines 183–189**: Store failure in ChromaDB for future RAG retrieval
8. **Line 192**: `format_feedback()` — prepend/append execution result to model response
9. **Line 195**: Add assistant turn to rolling buffer
10. **Lines 198–210**: Optionally advance to next topic if candidate passed
11. **Lines 213–217**: Send `{feedback, execution_result, turn}` via WebSocket

## Step 8: Testing Individual Components

**Test the sandbox**:
```python
from agent.tools.sandbox import SecureCodeExecutor
ex = SecureCodeExecutor()
result = ex.execute(
    code="def solution(x): return x + 1",
    test_cases=["assert solution(1) == 2", "assert solution(0) == 1"]
)
print(result)  # {"exit_code": 0, "output": "", "passed": True, "error": ""}
```

**Test the RAG**:
```python
from agent.rag.vector_store import InterviewMemory
mem = InterviewMemory()
mem.store_interaction("Two Sum", "def f(a,b): return a+b", "incorrect approach", "logic")
results = mem.retrieve_similar_mistakes("Two Sum", "def sol(nums): return nums[0]")
print(results)  # Should return the stored interaction
```

**Test the buffer**:
```python
from agent.memory.buffer import RollingConversationBuffer
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
buf = RollingConversationBuffer(tokenizer, max_tokens=100)  # small for testing
for i in range(20):
    buf.add_turn("user", f"Question {i}: " + "x" * 100)
    buf.add_turn("assistant", f"Answer {i}: " + "x" * 100)
print(buf.token_count())  # Should be <= 100
```

---

# Part 6: Glossary

**Adapter**: A small set of trainable parameters inserted into or alongside a pre-trained model. Adapters modify behavior without changing the original weights. LoRA adapters are the type used in this project.

**AdamW**: "Adam with Weight Decay" — an optimizer that adapts learning rates per parameter (Adam) while also applying L2 regularization (weight decay). Used in `train.py` with `lr=1e-4`, `weight_decay=0.1`, and `betas=(0.9, 0.95)`. The 0.95 beta2 (vs standard 0.999) helps the optimizer respond more quickly to gradient changes, important for short training runs.

**Attention**: The mechanism at the heart of transformer models. Each token "attends to" (looks at) every other token and computes a weighted average of their information. Attention weights are learned — the model learns which tokens are relevant to which. See `model/transformer.py` Attention class.

**bfloat16**: A 16-bit floating point format that uses 8 bits for the exponent (same as fp32) and 7 bits for the mantissa (fewer than fp32's 23). This means bfloat16 covers the same value range as fp32 but with less precision. For deep learning, the range matters more than the precision — bfloat16 avoids overflow/underflow while using half the memory of fp32.

**ChromaDB**: An open-source vector database that stores text documents as numerical embeddings and supports similarity search. Used in `rag/vector_store.py` to store and retrieve interview mistake history. Data is stored in `agent/rag/db/`.

**Cross-entropy loss**: The standard loss function for language models. For each token position, it measures the negative log-probability the model assigned to the correct next token. If the model was very confident and correct, loss is near 0. If the model was confident but wrong, loss is very high. The loss in `finetune/loss.py` is masked — only assistant tokens contribute.

**CUDA**: Compute Unified Device Architecture. NVIDIA's parallel computing platform and API for GPU programming. PyTorch uses CUDA to run computations on NVIDIA GPUs. Without CUDA, training runs on CPU — 100–1000× slower.

**Dropout**: A regularization technique that randomly zeros out a fraction of neural network activations during training (fraction = dropout rate). Forces the network to be robust — no single activation can be relied upon. In `LoRALinear`, `dropout=0.05` means 5% of LoRA input activations are zeroed. Dropout is disabled during inference (`model.eval()` mode).

**Embedding**: A numerical vector representation of a discrete token. The `tok_embeddings` matrix in the Transformer converts each integer token ID into a 4096-dimensional vector. The model learns to place semantically similar tokens near each other in this vector space.

**FastAPI**: A Python web framework for building REST APIs and WebSocket servers. Used in `agent/server/api.py`. FastAPI uses Python type hints and Pydantic models to automatically validate request/response formats and generate OpenAPI documentation.

**Feed-forward network (FFN)**: The second sub-layer in each transformer block (after attention). It processes each token independently with two linear transformations and a non-linearity. In Mistral 7B, the FFN uses SwiGLU activation: `w2(silu(w1(x)) * w3(x))`. The hidden dimension is 14,336 — 3.5× the model dimension of 4,096.

**Fine-tuning**: The process of continuing to train a pre-trained model on a new, smaller dataset. The pre-trained model has learned general language understanding; fine-tuning adapts it to a specific task or style. This project fine-tunes Mistral 7B to behave like a technical interviewer.

**FSDP (Fully Sharded Data Parallel)**: A PyTorch training strategy for large models. In standard data parallel training, each GPU holds a full copy of the model. FSDP shards (splits) the model across GPUs — each GPU only holds 1/N of the parameters. During the forward pass, parameters are gathered just-in-time and discarded after use. In this single-GPU setup, FSDP runs in `NO_SHARD` mode (no actual sharding, but the infrastructure handles mixed requires_grad correctly for LoRA).

**GQA (Grouped Query Attention)**: An attention variant used in Mistral 7B where the number of key/value heads (`n_kv_heads=8`) is less than the number of query heads (`n_heads=32`). Multiple query heads share the same key/value pair. This reduces VRAM usage for the key/value cache during inference without significantly hurting quality. The `repeat_kv()` function in `model/transformer.py` handles the expansion.

**Gradient**: In neural network training, the gradient is the partial derivative of the loss with respect to each parameter — it tells us how much the loss would change if we changed that parameter slightly. Gradients are computed via backpropagation and used by the optimizer to update parameters.

**Gradient checkpointing**: A memory-optimization technique. Normally, all intermediate activations from the forward pass are kept in memory for use during backpropagation. Gradient checkpointing recomputes activations on-the-fly during backpropagation instead of storing them, trading compute time for memory. Enabled in this project via `checkpoint: true` in the YAML config, which wraps each `TransformerBlock` in `torch.utils.checkpoint`.

**HuggingFace Transformers**: A Python library (from Hugging Face) providing pre-trained model implementations and utilities. Used in this project for **inference** only (not training). `AutoModelForCausalLM.from_pretrained()` in `agent/inference/model.py` loads the merged model, and `BitsAndBytesConfig` enables 4-bit quantization.

**JSONL (JSON Lines)**: A file format where each line is a valid JSON object. Used for the training dataset (`interview_train.jsonl`). Unlike a single large JSON array, JSONL can be read line by line without loading the entire file, and it is trivially appendable.

**Kaiming uniform initialization**: An initialization strategy for neural network weights designed to keep the variance of activations roughly constant across layers. Named after Kaiming He (MSRA). Applied to `lora_A` in `finetune/wrapped_model.py` to give the LoRA matrices a reasonable starting point for gradient flow.

**Learning rate**: Controls how large a step the optimizer takes in the parameter space for each gradient update. Too high → training oscillates or diverges. Too low → training converges slowly or gets stuck. `lr=1e-4` (0.0001) is used here. The `OneCycleLR` scheduler varies this over training (increases from 0 to max, then decreases).

**LoRA (Low-Rank Adaptation)**: A fine-tuning method that adds small trainable matrices (rank-decomposed updates) alongside frozen pre-trained weights. Instead of training all 7B parameters, only ~42M new parameters are trained. Described in the paper "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021).

**Loss mask**: A boolean array the same size as the token sequence, used in `finetune/loss.py`. `True` where loss should be computed (assistant tokens), `False` elsewhere. Multiplying elementwise cross-entropy by this mask ensures the model is only penalized for tokens it should have predicted.

**Matrix multiplication**: The core computational primitive in deep learning. A linear layer applies a weight matrix `W` to an input `x` via matrix-vector multiplication: `output = W @ x`. For a (4096×4096) weight matrix and a batch of 2048 tokens, this is a sequence of 4096-dimensional matrix-vector products — handled efficiently on GPU with CUDA kernels.

**Memory-mapped file**: A technique where a file on disk is mapped directly into virtual memory space, allowing the OS to page sections in/out on demand. `torch.load(..., mmap=True)` memory-maps the `.pth` checkpoint file, meaning only the pages accessed during the merge computation are loaded into physical RAM. Crucial for the merge step, which would otherwise load the full 14 GB file at once.

**Mistral Common (`mistral_common`)**: Mistral's official library for tokenization, formatting, and validation of instruct-format conversations. Used in `finetune/data/tokenize.py` for `InstructRequest`, `UserMessage`, `AssistantMessage`, `MistralRequestValidatorV3`, etc. Handles special tokens like `[INST]`, `[/INST]`, tool-call formatting.

**MoeLayer (Mixture of Experts)**: An architecture variant (in `model/moe.py`) where each token is routed to one of N expert feed-forward networks rather than one shared FFN. Used in Mixtral 8×7B (8 experts per layer) but not in standard Mistral 7B. Present in the codebase for compatibility with the Mixtral variants but not used in this project.

**NCCL (NVIDIA Collective Communications Library)**: A library for GPU-to-GPU communication in distributed training. Even for single-GPU training, NCCL is used via PyTorch's `dist.init_process_group(backend="nccl")` to initialize the distributed infrastructure. NCCL only works on Linux, which is why WSL2 is required.

**NF4 (Normal Float 4)**: A 4-bit quantization format optimized for neural network weights. NF4 represents values using a non-uniform scheme based on the normal distribution — more precision near 0 (where most weights cluster) and less precision in the tails. Used by bitsandbytes for 4-bit inference in `agent/inference/model.py`.

**OneCycleLR**: A learning rate scheduler that starts low, increases to a maximum, then decreases back to near zero over the course of training. Designed to find good minima quickly. `pct_start=0.05` means the learning rate increases for the first 5% of steps (steps 1–4 in a 75-step run), then decreases. Visible in the training log: `lr: 4.0e-06` at step 1, `lr: 1.0e-04` at steps 4–7, then declining.

**Packing (sequence packing)**: Combining multiple short training examples into a single batch sequence to maximize GPU utilization. Implemented in `finetune/data/dataset.py`'s `sequence_iterator()`. Without packing, short conversations leave most of the 2048-token sequence budget empty (padded with zeros), wasting compute.

**Perplexity**: A measure of how "surprised" the model is by the test data, computed as `exp(average_loss)`. Lower perplexity = better language model. Perplexity of 1.0 would mean the model predicts every token perfectly with certainty. Human-level perplexity on natural text is roughly 20–50 for character-level models, much lower for word-level.

**Pre-trained model**: A large neural network trained on vast amounts of text (web crawls, books, code) to learn general language patterns. The training process is expensive (thousands of GPU-hours) and is done once by the model creator. Fine-tuning then adapts this general model to a specific task at much lower cost.

**Quantization**: Reducing the precision of model weights from 32-bit or 16-bit floats to fewer bits (8-bit, 4-bit, 2-bit). Lower bit-width means: (1) less VRAM for weights, (2) faster matrix multiplications (fewer bits to move around). 4-bit NF4 quantization reduces Mistral 7B from 14 GB to approximately 3.5–4 GB VRAM, making inference feasible on a 16 GB consumer GPU.

**RAG (Retrieval-Augmented Generation)**: A technique that retrieves relevant documents from a database and injects them into the model's context before generating a response. This "augments" the model's knowledge without retraining. In this project, past interview mistakes are retrieved from ChromaDB and injected into the system prompt.

**Rank (LoRA rank)**: The dimensionality of the bottleneck in the LoRA decomposition. Rank 16 means the weight update `ΔW` is approximated as a product of a 16-row and a 16-column matrix. Higher rank = more expressive but more parameters. Lower rank = fewer parameters but less expressive. Think of it like JPEG compression quality — higher quality (rank) preserves more detail.

**RMSNorm**: Root Mean Square Layer Normalization. A simplified version of Layer Normalization that normalizes by the RMS of the activations without centering: `output = x / sqrt(mean(x²) + ε) * weight`. More computationally efficient than LayerNorm. Used throughout the Mistral transformer in `model/transformer.py`.

**RoPE (Rotary Position Embeddings)**: A method for encoding positional information in transformer attention. Instead of adding fixed position vectors to token embeddings, RoPE rotates the query and key vectors by angles proportional to their position. This allows the model to learn relative positional relationships and generalize to longer sequences than seen during training. Implemented in `model/rope.py`.

**safetensors**: A file format for storing neural network weights, designed to be safe (cannot execute arbitrary code during loading, unlike pickle-based `.pt` files) and fast (memory-mapped access). Used for the LoRA checkpoint output (`lora.safetensors`) and as a candidate output format for the merged model.

**SentencePiece tokenizer**: A language-agnostic tokenizer that splits text into subword units based on byte pair encoding or unigram language model. Mistral uses SentencePiece. Unlike BPE tokenizers (used by GPT-2, LLaMA 1), SentencePiece works directly on raw bytes, handles any language, and does not require pre-tokenization. The vocabulary size for Mistral v3 is 32,768 tokens.

**Singleton pattern**: A design pattern ensuring only one instance of a class exists in a process. Used in `agent/inference/model.py` via `get_model()` (line 103). The first call creates and stores the model; subsequent calls return the existing instance. Prevents multiple 4 GB model copies from being loaded into VRAM.

**VRAM (Video RAM)**: Memory on a GPU. Unlike system RAM (which might be 32–128 GB on a modern PC), VRAM is typically 8–80 GB depending on GPU tier. All GPU computations (forward pass, backward pass, model weights, activations) must fit in VRAM. The RTX 5080 has 16 GB VRAM — just enough for LoRA training (15.7 GB peak usage) and 4-bit inference (~4 GB).

**Vector database**: A database that stores vectors (arrays of numbers) and supports fast approximate nearest-neighbor search. ChromaDB stores interview mistake documents as sentence embedding vectors and retrieves the K vectors closest to the current query vector (by cosine similarity). This finds semantically similar past mistakes even if the exact words are different.

**WebSocket**: A communication protocol that establishes a persistent bidirectional connection between client and server, over a single TCP connection. Unlike HTTP (which is request-response, stateless), WebSocket allows the server to push messages at any time. Used in `agent/server/api.py` for the live interview loop — the client sends code, the server sends feedback, back and forth without reconnecting each turn.

**Weight decay**: A regularization technique that adds a penalty proportional to the size of the weights to the training loss. This encourages smaller weights and prevents any single weight from becoming very large. `weight_decay=0.1` in `TrainArgs.optim` means 10% L2 regularization — relatively strong, appropriate for fine-tuning where overfitting is a real risk with small datasets.

**WSL2 (Windows Subsystem for Linux 2)**: Microsoft's implementation of Linux on Windows, using a real Linux kernel in a lightweight virtual machine. Required for this project because NCCL (the GPU communication library) is Linux-only. Training runs inside WSL2; the agent server runs on Windows (for Docker Desktop integration).

---

*Document generated from a complete read of all source files in `C:\Projects\inteli_prep\`. All code references include file paths and line numbers for direct navigation.*
