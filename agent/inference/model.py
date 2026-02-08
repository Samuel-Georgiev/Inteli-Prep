"""
Inference layer for the fine-tuned interview model.

Loads the merged Mistral 7B checkpoint (produced by utils/merge_lora.py)
using mistral_inference  - Mistral's native inference library  - which
directly supports the consolidated.00.pth + params.json + tokenizer.model.v3
format produced by the training pipeline.

Usage:
    from agent.inference.model import InterviewModel
    model = InterviewModel("agent/model/merged_interview")
    response = model.generate("Your prompt here")
"""

from __future__ import annotations

import os
from typing import List, Dict

import torch
from mistral_inference.transformer import Transformer
from mistral_inference.generate import generate
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.messages import (
    UserMessage,
    AssistantMessage,
    SystemMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest

# Singleton  - loaded once per process.
_model: "InterviewModel | None" = None


class InterviewModel:
    """
    Wraps the merged Mistral 7B checkpoint for interview agent inference.

    Args:
        model_path: Path to merged model directory (output of merge_lora.py).
                    Must contain consolidated.00.pth, params.json,
                    and tokenizer.model.v3.
                    Falls back to INTERVIEW_MODEL_PATH env variable.
    """

    def __init__(self, model_path: str | None = None):
        if model_path is None:
            model_path = os.environ.get(
                "INTERVIEW_MODEL_PATH", "agent/model/merged_interview"
            )

        print(f"[InterviewModel] Loading model from: {model_path}")

        for tok_name in ("tokenizer.model.v3", "tokenizer.model"):
            tokenizer_path = os.path.join(model_path, tok_name)
            if os.path.exists(tokenizer_path):
                break
        self.tokenizer = MistralTokenizer.from_file(tokenizer_path)
        self._sp = self.tokenizer.instruct_tokenizer.tokenizer  # SentencePiece handle

        self.model = Transformer.from_folder(
            model_path,
            dtype=torch.bfloat16,
            device="cuda",
        )
        self.model.eval()
        print("[InterviewModel] Model loaded.")

    def count_tokens(self, text: str) -> int:
        """Exact token count using Mistral's SentencePiece tokenizer."""
        return len(self._sp.encode(text, bos=False, eos=False))

    def generate(
        self,
        messages: "str | List[Dict[str, str]]",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> str:
        """
        Generate a response given a message list or a plain string.

        Args:
            messages: Either a list of {"role": ..., "content": ...} dicts
                      (as returned by build_prompt) or a plain string
                      (treated as a single user message).
        """
        if isinstance(messages, str):
            msg_objects = [UserMessage(content=messages)]
        else:
            _role_map = {
                "system": lambda c: SystemMessage(content=c),
                "user": lambda c: UserMessage(content=c),
                "assistant": lambda c: AssistantMessage(content=c),
            }
            msg_objects = [_role_map[m["role"]](m["content"]) for m in messages]

        request = ChatCompletionRequest(messages=msg_objects)
        encoded = self.tokenizer.encode_chat_completion(request)
        token_ids: List[int] = encoded.tokens

        result_ids, _ = generate(
            [token_ids],
            self.model,
            max_tokens=max_new_tokens,
            temperature=temperature,
            eos_id=self._sp.eos_id,
        )

        return self._sp.decode(result_ids[0]).strip()

    def summarize(self, text: str, max_new_tokens: int = 100) -> str:
        """Lightweight summarization for context buffer compression."""
        return self.generate(
            f"Summarize the following interview conversation in 2 sentences:\n\n{text}",
            max_new_tokens=max_new_tokens,
            temperature=0.3,
        )


def get_model(model_path: str | None = None) -> InterviewModel:
    """Return the process-level singleton model, loading it on first call."""
    global _model
    if _model is None:
        _model = InterviewModel(model_path)
    return _model
