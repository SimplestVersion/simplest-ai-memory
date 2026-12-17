"""Thin local HuggingFace LLM wrapper with exact token counting and weight-hash proof."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class LocalLLM:
    """Deterministic greedy causal LLM wrapper that proves weights never change."""

    def __init__(self, model_id: str, seed: int = 42) -> None:
        self.model_id = model_id
        self.seed = seed
        torch.manual_seed(seed)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        self.dtype_name = str(dtype).replace("torch.", "")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.param_count = sum(p.numel() for p in self.model.parameters())

    def weights_fingerprint(self) -> str:
        """Compute a real SHA-256 hash over every single model weight tensor."""
        hasher = hashlib.sha256()
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                hasher.update(name.encode("utf-8"))
                # Move small slices or raw bytes to CPU via uint8 view for exact bitwise check
                raw = param.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                hasher.update(raw)
        return hasher.hexdigest()

    def count_messages_tokens(self, messages: list[dict[str, str]]) -> int:
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return len(self.tokenizer.encode(prompt_text, add_special_tokens=False))

    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 48) -> GenerationResult:
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        new_tokens = output_ids[0, prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
            latency_ms=round(elapsed_ms, 1),
        )
