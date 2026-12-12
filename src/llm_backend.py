# Initial version is by Gemini

import json
import re
from typing import Any

import torch
from openai import OpenAI

try:
    from vllm import LLM, SamplingParams
    HAS_VLLM = True
except ImportError:
    LLM = None
    SamplingParams = None
    HAS_VLLM = False

try:
    from vllm.sampling_params import StructuredOutputsParams
except ImportError:
    StructuredOutputsParams = None


def _parse_json_loose(raw: str) -> dict[str, Any]:
    """Extract and parse a JSON object even if wrapped in markdown fences or extra text."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


class VLLMChatBackend:
    """In-process vLLM backend enforcing CUDA GPU execution."""

    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int | None = None,
    ):
        if not HAS_VLLM:
            raise RuntimeError(
                "vllm is not installed. Install vllm or set LLM_BACKEND=openai to use a server endpoint."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available, and GPU execution is required.")

        device_count = torch.cuda.device_count()
        tp_size = min(max(1, tensor_parallel_size), device_count)

        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            # "device": "cuda",
            "tensor_parallel_size": tp_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": True,
            "gdn_prefill_backend": "triton",      #  !!!
        }
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len
        llm_kwargs.setdefault("max_num_seqs", 128)     #  !!!
        #llm_kwargs.setdefault("gpu_memory_utilization", 0.85)
        llm_kwargs.setdefault("enforce_eager", True)

        self.llm = LLM(**llm_kwargs)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        sp_kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        schema = locals().get("json_schema") or {"type": "object"}
        if StructuredOutputsParams is not None:
            sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=schema)

        params = SamplingParams(**sp_kwargs)

        outputs = self.llm.generate([prompt], sampling_params=params)
        text = outputs[0].outputs[0].text.strip()
        return _parse_json_loose(text)


class OpenAIChatBackend:
    """Client for an OpenAI-compatible server endpoint (e.g., vLLM OpenAI server)."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "local",
    ):
        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        return _parse_json_loose(raw)