from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from src.evaluation.metrics import estimate_tokens

logger = logging.getLogger(__name__)


class ProviderError(Exception):
    """Structured error raised or returned by LLM providers."""

    def __init__(
        self,
        provider: str,
        error_type: str,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.provider = provider
        self.error_type = error_type
        self.message = message
        self.retryable = retryable
        self.status_code = status_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "error_type": self.error_type,
            "message": self.message,
            "retryable": self.retryable,
            "status_code": self.status_code,
        }


@dataclass
class GenerationResponse:
    """Normalized response from any LLM provider adapter."""

    answer: str
    tokens_in: int
    tokens_out: int
    tokens_estimated: bool
    latency_ms: float
    provider: str
    model: str
    status: str = "ok"  # "ok" | "error"
    error: dict[str, Any] | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class BaseLLMProvider(ABC):
    """Abstract interface for LLM generation providers."""

    provider_name: str = "base"

    def __init__(
        self,
        model_name: str,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 1.0,
    ):
        self.model_name = model_name
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s

    @abstractmethod
    def _call_once(self, prompt: str, temperature: float = 0.0, max_tokens: int = 256) -> GenerationResponse:
        """Execute a single provider call without retry logic."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Report provider configuration and availability without exposing secrets."""

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> GenerationResponse:
        """Execute generation with bounded exponential backoff on retryable errors."""
        t0 = time.perf_counter()
        last_error: ProviderError | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = self._call_once(prompt, temperature=temperature, max_tokens=max_tokens)
                if resp.latency_ms <= 0:
                    resp.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return resp
            except ProviderError as exc:
                last_error = exc
                logger.warning(
                    "Provider %s error (attempt %d/%d, retryable=%s): %s",
                    self.provider_name,
                    attempt + 1,
                    self.max_retries + 1,
                    exc.retryable,
                    exc.message,
                )
                if not exc.retryable or attempt >= self.max_retries:
                    break
                sleep_s = min(self.backoff_base_s * (2**attempt), 8.0)
                time.sleep(sleep_s)
            except Exception as exc:  # noqa: BLE001
                last_error = ProviderError(
                    provider=self.provider_name,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    retryable=False,
                )
                logger.error("Unexpected provider %s error: %s", self.provider_name, exc)
                break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return GenerationResponse(
            answer="",
            tokens_in=estimate_tokens(prompt),
            tokens_out=0,
            tokens_estimated=True,
            latency_ms=elapsed_ms,
            provider=self.provider_name,
            model=self.model_name,
            status="error",
            error=last_error.to_dict() if last_error else {"message": "Unknown provider error"},
        )


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider using google-genai."""

    provider_name = "gemini"

    def __init__(
        self,
        model_name: str = "gemini-flash-lite-latest",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 1.0,
    ):
        super().__init__(model_name, timeout_s=timeout_s, max_retries=max_retries, backoff_base_s=backoff_base_s)
        self._api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY_FALLBACK")
        self._client = None
        self._init_error: str | None = None
        if self._api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
            except Exception as exc:  # noqa: BLE001
                self._init_error = f"{type(exc).__name__}: {exc}"
        else:
            self._init_error = "GEMINI_API_KEY is not configured"

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "configured": bool(self._client),
            "error": self._init_error,
        }

    def _call_once(self, prompt: str, temperature: float = 0.0, max_tokens: int = 256) -> GenerationResponse:
        if not self._client:
            raise ProviderError(
                provider=self.provider_name,
                error_type="MissingCredentials",
                message=self._init_error or "Gemini client not initialized",
                retryable=False,
            )

        t0 = time.perf_counter()
        try:
            from google.genai import types
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
        except Exception as exc:  # noqa: BLE001
            err_lower = str(exc).lower()
            is_rate_limit = any(tok in err_lower for tok in ("429", "quota", "resource_exhausted", "rate"))
            is_timeout = "timeout" in err_lower or "timed out" in err_lower
            is_transient = is_rate_limit or is_timeout or "503" in err_lower or "500" in err_lower
            raise ProviderError(
                provider=self.provider_name,
                error_type="RateLimitError" if is_rate_limit else ("TimeoutError" if is_timeout else type(exc).__name__),
                message=str(exc),
                retryable=is_transient,
                status_code=429 if is_rate_limit else None,
            ) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = (resp.text or "").strip() if resp else ""
        usage = getattr(resp, "usage_metadata", None)
        if usage and getattr(usage, "prompt_token_count", None) is not None:
            tokens_in = int(usage.prompt_token_count)
            tokens_out = int(getattr(usage, "candidates_token_count", 0) or estimate_tokens(text))
            estimated = False
        else:
            tokens_in = estimate_tokens(prompt)
            tokens_out = estimate_tokens(text) if text else 0
            estimated = True

        return GenerationResponse(
            answer=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_estimated=estimated,
            latency_ms=elapsed_ms,
            provider=self.provider_name,
            model=self.model_name,
            status="ok",
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """OpenAI-compatible Chat Completions provider via httpx."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 1.0,
    ):
        super().__init__(model_name, timeout_s=timeout_s, max_retries=max_retries, backoff_base_s=backoff_base_s)
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "base_url": self.base_url,
            "configured": bool(self._api_key),
            "error": None if self._api_key else "OPENAI_API_KEY is not configured",
        }

    def _call_once(self, prompt: str, temperature: float = 0.0, max_tokens: int = 256) -> GenerationResponse:
        if not self._api_key:
            raise ProviderError(
                provider=self.provider_name,
                error_type="MissingCredentials",
                message="OPENAI_API_KEY is not configured",
                retryable=False,
            )

        t0 = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                r = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(self.provider_name, "TimeoutError", str(exc), retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.provider_name, "NetworkError", str(exc), retryable=True) from exc

        if r.status_code >= 400:
            retryable = r.status_code in (429, 500, 502, 503, 504)
            raise ProviderError(
                provider=self.provider_name,
                error_type="RateLimitError" if r.status_code == 429 else "HTTPError",
                message=f"HTTP {r.status_code}: {r.text[:200]}",
                retryable=retryable,
                status_code=r.status_code,
            )

        data = r.json()
        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage") or {}
        if "prompt_tokens" in usage:
            tokens_in = int(usage["prompt_tokens"])
            tokens_out = int(usage.get("completion_tokens", estimate_tokens(text)))
            estimated = False
        else:
            tokens_in = estimate_tokens(prompt)
            tokens_out = estimate_tokens(text) if text else 0
            estimated = True

        return GenerationResponse(
            answer=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_estimated=estimated,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            provider=self.provider_name,
            model=self.model_name,
            status="ok",
        )


class OllamaProvider(BaseLLMProvider):
    """Local Ollama provider via HTTP API."""

    provider_name = "ollama"

    def __init__(
        self,
        model_name: str = "llama3.2:3b",
        base_url: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 1,
        backoff_base_s: float = 0.5,
    ):
        super().__init__(model_name, timeout_s=timeout_s, max_retries=max_retries, backoff_base_s=backoff_base_s)
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")

    def health_check(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.get(f"{self.base_url}/api/tags")
                return {
                    "provider": self.provider_name,
                    "model": self.model_name,
                    "base_url": self.base_url,
                    "configured": r.status_code == 200,
                    "error": None if r.status_code == 200 else f"HTTP {r.status_code}",
                }
        except Exception as exc:  # noqa: BLE001
            return {
                "provider": self.provider_name,
                "model": self.model_name,
                "base_url": self.base_url,
                "configured": False,
                "error": str(exc),
            }

    def _call_once(self, prompt: str, temperature: float = 0.0, max_tokens: int = 256) -> GenerationResponse:
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                r = client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": temperature, "num_predict": max_tokens},
                    },
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(self.provider_name, "TimeoutError", str(exc), retryable=True) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(self.provider_name, "ConnectionError", str(exc), retryable=False) from exc

        if r.status_code >= 400:
            raise ProviderError(self.provider_name, "HTTPError", f"HTTP {r.status_code}", retryable=False, status_code=r.status_code)

        data = r.json()
        text = str(data.get("response", "")).strip()
        tokens_in = int(data.get("prompt_eval_count") or estimate_tokens(prompt))
        tokens_out = int(data.get("eval_count") or (estimate_tokens(text) if text else 0))
        estimated = "prompt_eval_count" not in data

        return GenerationResponse(
            answer=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_estimated=estimated,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            provider=self.provider_name,
            model=self.model_name,
            status="ok",
        )


class MockTestProvider(BaseLLMProvider):
    """Explicit test-only provider. Never used as a silent fallback in production."""

    provider_name = "mock_test"

    def __init__(
        self,
        model_name: str = "mock-oracle-v1",
        handler: Callable[[str], str] | None = None,
        raise_error: ProviderError | None = None,
    ):
        super().__init__(model_name, timeout_s=5.0, max_retries=0)
        self._handler = handler
        self._raise_error = raise_error

    def health_check(self) -> dict[str, Any]:
        return {"provider": self.provider_name, "model": self.model_name, "configured": True, "test_only": True}

    def _call_once(self, prompt: str, temperature: float = 0.0, max_tokens: int = 256) -> GenerationResponse:
        if self._raise_error is not None:
            raise self._raise_error
        if self._handler is not None:
            ans = self._handler(prompt)
        else:
            ans = "mock test response"
        return GenerationResponse(
            answer=ans.strip(),
            tokens_in=estimate_tokens(prompt),
            tokens_out=estimate_tokens(ans) if ans.strip() else 0,
            tokens_estimated=True,
            latency_ms=0.1,
            provider=self.provider_name,
            model=self.model_name,
            status="ok",
            raw_metadata={"test_only": True},
        )


def create_provider(
    provider_name: str = "gemini",
    model_name: str | None = None,
    **kwargs: Any,
) -> BaseLLMProvider:
    """Factory for LLM provider adapters."""
    name = provider_name.strip().lower()
    if name == "gemini":
        return GeminiProvider(model_name=model_name or "gemini-flash-lite-latest", **kwargs)
    if name in ("openai", "openai_compatible"):
        return OpenAICompatibleProvider(model_name=model_name or "gpt-4o-mini", **kwargs)
    if name == "ollama":
        return OllamaProvider(model_name=model_name or "llama3.2:3b", **kwargs)
    if name in ("mock", "mock_test"):
        return MockTestProvider(model_name=model_name or "mock-oracle-v1", **kwargs)
    raise ValueError(f"Unsupported LLM provider: {provider_name!r}")
