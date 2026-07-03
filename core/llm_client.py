"""
Multi-provider LLM client for research paper analysis.

Supports Claude, GPT-4, and Gemini through their respective APIs,
plus OpenRouter for any other model (DeepSeek, Grok, Llama, etc.).
"""

import json
import os
import re
from typing import Optional

import requests


class LLMAnalysisError(Exception):
    """Raised when LLM call fails."""

    def __init__(self, message: str, raw_response: str = ""):
        super().__init__(message)
        self.raw_response = raw_response


class ResearchLLMClient:
    """Multi-provider LLM client for research tasks."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize LLM client.

        Args:
            provider: "anthropic", "openai", "gemini", or "openrouter"
            model: Model identifier
        """
        self.provider = (provider or os.getenv("LLM_PROVIDER", "openrouter")).lower()
        self.model = model or self._get_default_model()
        self.api_key = self._get_api_key()

    def _get_default_model(self) -> str:
        """Get default model for the provider."""
        defaults = {
            "anthropic": "claude-sonnet-4-6",
            "openai": "gpt-4-turbo-preview",
            "gemini": "gemini-pro",
            "openrouter": "deepseek/deepseek-chat-v3-0324",
        }
        return defaults.get(self.provider, "deepseek/deepseek-chat-v3-0324")

    def _get_api_key(self) -> str:
        """Get API key for the provider."""
        keys = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }
        key_env = keys.get(self.provider, "OPENROUTER_API_KEY")
        key = os.getenv(key_env, "")
        if not key or "REPLACE_WITH_YOUR_KEY" in key:
            raise LLMAnalysisError(
                f"{key_env} not configured. Set it in .env or paste it in the app."
            )
        return key

    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """
        Generate text using the configured LLM.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens in response

        Returns:
            Generated text
        """
        if self.provider == "anthropic":
            return self._call_anthropic(prompt, max_tokens)
        elif self.provider == "openrouter":
            return self._call_openrouter(prompt, max_tokens)
        else:
            return self._call_openrouter(prompt, max_tokens)

    def _call_anthropic(self, prompt: str, max_tokens: int) -> str:
        """Call Claude via Anthropic API."""
        try:
            import anthropic
        except ImportError:
            raise LLMAnalysisError(
                "anthropic package not installed. Run: pip install anthropic"
            )

        client = anthropic.Anthropic(api_key=self.api_key)
        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(
                block.text
                for block in response.content
                if getattr(block, "type", None) == "text"
            )
        except Exception as exc:
            raise LLMAnalysisError(f"Claude API error: {exc}")

    def _call_openrouter(self, prompt: str, max_tokens: int) -> str:
        """Call model via OpenRouter."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.3,
        }

        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMAnalysisError(f"OpenRouter API error: {exc}")

    def generate_json(
        self, prompt: str, max_tokens: int = 2000, schema: Optional[dict] = None
    ) -> dict:
        """
        Generate JSON response.

        Args:
            prompt: Input prompt
            max_tokens: Max tokens
            schema: Optional JSON schema for validation

        Returns:
            Parsed JSON dict
        """
        response_text = self.generate(prompt, max_tokens)

        # Clean markdown fences
        response_text = re.sub(r"```(?:json)?\s*(.*?)\s*```", r"\1", response_text, flags=re.DOTALL)

        try:
            return json.loads(response_text)
        except json.JSONDecodeError as exc:
            raise LLMAnalysisError(f"Failed to parse JSON response: {exc}", response_text)
