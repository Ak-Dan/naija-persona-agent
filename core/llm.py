# Purpose: Wraps OpenAI chat generation while preserving offline deterministic behavior.

from __future__ import annotations

from dataclasses import dataclass

from core.config import Settings, get_settings


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response object returned by the LLM adapter."""

    text: str
    model: str
    used_remote_model: bool


class OpenAIClient:
    """Small OpenAI API wrapper used by graph nodes.

    The API call is intentionally centralized so keys are never hardcoded in graph code and local
    fallback behavior is consistent during cold-clone judging.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def complete(
        self,
        prompt: str,
        *,
        system: str = "You are a careful recommendation and user-modeling assistant.",
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Return a completion from OpenAI, or a deterministic fallback if no key is configured."""

        if not self.settings.openai_api_key:
            return LLMResponse(
                text=self._fallback_completion(prompt),
                model="local-deterministic-fallback",
                used_remote_model=False,
            )

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.settings.openai_api_key)
            completion = client.chat.completions.create(
                model=self.settings.openai_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
            )
            text = completion.choices[0].message.content or ""
            return LLMResponse(
                text=text.strip(),
                model=self.settings.openai_model,
                used_remote_model=True,
            )
        except Exception as exc:  # pragma: no cover - depends on external API availability.
            return LLMResponse(
                text=f"{self._fallback_completion(prompt)}\n\nRemote model unavailable: {exc}",
                model="local-deterministic-fallback",
                used_remote_model=False,
            )

    @staticmethod
    def _fallback_completion(prompt: str) -> str:
        """Produce stable text that makes local demos useful without pretending to be an LLM."""

        compact = " ".join(prompt.split())
        preview = compact[:220] + ("..." if len(compact) > 220 else "")
        return (
            "Deterministic local response: the system received structured context and "
            f"would call the configured model in production. Prompt preview: {preview}"
        )
