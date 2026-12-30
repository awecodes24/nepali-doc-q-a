"""Call a chat model through any OpenAI-compatible API."""

import re
import time

import httpx

from nepali_qa.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

# Rate limits and passing server faults are worth another try
RETRY_STATUSES = {429, 500, 502, 503, 504}
ATTEMPTS = 3


class LLMError(RuntimeError):
    """The language model could not be reached or gave no usable reply."""


class ChatModel:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        api_key: str = LLM_API_KEY,
        retry_wait: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ):
        if not api_key:
            raise LLMError("LLM_API_KEY is not set. See the README.")

        self.model = model
        self.retry_wait = retry_wait
        self.client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
            transport=transport,
        )

    def complete(self, system: str, user: str) -> str:
        """Send one system and one user message; return the reply text."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": 1024,
            "reasoning": {
                "enabled": False
            },
        }

        try:
            for attempt in range(1, ATTEMPTS + 1):
                response = self.client.post("/chat/completions", json=payload)

                if response.status_code not in RETRY_STATUSES or attempt == ATTEMPTS:
                    break

                time.sleep(self.retry_wait * attempt)

            if response.is_error:
                raise LLMError(
                    f"Model API returned {response.status_code}: {response.text[:300]}"
                )

            content = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            raise LLMError(f"Model request failed: {error}") from error

        # Some open models print their reasoning before the answer
        content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL)

        if not content.strip():
            raise LLMError("The model returned an empty reply")

        return content.strip()
