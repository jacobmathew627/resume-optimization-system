"""Provider adapters that expose one text-generation interface."""

from dataclasses import dataclass
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from google import genai
from google.genai import types

from rank.config import ProviderSettings


class AIProviderError(RuntimeError):
    """Raised when a configured AI provider cannot return usable text."""


@dataclass(frozen=True)
class TextResponse:
    text: str


class GeminiProvider:
    """Generate text through Google's GenAI Interactions API."""

    def __init__(
        self, api_key: str, model_name: str, settings: ProviderSettings, system_prompt: str
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for the Gemini provider.")
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=round(settings.request_timeout_seconds * 1000)
            ),
        )
        self.model_name = model_name
        self.settings = settings
        self.system_prompt = system_prompt

    def generate_content(self, prompt: str, generation_config=None) -> TextResponse:
        config = generation_config or {
            "temperature": self.settings.temperature,
            "max_output_tokens": self.settings.max_output_tokens,
        }
        response = self.client.interactions.create(
            model=self.model_name,
            system_instruction=self.system_prompt,
            input=prompt,
            generation_config=config,
            store=False,
        )
        if not response.output_text:
            raise AIProviderError("The Gemini provider returned an empty response.")
        return TextResponse(response.output_text)


class OllamaProvider:
    """Generate text locally through Ollama's HTTP chat interface."""

    def __init__(
        self, model_name: str, settings: ProviderSettings, system_prompt: str
    ) -> None:
        self.model_name = model_name
        self.settings = settings
        self.system_prompt = system_prompt

    def generate_content(self, prompt: str, generation_config=None) -> TextResponse:
        config = generation_config or {
            "temperature": self.settings.temperature,
            "max_output_tokens": self.settings.max_output_tokens,
        }
        request_body = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": config.get(
                    "temperature", self.settings.temperature
                ),
                "num_predict": config.get(
                    "max_output_tokens", self.settings.max_output_tokens
                ),
            },
        }
        url = "{}{}".format(
            self.settings.ollama_base_url,
            self.settings.ollama_chat_path,
        )
        request = Request(
            url,
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(
                request, timeout=self.settings.request_timeout_seconds
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as error:
            raise AIProviderError(
                "The local Ollama provider could not be reached or returned an error."
            ) from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AIProviderError(
                "The local Ollama provider returned invalid JSON."
            ) from error

        text = payload.get("message", {}).get("content")
        if not isinstance(text, str) or not text.strip():
            raise AIProviderError("The local Ollama provider returned no text.")
        return TextResponse(text.strip())
