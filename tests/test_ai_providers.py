import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rank.ai.providers import AIProviderError, GeminiProvider, OllamaProvider
from rank.ai.service import build_analysis_prompt
from rank.config import get_settings


class FakeHTTPResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return self.content


class AIProviderTests(unittest.TestCase):
    def test_prompt_substitution_preserves_resume_braces_and_dollar_values(self):
        resume_text = "Project {Northstar}; saved $3M."
        prompt = build_analysis_prompt(resume_text, "Python")

        self.assertIn(resume_text, prompt)
        self.assertIn("Python", prompt)

    def test_gemini_adapter_uses_non_stored_request_and_timeout(self):
        client = Mock()
        client.interactions.create.return_value = SimpleNamespace(
            output_text="Analysis complete."
        )
        settings = get_settings().providers

        with patch("rank.ai.providers.genai.Client", return_value=client) as factory:
            provider = GeminiProvider(
                "test-key", "test-model", settings, "System instruction."
            )
            response = provider.generate_content("Prompt.")

        self.assertEqual(response.text, "Analysis complete.")
        factory.assert_called_once()
        self.assertEqual(
            factory.call_args.kwargs["http_options"].timeout,
            round(settings.request_timeout_seconds * 1000),
        )
        self.assertFalse(client.interactions.create.call_args.kwargs["store"])

    def test_ollama_adapter_sends_non_streaming_chat_with_timeout(self):
        settings = get_settings().providers
        response_body = b'{"message":{"content":"Local analysis."}}'
        with patch(
            "rank.ai.providers.urlopen",
            return_value=FakeHTTPResponse(response_body),
        ) as request:
            provider = OllamaProvider("test-model", settings, "System instruction.")
            response = provider.generate_content("Prompt.")

        request_body = json.loads(request.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(response.text, "Local analysis.")
        self.assertFalse(request_body["stream"])
        self.assertEqual(request_body["model"], "test-model")
        self.assertEqual(
            request.call_args.kwargs["timeout"],
            settings.request_timeout_seconds,
        )

    def test_ollama_timeout_is_reported_as_provider_error(self):
        with patch("rank.ai.providers.urlopen", side_effect=TimeoutError):
            provider = OllamaProvider(
                "test-model", get_settings().providers, "System instruction."
            )
            with self.assertRaises(AIProviderError):
                provider.generate_content("Prompt.")


if __name__ == "__main__":
    unittest.main()
