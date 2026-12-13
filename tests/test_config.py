import tempfile
import unittest
from pathlib import Path

from rank.config import load_settings


class ConfigurationTests(unittest.TestCase):
    def test_environment_overrides_provider_and_model_defaults(self):
        settings = load_settings(
            environ={
                "RANK_LLM_PROVIDER": "ollama",
                "RANK_OLLAMA_MODEL": "qwen2.5:7b",
                "RANK_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
                "RANK_LLM_TIMEOUT_SECONDS": "25",
                "RANK_EMBEDDING_MODEL": "custom-embedding",
            }
        )

        self.assertEqual(settings.providers.default, "ollama")
        self.assertEqual(settings.providers.ollama_model, "qwen2.5:7b")
        self.assertEqual(settings.providers.request_timeout_seconds, 25)
        self.assertEqual(settings.embedding_model, "custom-embedding")

    def test_invalid_provider_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "RANK_LLM_PROVIDER"):
            load_settings(environ={"RANK_LLM_PROVIDER": "unsupported"})

    def test_score_weights_must_sum_to_one(self):
        default_config = (
            Path(__file__).parents[1]
            / "src"
            / "rank"
            / "resources"
            / "default.toml"
        )
        content = default_config.read_text(encoding="utf-8")
        content = content.replace("technical_skills = 0.35", "technical_skills = 0.40")
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_file = Path(temporary_directory) / "settings.toml"
            config_file.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sum to 1.0"):
                load_settings(config_file=config_file, environ={})


if __name__ == "__main__":
    unittest.main()
