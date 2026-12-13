import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def test_entry_point_and_settings_route_render_without_errors(self):
        app_path = Path(__file__).parents[1] / "app.py"
        app = AppTest.from_file(str(app_path)).run()

        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value, "Batch Processing")
        rendered_markdown = "\n".join(element.value for element in app.markdown)
        self.assertIn("Resume Optimization System", rendered_markdown)
        self.assertIn("evidence-based optimization tips", rendered_markdown)

        app.radio[0].set_value("Settings").run()

        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value, "Settings")

    def test_failed_optimization_is_not_returned_as_a_resume(self):
        from rank.ui import streamlit_app

        def script():
            import streamlit as st

            from rank.ui.streamlit_app import _get_optimized_resume

            st.session_state.optimization_results = {}
            st.session_state.result = _get_optimized_resume(
                "key", "resume", "job", {}
            )

        with (
            patch.object(streamlit_app, "get_models", return_value=(object(), None)),
            patch.object(
                streamlit_app,
                "generate_optimized_resume",
                side_effect=RuntimeError("provider failed"),
            ),
        ):
            app = AppTest.from_function(script).run()

        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertIsNone(app.session_state["result"])
        self.assertEqual(app.session_state["optimization_results"], {})


if __name__ == "__main__":
    unittest.main()
