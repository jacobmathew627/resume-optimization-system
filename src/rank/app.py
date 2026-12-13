"""Streamlit application entry point."""

from rank.ui.streamlit_app import main_ui


def main() -> None:
    """Render the application when Streamlit executes this entry point."""
    main_ui()
