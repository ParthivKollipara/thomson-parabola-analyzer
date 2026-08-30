"""
gui.theme
=========
Loads the application stylesheet (default: light/white, per user
preference) and provides the matching pyqtgraph canvas colors so the
image viewer / spectrum plot / diagnostics plots stay visually consistent
with whichever theme (light or dark) is active, rather than looking like a
dark plot bolted onto a white app.
"""
from __future__ import annotations

from pathlib import Path

STYLES_DIR = Path(__file__).resolve().parent.parent / "resources" / "styles"

# (stylesheet file, plot background, plot foreground/axis text, grid alpha)
THEMES = {
    "light": {
        "qss": STYLES_DIR / "light.qss",
        "plot_bg": "#ffffff",
        "plot_fg": "#232a34",
        "grid_color": "#232a34",
    },
    "dark": {
        "qss": STYLES_DIR / "dark.qss",
        "plot_bg": "#12161d",
        "plot_fg": "#d8dee9",
        "grid_color": "#d8dee9",
    },
}

DEFAULT_THEME = "light"


def load_stylesheet(theme: str = DEFAULT_THEME) -> str:
    info = THEMES.get(theme, THEMES[DEFAULT_THEME])
    return info["qss"].read_text(encoding="utf-8")


def plot_colors(theme: str = DEFAULT_THEME) -> dict:
    return THEMES.get(theme, THEMES[DEFAULT_THEME])


def apply_theme(app, theme: str = DEFAULT_THEME):
    app.setStyleSheet(load_stylesheet(theme))
