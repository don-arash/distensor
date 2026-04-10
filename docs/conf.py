"""Sphinx configuration for disTensor docs."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(".."))  # noqa: PTH100

project = "disTensor"
author = "disTensor Team"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinxcontrib.mermaid",
    "sphinx_design",
]

# MyST configuration for Markdown support
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
]
myst_heading_anchors = 3

# Mermaid configuration
mermaid_version = "10.6.1"

templates_path: list[str] = []
exclude_patterns = ["_build"]

root_doc = "index"

autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

html_theme = "pydata_sphinx_theme"
html_static_path: list[str] = []

html_theme_options = {
    "navbar_start": ["navbar-logo"],
    "navbar_end": ["theme-switcher", "search-field"],
    "show_prev_next": False,
    "secondary_sidebar_items": ["page-toc"],
}
