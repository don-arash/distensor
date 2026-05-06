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
    "sphinx.ext.intersphinx",
    "myst_nb",  # supersedes myst_parser; renders .ipynb cells with saved outputs
    "sphinxcontrib.mermaid",
    "sphinx_design",
]

# Notebooks render with their committed outputs; the docs build never
# executes user code (no live hub/cloud available on RTD).
nb_execution_mode = "off"
nb_merge_streams = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable", None),
}

# Internal symbols referenced in docstrings that aren't part of the
# autodoc-rendered public surface (private modules, forward refs, helper
# dataclasses). Listed here to keep nitpicky builds signal-rich.
nitpick_ignore_regex = [
    (r"py:class", r"distensor\.cloud\..*"),
    (r"py:class", r"distensor\.hub\..*"),
    (r"py:class", r"distensor\.comm\..*"),
    (r"py:class", r"distensor\.training\..*"),
    (r"py:class", r"distensor\.nn\..*"),
    (r"py:class", r"distensor\.core\..*"),
    (r"py:class", r"distensor\.data\..*"),
    (r"py:class", r"distensor\.optim\..*"),
    (r"py:class", r"distensor\.testing\..*"),
    (r"py:class", r"distensor\.[A-Z][A-Za-z]+"),
    (r"py:meth", r"distensor\..*"),
    (r"py:meth", r"DistributedModel\..*"),
    (r"py:func", r"distensor\..*"),
    (r"py:class", r"sandbox\..*"),
    (r"py:func", r"sandbox\..*"),
    (r"py:mod", r"distensor\..*"),
    (r"py:class", r"(TrainingState|TopologyAssignment|DistributedModel|DistributedOptimizer|ClientManager|RedisClient|Session|ModelSpecs|PlannerResult|WorkerTopology|InputShardingPolicy|DataLoader|NodeRegistryInterface|AlgorithmSelection|PlanInvariants|PreflightReport|CheckpointManifest|ParallelConfig|PPBoundarySemantics|ExecutionPlan|LabelSendResult|LossConfig|StageCompiler|StageMapping|OptimizerConfig|ShardLoadResult|ShardingSpec|TrainingCallback|httpx\.Client|nn\.Module)"),
    (r"py:exc", r"ConfigurationError"),
]

# MyST configuration for Markdown support
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

# Mermaid configuration
mermaid_version = "10.6.1"

templates_path: list[str] = []
exclude_patterns = ["_build", "superpowers"]

root_doc = "index"

autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

html_theme_options = {
    "navbar_start": ["navbar-logo"],
    "navbar_end": ["search-field"],
    "show_prev_next": False,
    "secondary_sidebar_items": ["page-toc"],
    "pygments_light_style": "monokai",
    "pygments_dark_style": "monokai",
}

html_context = {"default_mode": "dark"}
