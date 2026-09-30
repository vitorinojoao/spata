# Sphinx configuration

import os
import sys

sys.path.insert(0, os.path.abspath("../"))

project = "SPATA"
author = "João Vitorino"
copyright = "2025-2026 João Vitorino"

release = "0.1.0"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.napoleon"]

exclude_patterns = []

html_theme = "sphinx_rtd_theme"

autosummary_generate = True

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}

napoleon_numpy_docstring = True
napoleon_google_docstring = False

napoleon_use_ivar = True
napoleon_use_param = False
