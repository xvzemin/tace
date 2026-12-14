"""Sphinx configuration for EquivariantX."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

project = "EquivariantX"
copyright = "2026, Zemin Xu"
author = "Zemin Xu"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]

autodoc_member_order = "bysource"
autodoc_typehints = "none"
autosummary_generate = True
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "sequence": "collections.abc.Sequence",
    "iterable": "collections.abc.Iterable",
    "callable": "collections.abc.Callable",
    "o3.Irreps": "e3nn.o3.Irreps",
    "o3.Linear": "equivariantx.o3.Linear",
    "o3.TensorProduct": "e3nn.o3.TensorProduct",
    "LocalFrame": "equivariantx.o2.LocalFrame",
    "UuLinear": "equivariantx.o2.UuLinear",
}
napoleon_use_param = True
napoleon_use_rtype = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "e3nn": ("https://docs.e3nn.org/en/stable/", None),
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "pydata_sphinx_theme"
html_sidebars = {"**": []}
html_theme_options = {
    "navbar_end": ["theme-switcher"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/xvzemin/tace",
            "icon": "fab fa-github",
        }
    ],
}
html_show_sourcelink = False

rst_prolog = """
.. |eqx-frames| image:: /_static/frames.svg
   :alt: Node layout conversion, edge gather, local O(2) update, and node scatter.
   :width: 100%

.. |eqx-convolutions| image:: /_static/convolutions.svg
   :alt: Direct CGTP, aligned CGTP, Uu, and Uv convolution flows.
   :width: 100%
"""
