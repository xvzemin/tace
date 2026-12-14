################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import sys
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE_DIR))
sys.path.insert(0, str(SOURCE_DIR.parents[1]))


project = "TACE"
copyright = "2026, xuzemin"
author = "xuzemin"
release = "v0.2.5"

extensions = [
    "_ext.yaml_config",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx.ext.autosummary",
]

autodoc_member_order = "bysource"
autodoc_typehints = "none"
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
autodoc_mock_imports = ["torch_sim"]
autosummary_generate = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "e3nn": ("https://docs.e3nn.org/en/stable/", None),
}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "pydata_sphinx_theme"
html_sidebars = {"**": []}
html_theme_options = {
    "logo": {"text": "TACE / TECE"},
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/xvzemin/tace",
            "icon": "fab fa-github",
        },
    ],
    "footer_start": [],
    "footer_end": [],
}
html_show_sourcelink = False
html_static_path = ["_static"]
html_css_files = ["tutorials.css"]
html_logo = "../../figures/logo.svg"
html_favicon = html_logo


def setup(app):
    def add_explorer(app, pagename, templatename, context, doctree):
        if pagename == "guide/training":
            app.add_js_file("structures.js", defer="defer")

    def operator_source(app, modname, fullname):
        # An inherited method shares its source with several public EQX classes.
        if modname and modname.startswith("equivariantx."):
            cls = getattr(sys.modules.get(modname), fullname.partition(".")[0], None)
            if isinstance(cls, type):
                return cls.__module__

    app.connect("html-page-context", add_explorer)
    app.connect("viewcode-follow-imported", operator_source)


rst_prolog = """
.. |eqx-frames| image:: /../../equivariantx/docs/source/_static/frames.svg
   :alt: Node layout conversion, edge gather, local O(2) update, and node scatter.
   :width: 100%

.. |eqx-convolutions| image:: /../../equivariantx/docs/source/_static/convolutions.svg
   :alt: Direct CGTP, aligned CGTP, Uu, and Uv convolution flows.
   :width: 100%
"""
