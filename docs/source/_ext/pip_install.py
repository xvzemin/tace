"""Show equivalent pip commands from the TACE optional dependency groups."""

import re
import tomllib
from pathlib import Path

from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective


class PipInstall(SphinxDirective):
    """Render a TACE extra and the corresponding package list in two tabs."""

    required_arguments = 1
    option_spec = {"editable": directives.flag}

    def run(self):
        path = Path(self.env.srcdir).parents[1] / "pyproject.toml"
        self.env.note_dependency(str(path))
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        extras = project["optional-dependencies"]
        groups = self.arguments[0]
        packages = []
        for group in groups.split(","):
            if group not in extras:
                raise self.error(f"Unknown TACE extra: {group}")
            for spec in extras[group]:
                packages.append(spec if re.fullmatch(r"[\w.-]+", spec) else f'"{spec}"')

        editable = "editable" in self.options
        shortcut = f'-e ".[{groups}]"' if editable else f'"tace[{groups}]"'
        explicit = ("-e . " if editable else "") + " ".join(packages)
        return self.parse_text_to_nodes(f"""
.. tab-set::

   .. tab-item:: Extra
      :sync: install-extra

      .. code-block:: bash

         pip install {shortcut}

   .. tab-item:: Packages
      :sync: install-packages

      .. code-block:: bash

         pip install {explicit}
""")


def setup(app):
    app.add_directive("pip-install", PipInstall)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
