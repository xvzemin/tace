from sphinx.util.docutils import SphinxDirective


class DatasetCommands(SphinxDirective):
    """Show the same source export with and without downloading the release."""

    required_arguments = 1

    def run(self):
        command = f"tace-dataset {self.arguments[0]} --root ~/dataset"
        return self.parse_text_to_nodes(f"""
.. tab-set::

   .. tab-item:: Download
      :sync: dataset-download

      .. code-block:: bash

         {command} --download --yaml > sources.yaml

   .. tab-item:: Local files
      :sync: dataset-local

      .. code-block:: bash

         {command} --yaml > sources.yaml
""")


def setup(app):
    app.add_directive("dataset-commands", DatasetCommands)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
