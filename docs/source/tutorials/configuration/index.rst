Configuration
=============

TACE provides a complete example configuration in
:download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`.
You can edit this file directly or inherit its settings in a separate YAML
file and override only the parameters you need to change.

.. _inherit-an-example:
.. _reuse-an-example-configuration:

For example, :download:`examples/train/benchmark/3BPA/o3.yaml <../../../../examples/train/benchmark/3BPA/o3.yaml>`
uses Hydra's `defaults list <https://hydra.cc/docs/1.3/advanced/defaults_list/>`__
to load ``tace.yaml`` before applying its own settings:

.. yaml-config:: ../../../../examples/train/benchmark/3BPA/o3.yaml
   :path: defaults

* ``../../TACE/tace`` locates the base YAML relative to ``o3.yaml``.
* ``@_global_`` places the inherited fields at the root.
* ``_self_`` comes last so the settings in ``o3.yaml`` take precedence.
