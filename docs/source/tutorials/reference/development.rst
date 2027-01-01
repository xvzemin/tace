For Developers
==============

Choose the extension point that matches what you are adding:

* **A new predicted quantity:** start with the `property definitions <https://github.com/xvzemin/tace/blob/main/tace/dataset/quantity.py>`__.
  Specify its scope (per system, atom, edge or pair), shape and input
  requirements. Check loading and target behavior with the
  `property tests <https://github.com/xvzemin/tace/blob/main/tests/test_target_property.py>`__.
  The user-facing names and units belong in :doc:`/tutorials/reference/properties`.
* **A new model block or general operator:** use the
  `TACE interaction and product implementations <https://github.com/xvzemin/tace/tree/main/tace/models/spherical>`__
  for model assembly. Reusable equivariant operators belong in
  :doc:`EquivariantX </equivariantx/index>`. Keep their usage examples and
  parameter and shape descriptions in the API docstrings.
* **An execution plan:** :ref:`inspect the selected plan <execution-plans>`.
  Match the operations and tensor shapes in the live model. Put TACE-specific
  fusions in ``tace.execution.fusion`` and keep training and inference targets
  separate. Compare against the native model in the
  `execution tests <https://github.com/xvzemin/tace/tree/main/tests/execution>`__.
