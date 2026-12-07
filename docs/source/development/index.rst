For Developers
==============

Choose the extension point that matches what you are adding:

* **A new predicted quantity:** start with the `property definitions <https://github.com/xvzemin/tace/blob/main/tace/dataset/quantity.py>`__.
  Specify its scope (per system, atom, edge or pair), shape and input
  requirements. Check loading and target behavior with the
  `property tests <https://github.com/xvzemin/tace/blob/main/tests/test_target_property.py>`__.
  The user-facing names and units belong in :doc:`/reference/properties`.
* **A new model block or general operator:** use the
  `TACE interaction and product implementations <https://github.com/xvzemin/tace/tree/main/tace/models/spherical>`__
  for model assembly. Reusable equivariant operators belong in
  :doc:`EquivariantX </equivariantx>`. Keep their usage examples and
  parameter and shape descriptions in the API docstrings.
* **A model-specific execution plan:** first :doc:`inspect the existing
  plan </guide/atomfuse_adapters>`. A new whole-model TACE schedule declares
  ``TASKS``, ``matches`` and ``optimize`` in ``atomfuse.models.tace``;
  deployment adapters belong in ``atomfuse.targets``. Compare the selected
  target with the eager model using the
  `AtomFuse tests <https://github.com/xvzemin/tace/tree/main/atomfuse/tests>`__.
