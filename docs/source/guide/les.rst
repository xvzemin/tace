TACE-LES: train long-range interactions
=======================================

Install the `LES implementation <https://github.com/ChengUCB/les>`__, then
train with the `TACE-LES YAML <https://github.com/xvzemin/tace/blob/main/example/train/TACE-LES/tace-les.yaml>`__:

.. code-block:: bash

   pip install git+https://github.com/ChengUCB/les.git@v0.2.0
   cd example/train/TACE-LES
   tace-train -cn tace-les.yaml

The configuration enables ``model.config.long_range.les.enable`` and inherits
the BaTiO3 dataset from the base YAML. Keep energy in ``loss.loss_property``.
The returned ``energy`` includes the long-range contribution (``les_energy``);
``node_energy`` contains only the short-range part.

For other labels and export restrictions see :doc:`/reference/les`.
The equations and `LES paper <https://www.nature.com/articles/s41524-025-01577-7>`__
are in :doc:`/concepts/les`.
