Configuration
=============

Edit :download:`tace.yaml <../../../../examples/train/TACE/tace.yaml>`
directly for a single run. For a series of experiments, keep shared settings
in one file and inherit them with Hydra's
`defaults list <https://hydra.cc/docs/1.3/advanced/defaults_list/>`__.

Inherit an example
------------------

The `3BPA example <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/o3.yaml>`__
loads the base ``TACE/tace.yaml`` before applying its own settings:

.. yaml-config:: ../../../../examples/train/benchmark/3BPA/o3.yaml
   :path: defaults

* ``../../TACE/tace`` locates the base YAML relative to ``o3.yaml``.
* ``@_global_`` places the inherited fields at the root.
* ``_self_`` comes last so the settings in ``o3.yaml`` take precedence.

Keep the relative paths between configuration files when copying an example.
Relative data paths are resolved from the directory where you start training.

Change a setting
----------------

For example, to change the learning rate without replacing the optimizer,
edit the ``optimizer`` section:

.. code-block:: yaml

   optimizer:
     lr: 5.0e-4

`OmegaConf <https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#merging-configurations>`__
merges dictionaries by key but replaces whole lists. If you change the training
targets, update the corresponding :ref:`loss names, weights and arguments
<config-loss>` together. Use ``null`` for an unset value where the field
allows it; ``{}`` does not clear inherited settings.

After starting a run, check ``full_config.yaml`` for the settings TACE used.
