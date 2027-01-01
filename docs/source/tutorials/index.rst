.. _user-guide:

Tutorials
=========

TACE builds models in `PyTorch <https://pytorch.org/>`__,
trains them with `Lightning <https://lightning.ai/docs/pytorch/stable/>`__
and reads YAML configurations through `Hydra <https://hydra.cc/>`__
and `OmegaConf <https://omegaconf.readthedocs.io/>`__.

You can find examples for every workflow in the
`examples/ <https://github.com/xvzemin/tace/tree/main/examples>`__ directory.

.. container:: tace-directory tace-tutorials

   .. toctree::
      :class: tace-section
      :maxdepth: 1
      :caption: Using pretrained models

      foundation

   .. toctree::
      :class: tace-section
      :maxdepth: 1
      :caption: Training models

      training/index
      Fine-tuning <training/fine_tuning>
      training/large_scale

   .. toctree::
      :class: tace-section
      :maxdepth: 1
      :caption: Basis conversion

      training/conversion

   .. toctree::
      :class: tace-section tace-deployment
      :maxdepth: 1
      :caption: Acceleration and deployment

      deployment/acceleration
      deployment/ase
      deployment/torchsim
      deployment/lammps
      deployment/nvalchemi
      deployment/openmm

   .. toctree::
      :class: tace-section tace-extensions
      :maxdepth: 1
      :caption: Extensions

      mTACE <extensions/mtace>
      HIP-TACE <extensions/hip_tace>

   .. toctree::
      :class: tace-section tace-reference
      :maxdepth: 1
      :caption: Reference

      reference/properties
      reference/neighbor_list
      reference/command_line
      reference/environment_variables

.. toctree::
   :hidden:
   :maxdepth: 1

   reference/citation
   reference/development
