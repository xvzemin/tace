.. _user-guide:

Tutorials
=========

TACE builds models in `PyTorch <https://pytorch.org/>`__,
trains them with `Lightning <https://lightning.ai/docs/pytorch/stable/>`__
and reads YAML configurations through `Hydra <https://hydra.cc/>`__
and `OmegaConf <https://omegaconf.readthedocs.io/>`__.

You can find examples for every workflow in the
`examples/ <https://github.com/xvzemin/tace/tree/main/examples>`__ directory.
Run each training example from the directory containing its YAML file.

.. tip::

   Fine-tuning often yields much lower MAE and RMSE than training from scratch,
   but the model can retain biases from pretraining. **Test both models in
   your application.** 

   TACE prioritizes accuracy and extrapolation. Distillation for faster MD
   is planned for a future release.

.. only:: html

   .. container:: tace-route-map

      .. image:: /_static/training.svg
         :class: training dark-light
         :alt: Training. Choose or combine FullFT, FreezeFT, LoRAFT and DoRAFT.
               For short-range training from scratch,
               try 2 layers with correlation=3 or at least 3 layers with
               correlation=2. Long-range training is being refactored.
               Distillation is not yet supported.

.. only:: not html

   **Training**

   * **Finetune.** Choose or combine FullFT, FreezeFT, LoRAFT and DoRAFT.
   * **From Scratch.** For short-range models, try 2 layers with
     ``correlation=3`` or at least 3 layers with ``correlation=2``.
     Long-range training is being refactored.
   * **Distillation.** Not yet supported.

.. tip::

   Choose the inference engine that best fits your workflow.

.. only:: html

   .. container:: tace-route-map

      .. image:: /_static/inference.svg
         :class: inference dark-light
         :alt: Inference. ASE is the first choice for non-batched workflows.
               TorchSim automatically sizes batches with one worker per GPU.
               LAMMPS splits one MD simulation across GPUs. NVIDIA ALCHEMI
               Toolkit supports multi-GPU batch and long-range
               electrostatics. OpenMM supports full ML and hybrid ML/MM
               simulations via OpenMM-ML.

.. only:: not html

   **Inference**

   * **ASE:** First choice for non-batched workflows.
   * **TorchSim:** Automatic batch sizing with one worker per GPU.
   * **LAMMPS:** Multi-GPU MD with MPI.
   * **NVIDIA ALCHEMI Toolkit:** Multi-GPU batch and long-range electrostatics.
   * **OpenMM:** Full ML or hybrid ML/MM simulations via OpenMM-ML.

.. toctree::
   :maxdepth: 1
   :caption: Using pretrained models

   foundation

.. toctree::
   :maxdepth: 1
   :caption: Training models

   training/index
   training/large_scale
   Fine-tuning <training/fine_tuning>
   Checkpoints and export <training/checkpoints>
   Basis conversion <training/conversion>

.. toctree::
   :maxdepth: 1
   :caption: Acceleration and deployment

   deployment/acceleration
   deployment/ase
   deployment/torchsim
   deployment/lammps
   deployment/nvalchemi
   deployment/openmm

.. toctree::
   :maxdepth: 1
   :caption: Extensions

   mTACE <extensions/mtace>
   HIP-TACE <extensions/hip_tace>

.. toctree::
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
