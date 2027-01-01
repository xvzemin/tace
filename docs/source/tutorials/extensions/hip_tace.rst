HIP-TACE: train direct Hessians
===============================

HIP-TACE predicts ``direct_hessian`` directly, without differentiating
energy or forces. First :ref:`download HORM <dataset-downloads>`. Then run from
the repository root:

.. code-block:: bash

   cd examples/train/HIP-TACE
   tace-train -cn hip-tace.yaml

:download:`examples/train/HIP-TACE/hip-tace.yaml <../../../../examples/train/HIP-TACE/hip-tace.yaml>`
inherits :download:`examples/train/TACE/tace.yaml <../../../../examples/train/TACE/tace.yaml>`
and trains on energy, forces and direct Hessians.
The output contains one ``(3, 3)`` block for every
ordered atom pair. See :doc:`/tutorials/reference/properties` for accepted label
formats. Both training and inference project the prediction so that each
atom's blocks sum to zero over all partner atoms (the translational acoustic
sum rule). The projection can give nonzero blocks outside the pair cutoff.
It does not make the prediction an energy derivative.

To recover the matrix and check the sum rule for one structure:

.. code-block:: python

   blocks = blocks.reshape(N, N, 3, 3)
   matrix = blocks.permute(0, 2, 1, 3).reshape(3 * N, 3 * N)
   print(blocks.sum(dim=1).abs().max())  # eV/Å², zero up to roundoff

.. figure:: /figures/horm_hessian.png
   :alt: HORM reference Hessian with the off-diagonal block for atoms zero and one enlarged.
   :width: 85%

   Reference Hessian (eV/Å²) of C₆H₈O, structure 0 in the
   `authors' HORM sample <https://github.com/deepprinciple/HORM/blob/3b8e148e9273f579b7fc7d4fe3703b5fd3dadd8e/data/sample_100.lmdb>`__.
   The outlined block couples atoms 0 and 1. This is a label, not a HIP-TACE prediction.

To inspect the first structure in your downloaded HORM training set, run
:download:`examples/train/HIP-TACE/plot_hessian.py <../../../../examples/train/HIP-TACE/plot_hessian.py>`
from the same example directory:

.. code-block:: bash

   python plot_hessian.py ~/dataset/HORM/train.db

Please cite
`HIP: Hessian Interatomic Potentials without derivatives
<https://arxiv.org/abs/2509.21624>`_.

.. dropdown:: BibTeX

   .. code-block:: bibtex

      @misc{burger2025hiphessian,
        title = {{HIP}: Hessian Interatomic Potentials without derivatives},
        author = {Andreas Burger and Luca Thiede and Nikolaj R{\o}nne and
                  Varinia Bernales and Nandita Vijaykumar and Tejs Vegge and
                  Arghya Bhowmik and Alan Aspuru-Guzik},
        year = {2025},
        eprint = {2509.21624},
        archivePrefix = {arXiv},
        primaryClass = {cs.LG},
        url = {https://arxiv.org/abs/2509.21624}
      }
