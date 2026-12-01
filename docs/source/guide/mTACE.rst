mTACE: train magnetic potentials
================================

First :doc:`download CrN or Fe-DeepSpin </start/data>`.
From the repository root, train a **non-SOC** (no spin–orbit coupling) model
on CrN:

.. code-block:: bash

   cd example/train/mTACE
   tace-train -cn nosoc_o2_mtace.yaml

For a **SOC** model on Fe-DeepSpin, install the
`time-reversal e3nn branch <https://github.com/xvzemin/e3nn/tree/time-reversal>`__
and run in the same configuration directory:

.. code-block:: bash

   pip install --force-reinstall --no-deps "e3nn @ git+https://github.com/xvzemin/e3nn.git@time-reversal"
   tace-train -cn soc_o2_mtace.yaml

Use ``soc_w6j_mtace.yaml`` for the Wigner-6j SOC variant. Keep the
`magnetic YAMLs <https://github.com/xvzemin/tace/tree/main/example/train/mTACE>`__
together with their sibling ``TACE`` directory when copying them.

Supply ``initial_noncollinear_magmoms`` as one three-component vector per
atom, including for collinear data. If there are no magnetic-force labels,
remove the corresponding losses and metrics. See :doc:`magnetic_relax`
for relaxation and :ref:`magnetic-symmetries` for the distinction.
