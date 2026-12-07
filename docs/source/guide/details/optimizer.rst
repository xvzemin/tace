optimizer
=========

Set ``optimizer._target_`` to the optimizer class and supply its arguments,
such as ``lr`` and ``weight_decay``. The base configuration uses
`AdamW <https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html>`__.
For the hybrid Muon configuration, see the
`3BPA example <https://github.com/xvzemin/tace/blob/main/examples/train/benchmark/3BPA/o3_muon.yaml>`__.

.. yaml-config:: ../../../../examples/train/TACE/tace.yaml
   :path: optimizer
