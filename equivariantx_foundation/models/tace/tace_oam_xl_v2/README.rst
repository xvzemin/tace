TACE-OAM-XL-v2
=============

Joint E/F/S training for the ten-layer, 128-channel OAM-v2 model with
``cgtp`` interactions, ``jn`` radial features with ``Attenuation``, and
``nl_cgtp`` products with directly projected path/channel gates,
``correlation=3`` and ``use_reduced_path=true``.
The source parameters, checkpoint names and training objective are preserved.

.. code-block:: bash

   tace-fast-train -cn tace.yaml

The command enables compilation, matrix weights and EQX regardless of
``TACE_USE_COMPILE``, ``TACE_USE_MATRIX_WEIGHT`` and ``TACE_USE_EQX``.
Other architectures use the general Foundation training plan.

For an already constructed CUDA adapter with matrix weights:

.. code-block:: python

   from equivariantx_foundation.models.tace.tace_oam_xl_v2 import TACEOAMXLV2

   model = TACEOAMXLV2.from_tace(source)
   predictions, loss = model.forward_loss(batch, loss_fn)
   loss.backward(inputs=tuple(model.parameters()))

Model tensors use FP32/FP64; FP32 GEMM may use TF32. Autocast and FP16/BF16
model intermediates are rejected. Upstream Muon precision is unchanged.

Component and optional TACE integration tests are in
``equivariantx_foundation/tests/test_tace_oam_xl_v2.py``.
