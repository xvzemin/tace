.. _basis-conversion:

Spherical ↔ Cartesian basis conversion
======================================

Use ``convert_basis`` to switch between :doc:`spherical and Cartesian spaces
</models/representations>` without retraining. The atomic coordinates do not
change. Both representations must support the same coupling paths.

.. code-block:: python

   from tace import export_tace, load_tace
   from tace.checkpoint import convert_basis

   spherical = load_tace("TACE-OAM-L", device="cpu", dtype="float64")
   cartesian = convert_basis(spherical, basis="cartesian")
   export_tace(cartesian, "cartesian.pt")

   restored = convert_basis(cartesian, basis="spherical")

The result is an independent model. To convert your own model, replace
``"TACE-OAM-L"`` with a ``.pt`` or ``.ckpt`` path. Convert before
:ref:`compiling for inference <tace-export-tutorial>`.

``tace-convert-cgtp`` changes the convolution implementation, not the
representation space.
