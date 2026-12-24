Conversion between spherical and Cartesian spaces
=================================================

Convert a trained potential between spherical and Cartesian spaces without
changing the atomic positions. Start from an eager TACE model loaded by name or from a
``.pt`` or ``.ckpt`` file. The architecture must have matching coupling paths
and trainable parameters in both representations. An exported ``.pt2``
package is not an input to conversion.

Convert and save
----------------

.. code-block:: python

   from tace.checkpoint import convert_basis
   from tace import export_tace, load_tace

   spherical = load_tace("TACE-OAM-7M", device="cpu", dtype="float64")
   cartesian = convert_basis(spherical, basis="cartesian")
   export_tace(cartesian, "cartesian.pt")

   # Reverse the conversion from the saved model.
   restored = load_tace("cartesian.pt", device="cpu", dtype="float64")
   spherical_copy = convert_basis(restored, basis="spherical")

Conversion returns an independent model. No retraining or refitting is needed.
Recreate the optimizer if you continue training. To compile for deployment,
export the converted eager model using :doc:`checkpoint`.

At degree 2, both spaces have five independent components. The change of
basis maps five spherical coefficients to a symmetric traceless Cartesian
matrix:

.. math::

   (S_{-2}, S_{-1}, S_0, S_1, S_2)
   \quad\longleftrightarrow\quad
   \begin{pmatrix} a & b & c \\ b & d & e \\ c & e & -a-d \end{pmatrix}.

Here :math:`a,\ldots,e` are linear combinations of the spherical coefficients.
The symmetry group does not change.

Check predictions
-----------------

Compare both models on the same geometry, at the same dtype and fidelity.
Displace one atom so the force comparison is not just between symmetry zeros.

.. code-block:: python

   import numpy as np
   from ase.build import bulk
   from tace.interface.ase import TACEAseCalc

   atoms = bulk("Si", "diamond", a=5.43)
   atoms.positions[0, 0] += 0.05

   def predict(model):
       atoms.calc = TACEAseCalc(model, device="cpu", dtype="float64")
       return atoms.get_potential_energy(), atoms.get_forces()

   energy, forces = predict(spherical)
   converted_energy, converted_forces = predict(restored)
   np.testing.assert_allclose(converted_energy, energy, atol=1e-7, rtol=0)
   np.testing.assert_allclose(converted_forces, forces, atol=1e-7, rtol=0)

Expect agreement within floating-point tolerance, not bitwise identity.
``tace-convert-cgtp`` only replaces the convolution implementation; it does
not convert the model's tensor representation. For example, to switch to
node-based solid harmonic convolution and back:

.. code-block:: bash

   tace-convert-cgtp -m model.pt --implementation w6j_cgtp
   tace-convert-cgtp -m model-converted.pt --implementation o3

For the distinction, see :doc:`/model/representations`.
