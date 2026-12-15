TACE-LES: train long-range interactions
=======================================

TACE includes its own latent multipole Ewald solver; no additional LES package
is required. Start with the
`TACE-LES YAML <https://github.com/xvzemin/tace/blob/main/examples/train/TACE-LES/tace-les.yaml>`__:

.. code-block:: bash

   cd examples/train/TACE-LES
   tace-train -cn tace-les.yaml

The example inherits the BaTiO3 dataset from the base YAML. Keep energy in
``loss.loss_property``. To include permanent multipoles and induced dipoles:

.. code-block:: yaml

   model:
     config:
       long_range:
         les:
           enable: true
           les_arguments:
             sigma: 1.0
             dl: 2.0
             remove_self_interaction: true
             use_dipole: true
             use_quad: true
             use_induced_dipole: true
             use_anisotropic_polarizability: true

Optional element reference charges and total-charge conservation are independent:

.. code-block:: yaml

   # Within model.config.long_range.les.les_arguments:
   use_charge_reference: true # use the built-in LES element references
   use_charge_conservation: true

The reference is added to the charge readout before conservation. If a batch
has no ``total_charge``, each structure is treated as neutral. When also using
``use_induced_charge``, set ``make_kappa_positive: true``.

The returned ``energy`` includes ``les_energy``; forces and stress differentiate
the total energy. ``node_energy`` contains the short-range contribution only.
``tace-train`` retains the LES contribution during energy, force and stress
training. Use eager execution for Born effective charges.

For the energy, response and Born effective charge equations, see
:doc:`/model/les`.

Configuration
-------------

Set ``model.config.long_range.les.enable: true``. Within ``les_arguments``,
``sigma``, ``dl``, ``remove_self_interaction`` and ``is_periodic`` configure the
:ref:§Ewald solver <les-solver>§. Reciprocal integer bounds are derived from each cell; there is
no fixed ``N_max``. Input PBC flags take precedence over ``is_periodic``.
Each structure must be fully periodic or fully isolated. Both may occur in
one batch; zero-cell isolated atoms and molecules are supported.

The following flags select TACE readouts and default to ``false``:

.. list-table::
   :header-rows: 1

   * - Option
     - Quantity
   * - ``use_dipole``
     - Permanent Cartesian dipole.
   * - ``use_quad``
     - Permanent symmetric traceless quadrupole.
   * - ``use_induced_charge``
     - Inverse hardness for a one-step charge response.
   * - ``use_induced_dipole``
     - Scalar polarizability for a one-step dipole response.
   * - ``use_anisotropic_polarizability``
     - Add a rank-two polarizability when induced dipoles are enabled.
   * - ``make_kappa_positive``
     - Square the inverse-hardness readout.
   * - ``make_alpha_positive``
     - Square the scalar polarizability, or form ``A @ A.T`` for a tensor.

Permanent moments are scaled by 0.1 and response coefficients by 0.01 before
optional positive parameterization. The solver uses FP64 electrostatics and
accepts FP32 or FP64 inputs.

``use_charge_reference`` is a boolean switch, default ``false``. Enabling it uses
LES's built-in ``FixedCharges`` element references (Z = 1,...,118), with the
default factor 0.5; no manual dictionary is needed. For example, H, C and O
receive +0.5, +2 and -1 respectively. The
`reference table <https://github.com/ChengUCB/les/blob/35b971a650cf30adb84fef7138761e81aa47b3a2/src/les/module/fixedcharges.py>`__
is included locally. Values are added after scaling the charge readout and
stored as fixed FP64 buffers in the model. The network learns the residual.

``use_charge_conservation`` defaults to ``false``. When enabled, each structure's
charges are shifted uniformly to sum to its ``total_charge`` input, shape
``[G]``. An absent input means zero. Reference charges are added before this
projection. With induced charges, the response has zero net charge and uses
the inverse-hardness-weighted mean potential. This requires nonnegative
inverse hardness; enable ``make_kappa_positive`` for a learned induced-charge
head. An all-zero inverse hardness gives zero response.

Outputs
-------

An enabled model adds these entries to the output dictionary:

.. list-table::
   :header-rows: 1

   * - Key
     - Shape and meaning
   * - ``les_energy``
     - ``[G]``; included in total ``energy``.
   * - ``les_latent_charges``
     - ``[N]``; permanent plus induced charge.
   * - ``les_latent_dipoles``
     - ``[N,3]``; permanent plus induced dipole, or ``None``.
   * - ``les_latent_quads``
     - ``[N,3,3]``; permanent quadrupole, or ``None``.
   * - ``les_latent_alphas``
     - ``[N]`` or ``[N,3,3]``; polarizability, or ``None``.
   * - ``les_latent_kappas``
     - ``[N]``; inverse hardness, or ``None``.
   * - ``les_born_effective_charges``
     - ``None`` unless enabled. ``[N,3,3]`` for charge only; otherwise
       ``[N,2,3,3]`` separates charge and dipole contributions.

Electric fields have shape ``[G,3]``. Each graph uses its own field. The
energy includes permanent-field coupling and the one-step response to the
combined internal and external field. Periodic field energies refer to the
polarization branch specified by the input coordinates.

BECs require autograd-enabled positions. Enable ``compute_bec`` in
``les_arguments`` or on ``model.readout_fn.les.les``. ``remove_mean`` and
``epsilon_factor`` apply to BECs only. Set the solver's ``bec_output_index``
to 0, 1 or 2 to select a polarization component.

Live compilation and joint energy, force and stress training accept prepared
per-structure Ewald topology, including with :ref:`automatic execution planning
<execution-plans>`. Born effective charges require eager execution. Frozen inference
``.pt2`` and LAMMPS deployment do not provide the required topology inputs.
