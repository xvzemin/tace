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
Use ``tace-train`` for ordinary or live-compiled energy, force and stress
training. For a matching OAM-XL-v2 training configuration, ``tace-fast-train``
retains the LES contribution. Use eager execution for Born effective charges.

See :doc:`/reference/les` for options and output shapes, and
:doc:`/concepts/les` for the underlying equations.
