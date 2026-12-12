# EquivariantX examples

Run these modules from an installed checkout. Both write CSVs, a vector PDF
and a PNG without a display, LaTeX installation, dataset download or TACE model.

## Tensor-product speed

**Compare at fixed architecture before drawing model-level conclusions.**
The exact suite checks the same map. The families suite compares different
maps at the same maximum degree and channel count, not at matched parameter
counts or accuracy. Timing a binary TP alone excludes node reuse, radial
fusion and graph reduction. Timing one interaction still excludes the rest of
the model and the cost of obtaining a given prediction or force accuracy.

| Suite | Full interaction | Binary tensor product |
| --- | --- | --- |
| Exact CGTP | CGTP, ICTP, ICTD, O(2)-CGTP and Wigner-6j CGTP against an explicit e3nn convolution | The same five against an e3nn TP, with two independent random tensors |
| Tetris families | CGTP, ICTD, O(2)-CGTP, O(2)-Linear, Gaunt TP and matrix TP | CGTP, ICTD, native planar O(2) TP, Gaunt TP and matrix TP |

```bash
python -m equivariantx.examples.benchmark
python -m equivariantx.examples.benchmark --methods o2_cgtp o2_linear --workloads conv
python -m equivariantx.examples.benchmark --device cpu --lmax 1 2 --channels 4 --nodes 16 --neighbors 4 --batch 8
python -m equivariantx.examples.benchmark --device cuda --backend torch --stages forward fb fdb
```

The full interaction times **linear up → gather → edge operator → scatter
sum → linear down**, including the final radial map and angular evaluation.
Each exact method keeps a separate channel block per allowed CGTP path
through scatter. Linear down mixes all paths of the same irrep. The node
irreps have both parities. Each edge has one natural-parity harmonic per degree.

ICTP and ICTD take and return full symmetric traceless Cartesian tensors.
ICTP removes traces on each edge. ICTD projects after linear down, including
the final projection in the timing. The other exact methods use spherical
node coordinates. Input construction and conversion of the e3nn reference
are outside the timing, as are the graph, vectors and eight radial inputs.
The graph has exactly `nodes × neighbors` directed edges.

The binary suite has no graph, linears or radial MLP. Both inputs have
independent coefficients in every component of their respective irreps.
By default both have `--channels` copies and couple matching channels
(`uuu`). Use `--rhs-channels 1` to share one right tensor across left
channels (`uvu`). The spherical right input has natural-parity blocks but
is **not** the harmonics of a single vector. Cartesian operands are supplied
in native STF storage; input/output basis conversion is outside the raw TP
timing. Each method's internal work remains inside:

- **ICTP / ICTD:** same CG map after the change of basis, different storage,
  contraction and projection schedules.
- **O(2)-CGTP:** aligned evaluation of the same spherical CGTP. One harmonic
  direction suffices in a convolution. For an arbitrary right input, a fixed
  quadrature integrates through degree `2L`.
  At each degree it resolves the identity as a weighted sum of real harmonic
  outer products. Frame and analysis matrices are static; computing the
  input-dependent amplitudes, aligned products and their sum is timed.
- **Wigner 6j:** the public recoupling operator normally takes three tensors.
  Fixing the third to the unit `0e` gives precisely the binary CGTP; matching
  channels are batched for the native `uvu` interface. This measures that
  specialization, **not** the benefit of recoupling a genuine third input.
- **O(2)-Linear:** the `uv_o2` operator restricts the source feature to the
  local frame, weights each irrep copy radially and applies one O(2) Linear.
  It rotates back and sums at targets. The benchmark uses
  `UvO2TensorProductConv(..., use_target=False)`: no target feature or gate.
  The same operator concatenates both endpoints with `use_target=True` (the default).
- **O(2), GTP, MTP:** the binary O(2) tensor product acts on two arbitrary
  planar tensors. O(2)-Linear is not a binary TP and is not timed as one.
  Gaunt omits odd `l1+l2+lout` couplings. Matrix factors tie CG path weights.
  Matching `L` and channel count does not equalize these workloads.

`results/eqx/benchmark/timings.csv` records median synchronized wall time
in ms, device, dimensions, path count, weight counts and maximum absolute error for
exact methods. Construction, numerical checks and warmup are excluded.
`fb` includes forward and the input VJP of the mean-square output; `fdb`
also includes a second input derivative. For convolution the differentiable
inputs are node features, vectors and precomputed radial features, not model
parameters. There is one four-panel figure per requested stage.

## Tetris classification

```bash
python -m equivariantx.examples.tetris
python -m equivariantx.examples.tetris --interaction o2_cgtp o2_linear --product mtp
python -m equivariantx.examples.tetris --interaction cgtp ictd o2_cgtp o2_linear gtp mtp --product cgtp ictd o2 gtp mtp --seeds 0 1 2
```

The network embeds a single atom type into even scalars, repeats
`interaction → node product`, then pools a parity-aware graph readout.
The interaction uses nearest-neighbour directed edges. Each node product
couples two learned projections at the same atom. For an O(2) node product
there is no preferred bond axis: it restricts the two features to local
frames, applies a planar bilinear TP, rotates back and averages over an
input-independent sphere rule exact through `3L`. This is distinct from
both the native planar TP timing and the source-only UV interaction.

By default each interaction uses its matching product; O(2)-CGTP and
O(2)-Linear both use the O(2) product. Specifying both options runs their
Cartesian product (six interactions by five products for the full grid).
Train on seven shapes with independent proper
rotations; evaluate all eight at held-out orientations, including the
unseen enantiomer. The two mirror shapes have opposite odd-scalar targets,
the six remaining targets are even. Accuracy requires a unique nearest
target: a numerical tie between mirror classes counts as neither class,
not a correct prediction of whichever label appears first. The CSVs also
report the ambiguous fraction, seven-component rounded accuracy and
held-out mirror accuracy. This is a symmetry diagnostic, not an MLIP accuracy benchmark.

`results/eqx/tetris/` contains `learning_curves.csv`, `classification.csv`
and `tetris.{png,pdf}` with the eight shapes, learning curves and the
interaction/product accuracy matrix. A dash means the pair was not trained.
Each learning curve shows the mean accuracy over seeds. For more than eight
pairs, each line averages over both products and seeds for one interaction.
The matrix always reports each pair separately, averaged only over seeds.
Pass `--output PATH` to either example to select another directory. To
redraw the figures from its CSV files without rerunning the experiment,
pass `--plot-only --output PATH`.
