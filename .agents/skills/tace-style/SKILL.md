---
name: tace-style
description: Write or review TACE code, API docstrings, examples and user documentation for models, data, training, inference and deployment.
metadata:
  tags: tace, documentation, sphinx
---

# TACE style

Use this style for TACE source, tests, examples and [user documentation](../../../docs/source/), including guides to using other libraries through TACE.

## Cross-platform support

- Keep installation, imports and the core PyTorch CPU path working on Linux, Windows and macOS. macOS requires Apple silicon and native `arm64` Python. Intel Macs are not supported.
- Prefer the Python standard library. Require only dependencies available on all three platforms. Keep platform-specific libraries and build tools optional and load them only when using the corresponding backend.
- Use `pathlib.Path` to build and compare filesystem paths in code and tests. Check path components or use `Path.match()` instead of comparing strings with hard-coded separators. Keep URL and archive member names in POSIX form.
- Run shared CPU tests on all three platforms in CI. Gate only tests that require an unavailable capability; do not skip a platform to hide a portability failure.

## Source file headers

Use this four-line header only for TACE package source files under `tace/`. Do not add it to tests, examples, documentation or repository tooling. Each divider is exactly 80 `#` characters.

```python
################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
```

Keep any shebang or encoding declaration first. Use the language's comment syntax outside Python. Preserve upstream authors, licenses and notices for adapted code.

Omit module-level docstrings by default, including in tests, examples and package initializers. Keep copyright, license and attribution notices intact. Use a module docstring only when a tool requires it. Put CLI help on the parser and API documentation on the relevant class or function. Do not replace a redundant file summary with a comment.

## Execution plans

Keep TACE-specific planning, fusion, compilation and deployment in [tace/execution](../../../tace/execution/). Match the live model and requested outputs, not a checkpoint name. Keep reusable equivariant operators in EQX. Preserve ordinary execution on unsupported devices.

Require IEEE FP32, TF32 and FP64 for every TACE operator, partial fusion and whole-model CUDA program, in training and inference. TF32 changes eligible FP32 matrix products, not storage or geometry. Never narrow FP64, enable reduced precision implicitly or reuse a capture under a different policy.

Choose precision when building from weights. Keep it fixed after export and restore the caller's settings after inference.

Compare each mode against the native model with identical weights, structures and requested outputs. Check forces, stress and training gradients where applicable. Verify the actual kernel or model schedule, including after export and replay: an eager fallback is not a fused test. Measure speed and peak memory on the same workload.

## Write the interface

- Use PascalCase for classes, snake_case for files, functions and arguments, and uppercase for fixed policy constants. Do not prefix shared names with an underscore. Keep a leading underscore for private details, required hooks such as `_load_from_state_dict`, and reserved configuration keys.
- Use existing configuration names, shapes, units and return types. Merge defaults before validation. Reject conflicting options explicitly; do not silently rewrite them. Keep internal implementation choices off the public configuration.
- Give TACE components a short functional docstring. Add underlined `Parameters` or `Returns` only where shapes, units or behavior need clarification. Keep usage examples in the tutorials, not in TACE-specific docstrings. Only standalone components usable independently of TACE, such as `SimpleDDPStrategy`, may include a minimal `Examples` section. Update changed contracts without backfilling unrelated helpers.

## Protect released behavior

Treat naming and documentation changes as numerical no-ops. Preserve initialization order and arithmetic. Across TACE and EQX, keep strict weight loading and numerical behavior for released and actively used foundation models. Verify their actual checkpoints and confine necessary conversions to weight loading.

Do not maintain old serialized modules, compiled exports or obsolete training formats with class aliases, missing-attribute fallbacks or migration tests. Check export and reload within the current version. For shared model or loading changes, compare the OAM and OMat24 weights of all three architectures (7M, L and TECE-RRA) before and after the change.

Preserve these released model behaviors:

- With `scale_shift.all_atoms: false`, enabled scales and shifts are zeroed for a one-atom graph with no edges. This is not a per-node neighbor-count rule. For new training, use `all_atoms: true` to apply the same affine rule to every atom.
- `no_cutoff_density` omits the cutoff from the learned density denominator. It does not specify where the message itself is cut off. For new learned-density models use `density` with `radial_basis.apply_cutoff: false`.
- Preserve the released rotary attention phase. Its radial projection yields a scalar bias and a phase; the attention score also has a multiplicative scale. A general nonzero phase is not invariant under local reflections. For a new model requiring local O(2), choose an O(2) interaction.

Compare refactors using the same inputs and weights. Update affected imports, call sites, examples and tests together. For isolated-atom rules, test a one-atom graph without edges and a graph not subject to the exception. For a cutoff or reflection change, test that boundary or symmetry directly. Prefer the existing test file for the feature.

## Write user documentation

Give each page one job. Change a README or guide on request or when a user's instructions would otherwise be wrong or incomplete. Prefer the existing page. Keep implementation history and contributor skill links out of user documentation.

| Section | What the reader should find |
| --- | --- |
| [Installation](../../../docs/source/installation/index.rst) | Device and PyTorch selection, installation, and a check of the selected runtime. Keep optional extras beside the task that needs them. |
| [Tutorials](../../../docs/source/tutorials/index.rst) | Workflows from input to result. Start [ASE](../../../docs/source/tutorials/deployment/ase.rst) with a prediction and [Training](../../../docs/source/tutorials/training/index.rst) with a complete run. Keep training options under Training. |
| [Models](../../../docs/source/models/index.rst) | Architecture, mathematical definitions and the effect of model choices. Link to the relevant tutorial for commands. |
| [EquivariantX](../../../docs/source/equivariantx/index.rst) | Operator interfaces and runnable examples by representation space. Reuse the library's API sources. |

- Use these four top-level sections. Link the homepage directly to the relevant tutorials. Do not create separate Get Started, Quick Start or task-selection pages. Put related information in a subsection unless it needs a self-contained workflow or a substantial explanation.
- Keep the minimal example on the page that teaches the task. Follow it with options and advanced uses. Group related settings by YAML section and extract complete examples from the actual configuration with `yaml-config`. Link to the authoritative parameter description instead of repeating it.
- Start from the reader's input structure, model or config and working directory. Use one real [example configuration](../../../examples/train/) through the recipe. Distinguish bundled inputs from downloads, tagged releases from the current checkout, and CPU from CUDA only where the action differs. Link named datasets and methods to their primary sources.
- Show only the settings the reader changes. Connect each command's output to the next command's input and end with a check: validation metrics, an ASE energy and force shape, or LAMMPS `run 0`. A smoke test is not an accuracy measurement.
- Organize the homepage by task. Give each supported backend or engine a short installation subsection and same-page link; separate mutually exclusive CUDA wheels. Keep one canonical toctree parent per page and preserve anchors. Use tabs for alternatives, dropdowns for optional examples, and keep required steps visible. Place a Tip, Note or Important beside the action it qualifies, especially for units, data splits or atom-type order.
- Keep [Citation](../../../docs/source/tutorials/reference/citation.rst) focused on the four core papers and their BibTeX entries. Do not list works citing TACE.
- Verify changed commands against the [entry points and extras](../../../pyproject.toml), CLI parser and [environment settings](../../../tace/utils/env.py). Compose the Hydra config from the directory shown and try the affected workflow in a temporary directory. For site changes, build Sphinx with warnings as errors and check changed links and anchors. State what could not be run.

For depth and pacing, see the [v0.2.4 tutorials](https://github.com/xvzemin/tace/tree/v0.2.4/docs/source/guide) and [installation guide](https://github.com/xvzemin/tace/tree/v0.2.4/docs/source/install). Verify their commands against the current checkout.
