---
name: tace-style
description: Write or review TACE code, API docstrings, examples and user documentation for models, data, training, inference and deployment.
metadata:
  tags: tace, documentation, sphinx
---

# TACE style

Use this style for TACE source, tests, examples and [user documentation](../../../docs/source/), including guides to using other libraries through TACE.

## Source file headers

Use this four-line header only for TACE package source files under `tace/`. Do not add it to tests, examples, documentation or repository tooling. Each divider is exactly 80 `#` characters.

```python
################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
```

Keep any shebang or encoding declaration first. Use the language's comment syntax outside Python. Preserve upstream authors, licenses and notices for adapted code.

## Execution plans

Keep TACE-specific planning, fusion, compilation and deployment in [tace/execution](../../../tace/execution/). Match the live model and requested outputs, not a checkpoint name. Keep reusable equivariant operators in EQX. Preserve ordinary execution on unsupported devices.

Compare against the native model with identical weights, structures, precision and requested outputs. Check forces, stress and training gradients where applicable. Exercise the target that changed. Verify speed and peak memory on the same workload.

## Write the interface

- Use PascalCase for classes, snake_case for files, functions and arguments, and uppercase for fixed policy constants. Do not prefix shared names with an underscore. Keep a leading underscore for private details, required hooks such as `_load_from_state_dict`, and reserved configuration keys.
- Use existing configuration names, shapes, units and return types. Merge defaults before validation. Reject conflicting options explicitly; do not silently rewrite them. Keep internal implementation choices off the public configuration.
- Give TACE components a short functional docstring. Add underlined `Parameters` or `Returns` only where shapes, units or behavior need clarification. Keep usage examples in the tutorials, not in TACE-specific docstrings. Only standalone components usable independently of TACE, such as `SimpleDDPStrategy`, may include a minimal `Examples` section. Update changed contracts without backfilling unrelated helpers.

## Protect released behavior

Treat a naming or documentation change as a numerical no-op. Preserve model defaults, parameter and buffer keys, initialization order and arithmetic. Keep necessary migration for released models in the loading path. Remove obsolete training options and their dedicated migration messages without adding aliases. Check TACE-OAM-7M, TACE-OAM-L and TECE-OAM-RRA-1.0 when touching shared model construction or loading.

Preserve these released model behaviors:

- With `scale_shift.all_atoms: false`, enabled scales and shifts are zeroed for a one-atom graph with no edges. This is not a per-node neighbor-count rule. For new training, use `all_atoms: true` to apply the same affine rule to every atom.
- `no_cutoff_density` omits the cutoff from the learned density denominator. It does not specify where the message itself is cut off. For new learned-density models use `density` with `radial_basis.apply_cutoff: false`.
- Preserve the released rotary attention phase. Its radial projection yields a scalar bias and a phase; the attention score also has a multiplicative scale. A general nonzero phase is not invariant under local reflections. For a new model requiring local O(2), choose an O(2) interaction.

Compare refactors using the same inputs and weights. Update affected imports, call sites, examples and tests together. For isolated-atom rules, test a one-atom graph without edges and a graph not subject to the exception. For a cutoff or reflection change, test that boundary or symmetry directly. Prefer the existing test file for the feature.

## Write user documentation

Give each page one job. Change a README or guide on request or when a user's instructions would otherwise be wrong or incomplete. Prefer the existing page. Keep implementation history and contributor skill links out of user documentation.

| Section | What the reader should find |
| --- | --- |
| [Installation](../../../docs/source/install/install.rst) | Device and PyTorch selection, installation, and a check of the selected runtime. Keep optional extras beside the task that needs them. |
| [Tutorials](../../../docs/source/guide/guide.rst) | Workflows from input to result. Start [ASE](../../../docs/source/guide/ase.rst) with a prediction and [Training](../../../docs/source/guide/training.rst) with a complete run. Keep training options under Training. |
| [Models](../../../docs/source/model/model.rst) | Architecture, mathematical definitions and the effect of model choices. Link to the relevant tutorial for commands. |
| [EquivariantX](../../../docs/source/equivariantx.rst) | Operator interfaces and runnable examples by representation space. Reuse the library's API sources. |

- Use these four top-level sections. Link the homepage directly to the relevant tutorials. Do not create separate Get Started, Quick Start or task-selection pages. Put related information in a subsection unless it needs a self-contained workflow or a substantial explanation.
- Keep the minimal example on the page that teaches the task. Follow it with options and advanced uses. Group related settings by YAML section and extract complete examples from the actual configuration with `yaml-config`. Link to the authoritative parameter description instead of repeating it.
- Start from the reader's input structure, model or config and working directory. Use one real [example configuration](../../../examples/train/) through the recipe. Distinguish bundled inputs from downloads, tagged releases from the current checkout, and CPU from CUDA only where the action differs. Link named datasets and methods to their primary sources.
- Show only the settings the reader changes. Connect each command's output to the next command's input and end with a check: validation metrics, an ASE energy and force shape, or LAMMPS `run 0`. A smoke test is not an accuracy measurement.
- Organize the homepage by task. Give each supported backend or engine a short installation subsection and same-page link; separate mutually exclusive CUDA wheels. Keep one canonical toctree parent per page and preserve anchors. Use tabs for alternatives, dropdowns for optional examples, and keep required steps visible. Place a Tip, Note or Important beside the action it qualifies, especially for units, data splits or atom-type order.
- Keep [Citation](../../../docs/source/reference/citation.rst) (what to cite and its BibTeX) separate from [Publications](../../../docs/source/reference/publications.rst) (works citing TACE). Deduplicate preprint and journal versions.
- Verify changed commands against the [entry points and extras](../../../pyproject.toml), CLI parser and [environment settings](../../../tace/utils/env.py). Compose the Hydra config from the directory shown and try the affected workflow in a temporary directory. For site changes, build Sphinx with warnings as errors and check changed links and anchors. State what could not be run.

For depth and pacing, see the [v0.2.4 tutorials](https://github.com/xvzemin/tace/tree/v0.2.4/docs/source/guide) and [installation guide](https://github.com/xvzemin/tace/tree/v0.2.4/docs/source/install). Verify their commands against the current checkout.
