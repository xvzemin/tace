---
name: tace-code
description: Implement, review and document TACE model components, data and training interfaces, inference scripts, and released parameter-dictionary compatibility.
---

# TACE code

## Source file headers

Start TACE source files, including tests and runnable examples, with this four-line header. Each divider is exactly 80 `#` characters.

```python
################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
```

Keep any shebang or encoding declaration first. Use the language's comment syntax outside Python. Preserve upstream authors, licenses and notices for adapted code. EquivariantX and EquivariantX Foundation use module docstrings instead.

## Write the interface

- Use PascalCase for classes, snake_case for files, functions and arguments, and uppercase for fixed policy constants. Do not prefix shared names with an underscore. Keep a leading underscore for private details, required hooks such as `_load_from_state_dict`, and reserved configuration keys.
- Use existing configuration names, shapes, units and return types. Merge defaults before validation. Reject conflicting options explicitly; do not silently rewrite them. Keep internal implementation choices off the public configuration.
- When editing, moving or renaming an existing class, method or function, keep its existing docstring accurate. If it has no docstring, do not add one unless the user explicitly asks.
- Document new functionality. For new public classes, methods and functions, use e3nn-style docstrings: a one-line purpose, underlined `Parameters` and `Returns` where applicable, and a minimal runnable `Examples` section. Describe each argument, with tensor shapes and units where relevant. For new behavior in an otherwise undocumented function or method, comment the new logic rather than writing a docstring for the whole callable. Keep implementation history out of tutorials and docstrings.
- Adding or removing a feature does not by itself warrant a README or guide edit. Check the code, configuration reference and guides first. Update documentation only on request or when instructions would otherwise be wrong or incomplete. Prefer the relevant existing page; add one only if none fits. Keep internal change notes and skill links out of user-facing documentation.

## Protect released behavior

Treat a naming or documentation change as a numerical no-op. Keep configuration defaults, public keywords, parameter and buffer keys, initialization order and arithmetic unchanged. For released parameter dictionaries, keep necessary migration in the loading path; do not introduce speculative aliases. Check TACE-OAM-7M, TACE-OAM-L and TECE-OAM-RRA-1.0 when touching shared model construction or loading.

Preserve these released model behaviors:

- With `scale_shift.all_atoms: false`, enabled scales and shifts are zeroed for a one-atom graph with no edges. This is not a per-node neighbor-count rule. For new training, use `all_atoms: true` to apply the same affine rule to every atom.
- `no_cutoff_density` omits the cutoff from the learned density denominator. It does not specify where the message itself is cut off. For new learned-density models use `density` with `radial_basis.apply_cutoff: false`.
- Preserve the released rotary attention phase. Its radial projection yields a scalar bias and a phase; the attention score also has a multiplicative scale. A general nonzero phase is not invariant under local reflections. For a new model requiring local O(2), choose an O(2) interaction.

## Verify the change

Update the definition, imports, call sites, examples and relevant tests together. Compare old and new outputs using the same inputs and weights for a refactor. For isolated-atom rules include a single atom without edges and a graph not subject to the exception. For boundary or symmetry changes check the cutoff or reflection explicitly. Keep tests in the existing file for the affected feature.
