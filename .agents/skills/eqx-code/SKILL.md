---
name: eqx-code
description: Implement, review and document EquivariantX operators, layouts, kernels and their public interfaces in the four representation spaces.
---

# EquivariantX code

Start Python modules in `equivariantx` and `equivariantx_foundation` with a short docstring stating what the module provides. For tests, name the behavior under test. Do not add a TACE author/license banner. Use a brief comment in native sources and retain upstream notices.

## Define the operator

- Put a public operator in the space that owns its mathematics: `o3`, `o2`, `co3` or `co2`. Put shared neural-network layers in `nn` and reusable kernel implementations and registration in `ops`. Keep model-specific execution outside the operator library.
- Give equivalent operators the same class name and argument order across spaces. Use `irreps_in`, `irreps_out`, `instructions` and `weight` where these concepts apply. Use `source` and `target` for layout changes. Do not equate a layout permutation with a change of basis.
- Use PascalCase for classes, snake_case for functions, arguments and files, and uppercase for fixed policy constants. Give helpers used across modules ordinary descriptive names. Reserve a leading underscore for genuinely private implementation details and required protocol hooks.
- Keep one public interface for the reference and optimized implementations. Use the existing backend resolver and operator registration. Do not import a CUDA extension to run the torch path or expose tiling and launch details as public arguments.

## Document the public contract

Start a docstring with one sentence saying what the operator computes. Use underlined `Parameters`, `Returns` and `Examples` sections. For a class, document constructor arguments on the class; document tensor inputs and outputs on its call method. Do not document `self` or add a `Returns` section to a constructor.

- Give every public parameter a type and a purpose. For tensors, state trailing axes, layout and batch dimensions. Mention parity, normalization, external weight ordering or dtype only where they affect the result.
- Give at least one runnable CPU example for a public operation. Import what the example uses, construct the smallest meaningful input and show a deterministic value, shape or inverse. Inherit a shared contract rather than copying an identical docstring into each space.
- Keep the README for installation, one first computation and links to the API. Put physical motivation, derivations and performance measurements outside docstrings.
- Adding or removing an operator does not by itself warrant a README or guide edit. Check the code, API docstrings and guides first. Update a user-facing page only on request or when users would otherwise have incorrect instructions or miss a necessary step. Prefer the existing reference over a new page. Do not duplicate API docstrings, announce internal changes or link contributor skills there.

## Verify a change

Compare the optimized path against the reference with identical inputs and weights. Check output layout, independent paths and gradients. For a symmetry-sensitive change, test a reflection as well as a rotation; include time reversal for time-labelled representations. For differentiable kernels, exercise higher derivatives; for a registered operator, exercise its compiled path. Run CPU tests independently of CUDA and compare CUDA when available. Measure speed and memory before claiming an improvement.
