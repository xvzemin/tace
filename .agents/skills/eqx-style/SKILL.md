---
name: eqx-style
description: Write or review code, API docstrings, examples and library documentation for EquivariantX (EQX) operators, kernels and backends.
---

# EquivariantX style

Omit module-level docstrings by default, including in tests, examples and package initializers. Keep copyright, license and attribution notices intact. Use a module docstring only when a tool requires it. Put CLI help on the parser and API documentation on the relevant class or function. Do not replace a redundant file summary with a comment.

Name tests for the behavior under test. Do not add a TACE author/license banner to EquivariantX. Keep native-source comments only where they explain a non-obvious constraint.

Use PascalCase for classes, snake_case for functions, arguments and files, and uppercase for fixed policy constants. Give shared helpers descriptive names without a leading underscore. Reserve a leading underscore for private details and required protocol hooks.

## Cross-platform support

- Keep installation, imports and the core PyTorch CPU path working on Linux, Windows and macOS. macOS requires Apple silicon and native `arm64` Python. Intel Macs are not supported.
- Prefer the Python standard library. Require only dependencies available on all three platforms. Keep platform-specific libraries and build tools optional and load them only when using the corresponding backend.
- Use `pathlib.Path` to build and compare filesystem paths in code and tests. Check path components or use `Path.match()` instead of comparing strings with hard-coded separators. Keep URL and archive member names in POSIX form.
- Run shared CPU tests on all three platforms in CI. Gate only tests that require an unavailable capability; do not skip a platform to hide a portability failure.

## Place the implementation

- In [EquivariantX](../../../equivariantx/), put a public operator in the space that owns its mathematics: `o3`, `o2`, `co3` or `co2`. Put shared neural-network layers in `nn` and reusable kernel implementations and registration in `ops`.
- Give equivalent operators the same class name and argument order across spaces. Use `irreps_in`, `irreps_out`, `instructions` and `weight` where these concepts apply. Use `source` and `target` for layout changes. Do not equate a layout permutation with a change of basis.
- Keep one public operator interface for reference and optimized implementations. Reuse the EQX backend resolver and operator registration. Do not import a CUDA extension to run the torch path or expose tiling and launch details as public arguments.
- Require IEEE FP32, TF32 and FP64 throughout every operator, partial fusion and whole-model CUDA path, including derivatives. TF32 permits accelerated FP32 matrix products on supported hardware; it is not a tensor dtype. Keep other FP32 arithmetic and FP64 operands intact. Specialize kernels for their operand types and key precision-dependent plans and captures by the effective policy.

## Document the public contract

Use the same e3nn-style docstrings in both libraries. Start with one sentence saying what an operator computes or what a plan or adapter does. Use underlined `Parameters`, `Returns` where applicable, and `Examples`. Document constructor arguments on the class and call inputs and outputs on the method. Do not document `self`, add a `Returns` section to a constructor, or backfill unrelated helpers.

- Give every public parameter a type and a purpose. For tensors, state trailing axes, layout and batch dimensions. Mention parity, normalization, external weight ordering or dtype only where they affect the result.
- Give a runnable CPU example for public operations that support it. For CUDA-only plan execution, name the device and show the actual CUDA call. Include required imports, the smallest meaningful input and an observable result. Inherit a shared contract rather than copying identical docstrings across spaces.
- Use the same style in library guides: name the required inputs and runtime, show a public call, then show how to check the result. Keep the README for installation, one first computation and API links. Keep physical motivation, derivations and benchmarks outside docstrings.
- Change a user-facing page on request or when instructions would otherwise be wrong or incomplete. Prefer the existing page; do not duplicate API docstrings, announce internal changes or link contributor skills there.

## Verify a change

- **EQX operator:** compare the optimized path against the reference using identical inputs and weights. Check layout, independent paths and gradients. For symmetry changes, check reflections as well as rotations, and time reversal for time-labelled representations. Exercise higher derivatives for differentiable kernels and the compiled path for registered operators. Test CPU independently and compare CUDA when available.
- Exercise all three precision modes on CUDA and verify the selected implementation, not just the output dtype. Measure runtime and peak memory on the same workload before claiming an improvement. Report operator measurements as operator results and model measurements as end-to-end results.
