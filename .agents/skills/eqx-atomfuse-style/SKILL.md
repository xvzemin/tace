---
name: eqx-atomfuse-style
description: Write or review code, API docstrings, examples and library documentation for EquivariantX (EQX) and AtomFuse, including generic operators, model-specific execution plans and deployment adapters.
---

# EquivariantX and AtomFuse style

Start Python modules in `equivariantx` and `atomfuse` with a short docstring stating what the module provides. For tests, name the behavior under test. Do not add a TACE author/license banner. Use a brief comment in native sources and retain upstream notices.

Use PascalCase for classes, snake_case for functions, arguments and files, and uppercase for fixed policy constants. Give shared helpers descriptive names without a leading underscore. Reserve a leading underscore for private details and required protocol hooks.

## Place the implementation

- In [EquivariantX](../../../equivariantx/), put a public operator in the space that owns its mathematics: `o3`, `o2`, `co3` or `co2`. Put shared neural-network layers in `nn` and reusable kernel implementations and registration in `ops`.
- Give equivalent operators the same class name and argument order across spaces. Use `irreps_in`, `irreps_out`, `instructions` and `weight` where these concepts apply. Use `source` and `target` for layout changes. Do not equate a layout permutation with a change of basis.
- Keep one public operator interface for reference and optimized implementations. Reuse the EQX backend resolver and operator registration. Do not import a CUDA extension to run the torch path or expose tiling and launch details as public arguments.
- Put model-specific schedules and fusion in [AtomFuse](../../../atomfuse/). Keep the architecture separate from its ASE, AOTI or ML-IAP deployment target. Importing AtomFuse or inspecting a plan does not require CUDA; when executing a CUDA-only plan, report unsupported devices or configurations explicitly.

## Document the public contract

Use the same e3nn-style docstrings in both libraries. Start with one sentence saying what an operator computes or what a plan or adapter does. Use underlined `Parameters`, `Returns` where applicable, and `Examples`. Document constructor arguments on the class and call inputs and outputs on the method. Do not document `self`, add a `Returns` section to a constructor, or backfill unrelated helpers.

- Give every public parameter a type and a purpose. For tensors, state trailing axes, layout and batch dimensions. Mention parity, normalization, external weight ordering or dtype only where they affect the result.
- Give a runnable CPU example for public operations that support it. For CUDA-only plan execution, name the device and show the actual CUDA call. Include required imports, the smallest meaningful input and an observable result. Inherit a shared contract rather than copying identical docstrings across spaces.
- Use the same style in library guides: name the required inputs and runtime, show a public call, then show how to check the result. Keep the README for installation, one first computation and API links. Keep physical motivation, derivations and benchmarks outside docstrings.
- Change a user-facing page on request or when instructions would otherwise be wrong or incomplete. Prefer the existing page; do not duplicate API docstrings, announce internal changes or link contributor skills there.

## Verify a change

- **EQX operator:** compare the optimized path against the reference using identical inputs and weights. Check layout, independent paths and gradients. For symmetry changes, check reflections as well as rotations, and time reversal for time-labelled representations. Exercise higher derivatives for differentiable kernels and the compiled path for registered operators. Test CPU independently and compare CUDA when available.
- **AtomFuse plan or adapter:** compare against the unfused model with identical weights, structures, precision and requested outputs. For an interatomic potential, check energy, forces and stress when applicable. Exercise the deployment target that changed; eager execution alone does not establish AOTI or ML-IAP support.
- Measure runtime and peak memory on the same workload before claiming an improvement. Report operator measurements as operator results and model measurements as end-to-end results.
