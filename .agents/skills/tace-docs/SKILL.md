---
name: tace-docs
description: Write, reorganize or review TACE installation guides, tutorials, model recipes and reference pages. Use for training, inference, representation conversion, export and simulation documentation.
metadata:
  tags: tace, documentation, sphinx
---

# Writing TACE documentation

Write the shortest **complete workflow**. A reader should know what they need, what to run, what the result is, and how to check it. Concise does not mean stopping at the first command.

## Give each page one job

| Section | What belongs here |
| --- | --- |
| [Installation](../../../docs/source/install/install.rst) | Choose a device and PyTorch build, install TACE, verify the selected runtime. Keep optional extras next to the task that needs them. |
| [Get Started](../../../docs/source/start/index.rst) | **Data first**: what one structure contains, what is predicted, what to download and where it lands. Then offer a first prediction or one complete training example on bundled data. |
| [User Guide](../../../docs/source/guide/guide.rst) | A repeatable task: bring your own data, train/evaluate/resume, fine-tune, [convert a model in either direction](../../../docs/source/guide/conversion.rst), accelerate/export, deploy, or train a model variant. Conversion is not a backend switch. |
| [Reference](../../../docs/source/reference/index.rst) | Exhaustive flags, environment variables, YAML fields, file formats, model options and API contracts. Document an operator's purpose, parameters and shapes, with a minimal runnable example. |
| [Concepts](../../../docs/source/concepts/index.rst) | Explain why a physical or mathematical distinction matters. Link back to the recipe where readers act on it. |
| [For Developers](../../../docs/source/development/index.rst) | Extension contracts, implementation details and their tests. Do not require these pages to run a model. |

On the homepage use a few task cards with action titles, not a card for each package. On the installation page, link task cards to sections on the same page. Give each supported acceleration backend and simulation engine its own short subsection: purpose, install or bundled status, activation when needed, and a link to usage. Separate mutually exclusive CUDA wheels. Give each page one canonical toctree parent. Cross-link it wherever the next step calls for it. Keep existing anchors when moving navigation.

Use a **Tip** for an actionable recommendation, a **Note** for a useful distinction, and **Important** when a wrong choice changes the result. Put it beside the affected command or setting instead of repeating it in the text. Use tabs for alternatives and dropdowns for optional examples; keep required steps visible.

Keep [Citation](../../../docs/source/reference/citation.rst) (which method to cite and its BibTeX) separate from [Publications](../../../docs/source/reference/publications.rst) (works citing the project papers). Deduplicate preprint and journal versions; link a citing paper to the reference that establishes the connection.

## Write and verify the recipe

1. **Start at the reader's starting point.** Name the input structure, model or config and working directory. Show a CPU path for first use when supported. Separate “already included” from “download first”. Link each named dataset, method or tool to its primary source.
2. **Use one real example through the whole page.** Link the nearest [runnable YAML](../../../example/train/); show only the nested keys, public environment switches and commands the reader changes. Distinguish tagged/PyPI features from the current checkout. Do not present an enabled default as a setup step. Add alternatives only where a choice changes the action (CPU/CUDA, fresh training/resume, eager/AOTI/ML-IAP).
3. **Show the handoff.** Name the checkpoint, split, output file or observable the previous step produces; use that very artifact in the next command. End with a check on the intended interface: validation metrics, an ASE energy and force shape, or LAMMPS `run 0`. Distinguish a smoke test from a physical accuracy claim.
4. **Keep the main path readable.** Link to complete option lists and engine builds. Put a warning next to the step where a wrong choice would silently change a result (units, split, fidelity or atom-type order). Do not put dispatch details, historical bugs or benchmarks into a usage recipe unless a user needs to act on them.
5. **Verify against this checkout.** Check [entry points and extras](../../../pyproject.toml), the command parser, [environment variables](../../../tace/utils/env.py) and the current example. Compose Hydra configs in the directory shown. Run a small representative workflow in a temporary directory, build the Sphinx site with warnings as errors, and check changed links and anchors. State what could not be run.

For examples of depth and pacing, see the [TACE v0.2.4 tutorials](https://github.com/xvzemin/tace/tree/v0.2.4/docs/source/guide) and [installation guide](https://github.com/xvzemin/tace/tree/v0.2.4/docs/source/install). Check commands and defaults against the current checkout.
