################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""TACE-facing compile adapter for optional OAM execution-plan inputs."""

import torch

from tace.execution.compile.wrapper import CompileTensorModel

from .registration import register_runtime_ops


class CgtpCompileAdapter(CompileTensorModel):
    """Retain explicit reciprocal indices at the flat compilation boundary."""

    shape_padding = False

    def __init__(self, readout_fn):
        register_runtime_ops()
        super().__init__(readout_fn)

    def prepare_property_data(self, data):
        """Keep reciprocal-row capacities stable between padded training captures."""
        data = super().prepare_property_data(data)
        rows = data.get("edge_pair_rows")
        if (
            self.training
            and getattr(self.readout_fn, "oam_xl_padded_batches", False)
            and rows is not None
            and rows.numel()
        ):
            # Bind reciprocal capacity to the edge bucket. The margin covers
            # the unpaired dummy atoms; directed graphs retain all their rows.
            capacity = max(
                data["edge_index"].shape[1] // 2 + 128,
                (rows.numel() + 127) // 128 * 128,
            )
            extra = capacity - rows.numel()
            if extra:
                data["edge_pair_rows"] = torch.cat((rows, rows.new_zeros(extra)))
        return data

    def _should_compile(self, data):
        if not self.training and hasattr(self.readout_fn.representation, "llr"):
            from tace.execution.compile.joint import supports_joint_runtime

            if (
                not data["positions"].is_cuda
                or getattr(self.readout_fn, "compile_backend", "inductor") != "inductor"
                or not supports_joint_runtime()
                or "fmm_node_shifts" not in data
            ):
                return False
            # A partial final batch should not trigger a second compilation.
            cached = self._compiled_cache.get("multipole_eval")
            if cached is not None and self.eval_signature(data) != cached[0]:
                return False
        return super()._should_compile(data)

    def eval_signature(self, data):
        return (
            data["ptr"].numel(),
            tuple(
                (key, min(data[key].shape[0], 2))
                for key in self._input_keys(data)
                if key.startswith("fmm_")
            ),
        )

    def _compiled_forward(self, data):
        if self.training or not hasattr(self.readout_fn.representation, "llr"):
            return super()._compiled_forward(data)
        from tace.execution.compile.joint import JointTraining

        data = self.prepare_property_data(data)
        if "multipole_eval" not in self._compiled_cache:
            inputs = {key: data[key] for key in self._input_keys(data)}
            with torch.autograd.set_multithreading_enabled(False), torch.enable_grad():
                program = JointTraining(self, None, inputs)
            self._compiled_cache["multipole_eval"] = self.eval_signature(data), program
        return self._compiled_cache["multipole_eval"][1](data)

    def _input_keys(self, data):
        keys = super()._input_keys(data)
        if "oam_radial_map" in data:
            keys = (*keys, "oam_radial_representatives", "oam_radial_map")
        return keys
