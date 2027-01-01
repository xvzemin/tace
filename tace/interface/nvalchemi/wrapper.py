################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from pathlib import Path
from typing import Any

import torch
from torch import nn

try:
    from nvalchemi._typing import ModelOutputs
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.models.base import (
        BaseModelMixin,
        ModelConfig,
        NeighborConfig,
        NeighborListFormat,
    )
except ModuleNotFoundError as e:
    if e.name not in {"nvalchemi", "nvalchemiops"}:
        raise
    raise ImportError(
        "Install the NVIDIA ALCHEMI Toolkit interface with `pip install tace[nvalchemi]`."
    ) from e

from tace import export_tace, load_tace
from tace.checkpoint.foundations import resolve_model_path
from tace.execution.released import is_released
from tace.models.adapter import TensorModel
from tace.models.utils import compute_symmetric_displacement, stress_from_virials
from tace.utils.env import (
    enable_acceleration,
    execution_mode,
    resolve_device,
    select_acceleration,
)


class TACEWrapper(nn.Module, BaseModelMixin):
    """Evaluate a TACE model on NVIDIA ALCHEMI Toolkit atomic data.

    Parameters
    ----------
    model : TensorModel
        Loaded model with an energy target.
    fidelity_idx : int, optional
        Default fidelity index.
    """

    def __init__(self, model: TensorModel, fidelity_idx: int | None = None) -> None:
        super().__init__()
        self.model = model
        self._is_aoti = hasattr(model, "compiled_model") and hasattr(
            model, "compile_device"
        )
        self.fidelity_idx = int(
            model.get_fidelity_idx() if fidelity_idx is None else fidelity_idx
        )
        self._original_targets = model.get_target_property()

        if "energy" not in self._original_targets:
            raise ValueError(
                "This wrapper requires a TACE checkpoint with an energy target."
            )
        num_fidelities = getattr(model, "num_fidelities", None)
        if num_fidelities is not None and not 0 <= self.fidelity_idx < num_fidelities:
            raise ValueError(
                f"fidelity_idx={self.fidelity_idx} is outside "
                f"[0, {num_fidelities - 1}]."
            )

        self._direct_outputs = self._is_aoti or is_released(model)
        if not self._direct_outputs:
            self.model.reset_target_property(["energy"])

        self.element = model.get_torch_element()

        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces", "stress"}),
            active_outputs={"energy", "forces"},
            autograd_outputs=(
                frozenset() if self._direct_outputs else frozenset({"forces", "stress"})
            ),
            autograd_inputs=(
                frozenset() if self._direct_outputs else frozenset({"positions"})
            ),
            optional_inputs=frozenset(
                {"cell", "pbc", "neighbor_list_shifts", "fidelity_idx"}
            ),
            supports_pbc=True,
            needs_pbc=False,
            neighbor_config=NeighborConfig(
                cutoff=model.get_cutoff(),
                format=NeighborListFormat.COO,
                half_list=False,
            ),
        )

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return {}

    @property
    def cutoff(self) -> float:
        return self.model.get_cutoff()

    @property
    def _model_device(self) -> torch.device:
        if self._is_aoti:
            return torch.device(self.model.compile_device)
        return next(self.model.parameters()).device

    def _node_type(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        z = atomic_numbers.long()
        size = self.element.lookup_table.numel()
        node_type = self.element.z2idx(z.clamp(0, size - 1))
        unsupported_mask = (z < 0) | (z >= size) | (node_type < 0)
        if unsupported_mask.any():
            unsupported = torch.unique(z[unsupported_mask]).detach().cpu().tolist()
            raise ValueError(f"TACE does not support atomic numbers {unsupported}.")
        return node_type

    def _prepare_input(
        self, data: AtomicData | Batch
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
        if isinstance(data, AtomicData):
            data = Batch.from_data_list([data])

        model_device = self._model_device
        if model_device.type == "cuda" and model_device.index is None:
            model_device = torch.device("cuda", torch.cuda.current_device())
        if data.positions.device != model_device:
            raise ValueError(
                f"Input is on {data.positions.device}, but TACE is on "
                f"{model_device}. Move the Batch to the model device."
            )

        dtype = torch.float64
        device = data.positions.device
        num_graphs = data.num_graphs
        requested = self.output_data()
        need_forces = "forces" in requested
        need_stress = "stress" in requested

        # Clone only when this wrapper computes derivatives itself. In an
        # NVIDIA ALCHEMI Toolkit shared-autograd group, the pipeline owns the input leaves.
        positions = data.positions.to(dtype=dtype)
        if (need_forces or need_stress) and not self._direct_outputs:
            positions = positions.clone().requires_grad_(True)
        if self._direct_outputs:
            positions = positions.detach()
        positions_leaf = positions

        edge_index = data.neighbor_list.long().T
        num_edges = edge_index.shape[1]
        edge_shifts_raw = getattr(data, "neighbor_list_shifts", None)
        edge_shifts = (
            torch.zeros(num_edges, 3, dtype=torch.int64, device=device)
            if edge_shifts_raw is None
            else edge_shifts_raw.to(device=device, dtype=torch.int64)
        )

        cell_raw = getattr(data, "cell", None)
        cell = (
            torch.zeros(num_graphs, 3, 3, dtype=dtype, device=device)
            if cell_raw is None
            else cell_raw.to(device=device, dtype=dtype)
        )
        pbc_raw = getattr(data, "pbc", None)
        pbc = (
            torch.zeros(num_graphs, 3, dtype=torch.bool, device=device)
            if pbc_raw is None
            else pbc_raw.to(device=device, dtype=torch.bool).reshape(num_graphs, 3)
        )

        fidelity_raw = getattr(data, "fidelity_idx", None)
        if fidelity_raw is None:
            fidelity = torch.full(
                (num_graphs,),
                self.fidelity_idx,
                dtype=torch.long,
                device=device,
            )
        else:
            fidelity = fidelity_raw.to(device=device, dtype=torch.long).reshape(-1)
            if fidelity.numel() != num_graphs:
                raise ValueError(
                    "fidelity_idx must contain exactly one value per graph."
                )
        num_fidelities = getattr(self.model, "num_fidelities", None)
        if (
            fidelity_raw is not None
            and num_fidelities is not None
            and ((fidelity < 0) | (fidelity >= num_fidelities)).any()
        ):
            raise ValueError(
                f"fidelity_idx values must be in [0, {num_fidelities - 1}]."
            )

        numbers = data.atomic_numbers.long()
        model_input = {
            "positions": positions,
            "atomic_numbers": numbers,
            "node_type": self._node_type(numbers),
            "edge_index": edge_index,
            "edge_shifts": edge_shifts,
            "lattice": cell,
            "pbc": pbc,
            "batch": data.batch_idx.long(),
            "ptr": data.batch_ptr.long(),
            "fidelity_idx": fidelity,
            "entropy": torch.ones(num_graphs, dtype=dtype, device=device),
        }

        displacement = None
        if need_stress and not self._direct_outputs:
            displacement = compute_symmetric_displacement(model_input, num_graphs)
        return model_input, positions_leaf, displacement

    def adapt_input(self, data: AtomicData | Batch, **kwargs: Any) -> dict[str, Any]:
        model_input, _, _ = self._prepare_input(data)
        return model_input

    def forward(self, data: AtomicData | Batch, **kwargs: Any) -> ModelOutputs:
        requested = self.output_data()
        need_forces = "forces" in requested
        need_stress = "stress" in requested
        if (
            not self._is_aoti
            and (self._direct_outputs or need_forces or need_stress)
            and not torch.is_grad_enabled()
        ):
            if torch.is_inference_mode_enabled():
                raise RuntimeError(
                    "Eager TACE forces and stress require autograd and cannot be "
                    "computed inside torch.inference_mode(). Use torch.no_grad() "
                    "or load an AOTI .pt2 package."
                )
            with torch.enable_grad():
                outputs = self.forward(data, **kwargs)
            return {name: value.detach() for name, value in outputs.items()}

        model_input, positions, displacement = self._prepare_input(data)
        raw_output = self.model(model_input)
        energy = raw_output["energy"]

        mapped: dict[str, torch.Tensor] = {"energy": energy}

        if self._direct_outputs:
            for output, needed in (("forces", need_forces), ("stress", need_stress)):
                if needed:
                    value = raw_output.get(output)
                    if value is None:
                        raise ValueError(
                            f"The configured model does not return {output}."
                        )
                    mapped[output] = value
            return self.adapt_output(mapped, data)

        grad_inputs: list[torch.Tensor] = []
        if need_forces:
            grad_inputs.append(positions)
        if need_stress:
            assert displacement is not None
            grad_inputs.append(displacement)

        if grad_inputs:
            training = self.training and torch.is_grad_enabled()
            gradients = torch.autograd.grad(
                energy,
                grad_inputs,
                grad_outputs=torch.ones_like(energy),
                create_graph=training,
                retain_graph=training,
            )
            index = 0
            if need_forces:
                mapped["forces"] = -gradients[index]
                index += 1
            if need_stress:
                mapped["stress"] = stress_from_virials(
                    -gradients[index], model_input["lattice"], model_input["pbc"]
                )

        return self.adapt_output(mapped, data)

    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:
        raise NotImplementedError("This TACE wrapper does not expose embeddings.")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        fidelity_idx: int | None = None,
        *,
        enable_oeq: bool = False,
        enable_cue: bool = False,
        execution: str | None = None,
        enable_eqx: bool | None = None,
        enable_luna: bool = False,
    ) -> "TACEWrapper":
        """Load a TACE model file or foundation model name.

        Parameters
        ----------
        checkpoint_path : str or pathlib.Path
            TACE parameters or an exported AOTInductor package.
        device : str or torch.device, optional
            Execution device.
        dtype : torch.dtype, optional
            Model precision.
        fidelity_idx : int, optional
            Fidelity head index.
        enable_oeq, enable_cue, enable_eqx, enable_luna : bool, optional
            Enable the corresponding acceleration backend.
        execution : {"auto", "eager", "fused"}, optional
            Execution from weights. Pass a ``.pt2`` package for compiled inference.
        """

        checkpoint_path = resolve_model_path(checkpoint_path)
        mode = execution_mode(execution)
        package = checkpoint_path.suffix.lower() == ".pt2"
        if mode == "compile" and not package:
            raise ValueError(
                "Use an exported .pt2 package for compiled NVIDIA ALCHEMI Toolkit inference."
            )
        enable_acceleration(
            enable_oeq=enable_oeq,
            enable_cue=enable_cue,
            enable_eqx=enable_eqx,
            enable_luna=enable_luna,
        )
        if (
            select_acceleration("eqx", "luna", "oeq", "cue", kernel="conv") == "cue"
            and package
        ):
            raise ValueError(
                "TACE cuEquivariance (CUEQ) currently conflicts with AOTI."
            )
        model = load_tace(
            checkpoint_path,
            device=resolve_device(device),
            dtype=dtype,
            execution="eager",
        )
        model.eval().requires_grad_(False)
        if not package and not hasattr(model, "export_tf32") and mode != "eager":
            from tace.execution.inference import prepare_inference
            from tace.execution.released import supports_inference

            if "energy" not in model.get_target_property():
                raise ValueError(
                    "This wrapper requires a checkpoint with an energy target."
                )
            if mode == "fused" or supports_inference(model):
                model.reset_target_property(["energy", "forces", "stress"])
                model = prepare_inference(model, execution="fused")
        wrapper = cls(model, fidelity_idx=fidelity_idx)
        wrapper.eval()
        return wrapper

    def export_model(self, path: Path, as_state_dict: bool = False) -> None:
        if self._is_aoti:
            raise RuntimeError(
                "An AOTI .pt2 package is already a compiled deployment artifact "
                "and cannot be re-exported through TACEWrapper."
            )
        if self._direct_outputs:
            raise RuntimeError("Export the original eager weights, not the CUDA plan.")
        if as_state_dict:
            torch.save(self.model.state_dict(), path)
            return

        self.model.reset_target_property(self._original_targets)
        try:
            export_tace(self.model, str(path))
        finally:
            self.model.reset_target_property(["energy"])
