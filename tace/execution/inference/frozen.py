################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Frozen first-derivative schedules for the released TACE potentials."""

import torch

from ..fusion.common import FrozenTensors, frozen_export_copy


@torch.no_grad()
def frozen_force_model(model):
    from tace.utils.env import memory_first

    from ..fusion.mixture.model import SevenRepresentation, pack_radial_heads
    from ..fusion.quadratic.model import _OAMLRepresentation
    from ..fusion.quadratic.radial_rows import supports_row_plan
    from ..fusion.rotary.radial import RRARepresentation

    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    if (
        type(rep) not in (SevenRepresentation, _OAMLRepresentation, RRARepresentation)
        or hasattr(model.readout_fn, "polar")
        or model.training
        or model.get_model_dtype() != torch.float32
        or next(model.parameters()).device.type != "cuda"
        or torch.backends.cuda.matmul.allow_tf32
        or any(p.requires_grad for p in model.parameters())
        or not set(model.get_target_property()).issubset({"energy", "forces", "stress"})
        or any(hasattr(i, "conv_weights") for i in rep.interactions)
    ):
        return model

    device = next(rep.parameters()).device
    grouped = supports_row_plan(device) and not memory_first()
    if type(rep) is SevenRepresentation or (type(rep) is RRARepresentation and grouped):
        from ..fusion.mixture.tangent import tangent_embedding

        distance_matrix = tangent_embedding(rep)
        norms = [
            (i.edge_info.mlp[1].eps, i.edge_info.mlp[4].eps) for i in rep.interactions
        ]
        if distance_matrix is None or len(set(norms)) != 1:
            if type(rep) is SevenRepresentation:
                return model
            grouped = False
    if type(rep) is SevenRepresentation:
        from ..fusion.mixture.frozen import BatchedSeven

        model = frozen_export_copy(model)
        rep = model.readout_fn.representation
        rep.__class__ = BatchedSeven
        rep.prepare()
        rep.radial_pack = FrozenTensors(rep.radial_parameters())
        rep.register_buffer("distance_matrix", distance_matrix, persistent=False)
        rep.group_radial_rows = grouped
        rep.save_projection = True
        widths = sum(i.edge_info.mlp[-1].out_dim for i in rep.interactions)
        memory = (
            torch.cuda.mem_get_info(device)[0]
            if grouped
            else torch.cuda.get_device_properties(device).total_memory
        )
        rep.projection_edge_limit = min(8 << 30, memory // 8) // (widths * 4)
    elif type(rep) is _OAMLRepresentation:
        from ..fusion.quadratic.projection import edge_limit
        from ..fusion.quadratic.tangent import (
            _tangent_from_frozen,
            supports_radial_embedding,
        )

        if not supports_radial_embedding(rep):
            return model
        model = _tangent_from_frozen(frozen_export_copy(model))
        rep = model.readout_fn.representation
        rep.group_radial_rows = grouped
        if rep.group_radial_rows:
            rep.prepare_force_tables()
        budget = (
            min(16 << 30, torch.cuda.mem_get_info(device)[0] // 4)
            if rep.group_radial_rows
            else 1 << 30
        )
        rep.projection_edge_limit = edge_limit(
            rep, device, max_bytes=budget, include_first=grouped
        )
    else:
        from ..fusion.rotary.force import enable_saved_primals
        from ..fusion.rotary.frozen_product import FrozenBilinearProduct
        from ..fusion.rotary.model import enable_frozen_expansion

        if not RRARepresentation.supports(rep):
            return model
        model = frozen_export_copy(model)
        rep = model.readout_fn.representation
        heads = rep.radial_heads()
        rep.radial_pack = FrozenTensors(pack_radial_heads(heads))
        rep.head_widths = tuple(head[3].numel() for head in heads)
        for i, product in enumerate(rep.products):
            rep.products[i] = FrozenBilinearProduct(product).eval()
        enable_frozen_expansion(model)
        limits = enable_saved_primals(rep)
        if grouped and limits:
            rep.group_radial_rows = True
            for product in rep.products:
                product.prepare_force_tables()
            rep.tangent_pack = FrozenTensors(rep.tangent_parameters(heads))
            rep.register_buffer("distance_matrix", distance_matrix, persistent=False)
            widths = sum(i.edge_info.mlp[-1].out_dim for i in rep.interactions[::2])
            free = torch.cuda.mem_get_info(device)[0]
            rep.projection_edge_limit = min(6 << 30, free // 10) // (4 * widths)
            for inter in rep.interactions[1::2]:
                inter.rejector.primal_edge_limit = (
                    limits[0],
                    min(limits[0], 3 * limits[1]),
                )
    model._ase_frozen_force_model = True
    return model
