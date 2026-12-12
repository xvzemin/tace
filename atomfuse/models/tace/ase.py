"""Frozen first-derivative schedules for the released TACE potentials."""

import torch

from .common import FrozenTensors, frozen_export_copy


@torch.no_grad()
def frozen_force_model(model):
    from .tace_oam_7m.model import SevenRepresentation, pack_radial_heads
    from .tace_oam_l.model import _OAMLRepresentation
    from .tece_oam_rra.radial import RRARepresentation

    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    if (
        type(rep) not in (SevenRepresentation, _OAMLRepresentation, RRARepresentation)
        or model.training
        or model.get_model_dtype() != torch.float32
        or next(model.parameters()).device.type != "cuda"
        or torch.backends.cuda.matmul.allow_tf32
        or any(p.requires_grad for p in model.parameters())
        or not set(model.get_target_property()).issubset({"energy", "forces", "stress"})
        or any(hasattr(i, "conv_weights") for i in rep.interactions)
    ):
        return model

    if type(rep) is SevenRepresentation:
        from .tace_oam_7m.frozen import BatchedSeven
        from .tace_oam_7m.tangent import tangent_embedding

        distance_matrix = tangent_embedding(rep)
        norms = [
            (i.edge_info.mlp[1].eps, i.edge_info.mlp[4].eps) for i in rep.interactions
        ]
        if distance_matrix is None or len(set(norms)) != 1:
            return model
        model = frozen_export_copy(model)
        rep = model.readout_fn.representation
        rep.__class__ = BatchedSeven
        rep.prepare()
        rep.radial_pack = FrozenTensors(rep.radial_parameters())
        rep.register_buffer("distance_matrix", distance_matrix, persistent=False)
        rep.save_projection = True
        widths = sum(i.edge_info.mlp[-1].out_dim for i in rep.interactions)
        memory = torch.cuda.get_device_properties(distance_matrix.device).total_memory
        rep.projection_edge_limit = min(8 << 30, memory // 8) // (widths * 4)
    elif type(rep) is _OAMLRepresentation:
        from tace.utils.env import memory_first

        from .tace_oam_l.projection import edge_limit
        from .tace_oam_l.radial_rows import supports_row_plan
        from .tace_oam_l.tangent import _tangent_from_frozen, supports_radial_embedding

        if not supports_radial_embedding(rep):
            return model
        model = _tangent_from_frozen(frozen_export_copy(model))
        rep = model.readout_fn.representation
        device = next(rep.parameters()).device
        rep.group_radial_rows = supports_row_plan(device) and not memory_first()
        budget = (
            min(16 << 30, torch.cuda.mem_get_info(device)[0] // 4)
            if rep.group_radial_rows
            else 1 << 30
        )
        rep.saved_edge_limit = edge_limit(rep, device, max_bytes=budget)
    else:
        from .tece_oam_rra.force import enable_saved_primals
        from .tece_oam_rra.frozen_product import FrozenBilinearProduct
        from .tece_oam_rra.model import enable_frozen_expansion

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
        enable_saved_primals(rep)
    model._ase_frozen_force_model = True
    return model
