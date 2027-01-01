"""Grouped spherical couplings with channel GEMMs and exact CG coefficients."""

import torch
from e3nn import o3

from .tensor_product import TensorProduct, instruction_groups


class SphericalProduct(TensorProduct):
    """Lower e3nn instructions to grouped Torch or native angular products.

    Parameters
    ----------
    irreps : sequence of e3nn.o3.Irreps
        Two input representations and the output, in ``mul_ir`` layout.
    instructions : sequence
        Normalized e3nn instructions, retaining their independent weights.
    backend : {"torch", "cuda"}, optional
        Angular execution provider. Channel reductions use matrix products.
    """

    def __init__(self, irreps, instructions, backend="torch", layout="mul_ir"):
        couplings = tuple(
            tuple(
                irs[index].ir.l
                for irs, index in zip(irreps, (p.i_in1, p.i_in2, p.i_out))
            )
            for p in instructions
        )
        order, groups = instruction_groups(instructions, couplings)
        super().__init__(
            [tuple((mul, ir.dim) for mul, ir in irs) for irs in irreps],
            groups,
            self.angular,
            layout=layout,
        )
        self.backend = backend
        self.degrees = tuple(sorted(set(couplings)))
        self.coefficients = {}
        for degrees in self.degrees:
            cg = o3.wigner_3j(*degrees, dtype=torch.float64, device="cpu")
            self.register_buffer(
                "cg_" + "_".join(map(str, degrees)), cg, persistent=False
            )
            self.coefficients[degrees] = tuple(
                (i, j, k, float(cg[i, j, k])) for i, j, k in cg.nonzero().tolist()
            )
        self.scales = tuple(instructions[i].path_weight for i in order)
        self.register_buffer("path_scales", torch.tensor(self.scales), persistent=False)
        self.single_path = None
        if (
            backend == "cuda"
            and len(instructions) == 1
            and all(len(r) == 1 for r in irreps)
        ):
            path = instructions[0]
            a, b, c = (r[0].mul for r in irreps)
            if (
                not path.has_weight
                and path.connection_mode in ("uuu", "uvu")
                and a == c
                and (b == 1 or path.connection_mode == "uuu")
                and a in (32, 64, 128, 256, 512, 1024)
                and max(couplings[0]) <= 6
            ):
                dims = tuple(r.dim for r in irreps)
                strides = tuple(
                    r[0].ir.dim if layout == "mul_ir" else 1 for r in irreps
                )
                steps = (strides[0], 0 if b == 1 else strides[1], strides[2])
                offsets = (1, 1, 1) if layout == "mul_ir" else (a, b, c)
                rows = tuple(
                    (
                        (i * offsets[0], j * offsets[1], k * offsets[2]),
                        v * path.path_weight,
                        a,
                        steps,
                    )
                    for i, j, k, v in self.coefficients[couplings[0]]
                )
                self.single_path = repr((0, dims, rows))

    def angular(self, x, y, *degrees):
        """Contract angular coordinates while broadcasting channel pairs."""
        if self.backend == "cuda" and x.is_cuda:
            from ..channel_product import angular_product

            return angular_product(
                x, y, self.coefficients[degrees], 2 * degrees[-1] + 1
            )
        coefficient = getattr(self, "cg_" + "_".join(map(str, degrees)))
        value = (x @ coefficient.flatten(1)).unflatten(-1, coefficient.shape[1:])
        return (value * y.unsqueeze(-1)).sum(-2)

    def forward(self, x, y, weight):
        if (
            self.single_path is not None
            and x.is_cuda
            and x.dtype in (torch.float32, torch.float64)
            and x.dtype == y.dtype
            and weight.ndim == 1
        ):
            from ..channel_product import channel_product

            shape = torch.broadcast_shapes(x.shape[:-1], y.shape[:-1])
            values = [
                v.expand(*shape, v.size(-1)).reshape(-1, v.size(-1)) for v in (x, y)
            ]
            out = self.shapes[2][0]
            values.append(x.new_empty(0, out[0] * out[1]))
            z = channel_product(self.single_path, "(((0, 1, 2), 2, 0, 0),)", values)[0]
            return z.reshape(*shape, out[0] * out[1])
        return super().forward(x, y, weight, self.path_scales)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for degrees in self.degrees:
            name = "cg_" + "_".join(map(str, degrees))
            setattr(
                self,
                name,
                o3.wigner_3j(*degrees, dtype=torch.float64, device="cpu").to(
                    getattr(self, name)
                ),
            )
        self.path_scales = torch.tensor(self.scales, dtype=torch.float64).to(
            self.path_scales
        )
        return self
