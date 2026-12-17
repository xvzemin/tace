################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from typing import Dict, List, Union

import torch

from equivariantx.co3 import path_matrix

from .utils import expand_dims_to


class CartesianHarmonics(torch.nn.Module):
    def __init__(
        self,
        lmax: int,
        norm: bool = True,
        traceless: bool = True,
        *,
        normalize: bool = False,
        return_dict: bool = True,
        eps: float = 1e-12,  # TODO
    ) -> None:
        super().__init__()
        self.lmax = lmax
        self.norm = norm
        self.traceless = traceless
        self.normalize = normalize
        self.return_dict = return_dict
        self.eps = eps
        for l in range(self.lmax + 1):
            self.register_buffer(f"C{l}", path_matrix(l).clone(), persistent=False)

    def forward(self, v: torch.Tensor) -> Union[Dict[int, torch.Tensor], torch.Tensor]:
        if self.normalize:
            v = torch.nn.functional.normalize(v, dim=-1, eps=self.eps)

        T = torch.ones_like(v[..., 0])
        batch = T.shape[0]
        edge_attrs: Dict[int, torch.Tensor] = {0: T.unsqueeze(1)}
        flat_attrs: List[torch.Tensor] = [T.reshape(batch, -1)]

        for l in range(1, self.lmax + 1):
            T = T[..., None] * expand_dims_to(v, T.ndim + 1, dim=v.ndim - 1)
            field = T.reshape(batch, -1)
            if self.norm:
                field = field * (math.comb(2 * l, l) / 2**l)
            if self.traceless and batch != 0:
                field = torch.matmul(torch.matmul(field, self.C(l)), self.CT(l))
            flat_attrs.append(field)
            if self.return_dict:
                edge_attrs[l] = field.reshape((batch,) + T.shape[1:]).unsqueeze(-1)

        if self.return_dict:
            return edge_attrs
        return torch.cat(flat_attrs, dim=-1)

    def C(self, l: int) -> torch.Tensor:
        return getattr(self, f"C{l}")

    def CT(self, l: int) -> torch.Tensor:
        return self.C(l).T

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(r={self.lmax}, norm={self.norm}, "
            f"traceless={self.traceless}, normalize={self.normalize}, "
            f"return_dict={self.return_dict})"
        )
