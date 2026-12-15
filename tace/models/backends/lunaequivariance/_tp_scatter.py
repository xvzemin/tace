################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import os
import re
import subprocess
import sys
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from e3nn import o3
from packaging.version import Version

from ...time_reversal import contains_time_odd_irreps

try:
    installed = version("LunaEquivariance")
except PackageNotFoundError as exc:
    raise ImportError(
        "TACE_USE_LUNA requires LunaEquivariance>=0.4.0. Install tace[luna]."
    ) from exc

if Version(installed) < Version("0.4.0"):
    raise ImportError(
        f"TACE_USE_LUNA requires LunaEquivariance>=0.4.0, found {installed}."
    )

from LunaEquivariance import LunaTPGraph, TensorProductConv, make_graph
from LunaEquivariance.lunatp.graph import SourceSegmentTables
from LunaEquivariance.utils import is_compiling


@lru_cache(maxsize=1)
def check_cuda_toolkit() -> None:
    """Check the platform and CUDA toolkit required by LunaEquivariance."""
    if sys.platform != "linux":
        raise RuntimeError("TACE_USE_LUNA requires Linux and an NVIDIA GPU.")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None or torch.version.cuda is None:
        raise RuntimeError(
            "TACE_USE_LUNA requires CUDA-enabled PyTorch and a CUDA toolkit."
        )
    nvcc = os.environ.get("PYTORCH_NVCC", str(Path(CUDA_HOME) / "bin" / "nvcc"))
    version = re.search(
        r"release (\d+\.\d+)",
        subprocess.check_output([nvcc, "--version"], text=True),
    )
    if version and version[1].split(".")[0] != torch.version.cuda.split(".")[0]:
        raise RuntimeError(
            f"LunaEquivariance CUDA toolkit {version[1]} does not match PyTorch CUDA "
            f"{torch.version.cuda}. Set CUDA_HOME to a matching toolkit."
        )


@torch.library.custom_op("tace::luna_graph", mutates_args=(), device_types="cuda")
def luna_graph(
    source: torch.Tensor, target: torch.Tensor, num_nodes: int
) -> list[torch.Tensor]:
    """Expose Luna's CUDA graph builder to tracing and AOTInductor."""
    graph = make_graph(source, target, num_nodes)
    segments = graph.source_segments
    return [
        graph.src,
        graph.dst,
        graph.dst_rowptr,
        graph.src_rowptr,
        graph.edge_ids_by_src,
        graph.edge_ids_by_dst,
        segments.nodes,
        segments.begin,
        segments.end,
        segments.rowptr,
        segments.order,
    ]


@luna_graph.register_fake
def luna_graph_fake(source, target, num_nodes):
    edges = source.size(0)
    segments = torch.library.get_ctx().new_dynamic_size()
    sizes = (
        edges,
        edges,
        num_nodes + 1,
        num_nodes + 1,
        edges,
        edges,
        segments,
        segments,
        segments,
        num_nodes + 1,
        segments,
    )
    return [source.new_empty(size, dtype=torch.int32) for size in sizes]


class LunaTensorProductConv(torch.nn.Module):
    """Fuse an FP32 radial projection with a spherical tensor-product convolution.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : e3nn.o3.Irreps
        Node, edge and output representations in ``mul_ir`` layout.
    instructions : list of tuple
        Weighted ``uvu`` or ``uvw`` tensor-product paths.
    """

    def __init__(
        self,
        irreps_in1: o3.Irreps,
        irreps_in2: o3.Irreps,
        irreps_out: o3.Irreps,
        instructions: list[tuple],
    ) -> None:
        super().__init__()
        if contains_time_odd_irreps(irreps_in1, irreps_in2, irreps_out):
            raise ValueError(
                "LunaEquivariance does not support time-reversal-odd irreps."
            )
        check_cuda_toolkit()
        self.tp = TensorProductConv(
            [(mul, (ir.l, ir.p)) for mul, ir in irreps_in1],
            [(mul, (ir.l, ir.p)) for mul, ir in irreps_in2],
            [(mul, (ir.l, ir.p)) for mul, ir in irreps_out],
            instructions,
            internal_weights=False,
            shared_weights=False,
            dtype=torch.float32,
        )
        self.tp.tp.register_buffer("weight", self.tp.weight, persistent=False)

    @staticmethod
    def prepare_graph(edge_index, num_nodes, attrs, edge_pairs=None):
        """Sort shared edge features and radial row indices by receiver."""
        if not edge_index.is_cuda:
            raise RuntimeError("TACE_USE_LUNA requires CUDA tensors.")
        order = torch.argsort(edge_index[1], stable=True)
        source, target = edge_index.index_select(1, order)
        if is_compiling():
            tables = luna_graph(source, target, num_nodes)
            graph = LunaTPGraph(
                tables[0],
                tables[1],
                num_nodes,
                *tables[2:6],
                source_segments=SourceSegmentTables(*tables[6:]),
            )
        else:
            graph = make_graph(source, target, num_nodes)
        rows = (
            order if edge_pairs is None else edge_pairs.inverse.index_select(0, order)
        )
        return graph, rows, attrs.index_select(0, order)

    def forward(self, nodes, radial, projection, bias, topology):
        """Project radial rows in the convolution, in destination order."""
        if nodes.dtype != torch.float32 or self.tp.weight.dtype != torch.float32:
            raise ValueError("TACE_USE_LUNA requires FP32 for fused radial projection.")
        graph, rows, attrs = topology
        return self.tp(
            nodes,
            attrs,
            graph=graph,
            radial_features=radial.index_select(0, rows),
            projection_weight=projection.T,
            projection_bias=bias,
        )
