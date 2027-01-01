################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""CUDA graph replay for atomic energies and pair forces."""

from functools import lru_cache

import torch

from equivariantx.ops.common.cuda.pointwise import launch, scalar_type


@lru_cache(None)
def _row_kernel(vectors, source, target, types, exchange, copy_vectors):
    sender = "(I)owners[(I)src[i * ss]]" if exchange else "(I)src[i * ss]"
    copy = "for (int k=0;k<3;++k) vout[3*i+k] = v[i*vs+k*vc];" if copy_vectors else ""
    clear = "vout[3*i]=2.; vout[3*i+1]=0.; vout[3*i+2]=0.;" if copy_vectors else ""
    return f"""
    using I = long long;
    extern "C" __global__ void run(const {scalar_type(vectors)}* v,
        const {scalar_type(source)}* src, const {scalar_type(target)}* dst,
        const {scalar_type(types)}* types, const double* owners,
        double* vout, I* index, I* elements, I n, I e, I clear_to, I cap,
        I vs, I vc, I ss, I ds, I ts) {{
        for (I i=I(blockIdx.x)*blockDim.x+threadIdx.x;
             i<n || i<e || i<clear_to; i+=I(gridDim.x)*blockDim.x) {{
            if (i<n) elements[i]=types[i*ts];
            if (i<e) {{ index[i]={sender}; index[cap+i]=dst[i*ds]; {copy} }}
            else if (i<clear_to) {{ index[i]=n; index[cap+i]=n; {clear} }}
        }}
    }}"""


def pack_local_rows(
    vectors, source, target, types, owners, index, elements, vector_out=None, clear_to=0
):
    """Stage current Kokkos rows and optional ghost-owner IDs on the caller's stream."""
    e, n = len(vectors), len(types)
    code = _row_kernel(
        vectors.dtype,
        source.dtype,
        target.dtype,
        types.dtype,
        owners is not None,
        vector_out is not None,
    )
    launch(
        code,
        (
            vectors,
            source,
            target,
            types,
            vectors if owners is None else owners,
            vectors if vector_out is None else vector_out,
            index,
            elements,
        ),
        (
            n,
            e,
            clear_to,
            index.stride(0),
            *vectors.stride(),
            source.stride(0),
            target.stride(0),
            types.stride(0),
        ),
        max(e, n, clear_to),
    )


def replay_edge_capacity(edges):
    """Return the number of edge rows allocated for a force-graph capture."""
    return ((edges + max(8, edges // 50) + 63) // 64) * 64


class ForceReplay:
    """Replay an AOTI local-owner force graph within a fixed edge capacity."""

    def __init__(self, model, batch, n, e, device):
        from equivariantx.ops.common.cuda.graph import retain_constants
        from tace.execution.compile.aot import package_precision

        self.constants = {}
        self.n = n
        self.capacity = replay_edge_capacity(e)
        self.vectors = torch.empty(
            (self.capacity, 3), device=device, dtype=torch.float64
        )
        self.indices = torch.empty((2, self.capacity), device=device, dtype=torch.long)
        self.types = torch.zeros(n + 1, device=device, dtype=torch.long)
        self.live_edges = self.capacity
        self.staged = None
        static = dict(
            edge_vector=self.vectors,
            node_type=self.types,
            edge_index=self.indices,
            batch=self.types.new_zeros(n + 1),
            ptr=self.types.new_tensor([0, n + 1]),
            fidelity_idx=self.types.new_tensor([model.fidelity_idx]),
        )
        self.copy(batch)
        self.args = tuple(static[key] for key in model.input_keys)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with (
            package_precision(model),
            torch.cuda.stream(stream),
            retain_constants(self.constants),
        ):
            model.compiled_model(*self.args)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with (
            package_precision(model),
            retain_constants(self.constants),
            torch.cuda.graph(
                self.graph, stream=stream, capture_error_mode="thread_local"
            ),
        ):
            self.energy, self.energies, self.forces = model.compiled_model(*self.args)

    def copy(self, batch):
        self.stage_rows(
            batch["edge_vector"], *batch["edge_index"], batch["node_type"], None
        )

    def stage_rows(self, vectors, source, target, types, owners):
        pack_local_rows(
            vectors,
            source,
            target,
            types,
            owners,
            self.indices,
            self.types,
            self.vectors,
            self.live_edges,
        )
        self.live_edges = len(vectors)

    def __call__(self, batch):
        if batch is not self.staged:
            self.copy(batch)
        self.staged = None
        self.graph.replay()
        return self.energies[: self.n], self.forces[: batch["edge_vector"].shape[0]]
