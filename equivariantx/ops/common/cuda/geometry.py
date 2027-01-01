"""Periodic gather and its coordinate and cell adjoints on the caller stream."""

from functools import lru_cache

from .pointwise import launch, scalar_type


@lru_cache(maxsize=64)
def edge_source(dtype, index, shift, graph, reverse, cell_grad):
    body = """
        #pragma unroll
        for (int d=0; d<3; ++d) {
            T delta = x[3*t+d] - x[3*s+d];
            T image = T(w[3*e])*h[9*b+d] + T(w[3*e+1])*h[9*b+3+d]
                    + T(w[3*e+2])*h[9*b+6+d];
            out[3*e+d] = delta + image;
        }
    """
    if reverse:
        body = """
        #pragma unroll
        for (int d=0; d<3; ++d) {
            T g = x[3*e+d];
            if (s != t) {
                atomicAdd(out+3*t+d, g);
                atomicAdd(out+3*s+d, -g);
            }
        }
        """
        if cell_grad:
            body += """
        // Reduce complete warps locally. Mixed-frame warps use the same
        // formula with separate destinations, including periodic self images.
        unsigned mask = __activemask();
        bool uniform = mask == 0xffffffffu && __all_sync(mask, b == __shfl_sync(mask,b,0));
        #pragma unroll
        for (int j=0; j<3; ++j) {
            T weight = T(w[3*e+j]);
            #pragma unroll
            for (int d=0; d<3; ++d) {
                T v = weight * x[3*e+d];
                if (uniform) {
                    #pragma unroll
                    for (int off=16; off; off/=2) v += __shfl_down_sync(mask,v,off);
                    if (threadIdx.x % 32 != 0) continue;
                }
                if (v != T(0)) atomicAdd(dh+9*b+3*j+d, v);
            }
        }
        """
    extra = "T* dh" if reverse else "const T* h"
    return f"""
    using I = long long;
    using T = {scalar_type(dtype)};
    extern "C" __global__ void run(const T* x, const {scalar_type(index)}* edges,
        const {scalar_type(shift)}* w, const {scalar_type(graph)}* batch,
        T* out, {extra}, I n, I m, I cells) {{
        for (I e=I(blockIdx.x)*blockDim.x+threadIdx.x; e<m; e+=I(gridDim.x)*blockDim.x) {{
            I s=edges[e], t=edges[m+e];
            if (s<0 || s>=n || t<0 || t>=n) {{ asm("trap;"); return; }}
            I b=batch[s];
            if (b<0 || b>=cells) {{ asm("trap;"); return; }}
            {body}
        }}
    }}
    """


def apply_edges(x, edges, weights, batch, cells, *, lattice=None, cell_grad=False):
    """Gather displacements or scatter their adjoints without per-edge cells."""
    n, m = batch.size(0), edges.size(1)
    reverse = lattice is None
    if reverse:
        out = x.new_zeros((n, 3))
        h = x.new_zeros((cells if cell_grad else 0, 3, 3))
    else:
        out = x.new_empty((m, 3))
        h = lattice
    source = edge_source(
        x.dtype, edges.dtype, weights.dtype, batch.dtype, reverse, cell_grad
    )
    tensors = [v.contiguous() for v in (x, edges, weights, batch, out, h)]
    launch(source, tensors, (n, m, cells), m)
    return out, h
