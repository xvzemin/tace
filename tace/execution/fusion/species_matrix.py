################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Grouped order-one and order-two projections from frozen species tables."""

from functools import lru_cache
from typing import NamedTuple

import torch

from equivariantx.ops.common.cuda.pointwise import real_source
from equivariantx.ops.common.cuda.runtime import kernels, runtime

from .channel_matrix import restore


class SpeciesOrder(NamedTuple):
    order: torch.Tensor
    ends: torch.Tensor


def species_order(types, elements):
    """Sort once per structure, retaining the real atom count during replay."""
    keys, order = types.sort()
    ends = torch.searchsorted(keys, torch.arange(1, elements + 1, device=keys.device))
    return SpeciesOrder(order, ends)


@lru_cache(maxsize=64)
def source(a, b, d, scale1, scale2, reverse):
    width = a + b
    # One block owns a 16x64 output tile. Both row sets share one accumulator.
    code = f"""
    extern "C" __global__ void run(const Real* X,const Real* A,const Real* B,
        Real* Y,const long long* ends,int elements,long long sa,long long sb) {{
      int lo=0,hi=elements;
      while(lo<hi){{
          int mid=(hi+lo)/2;
          if(ends[mid]*{d}/16+mid<blockIdx.y)lo=mid+1;
          else hi=mid;
      }}
      if(lo==elements)return;
      int begin=lo ? ends[lo-1]*{d}:0, end=ends[lo]*{d};
      int row=begin+16*(int(blockIdx.y)-lo-begin/16);
      if(row>=end)return;
      const int w=threadIdx.x/32,l=threadIdx.x%32;
      A+=lo*sa; B+=lo*sb;
      __shared__ Real x[16][16],wt[16][65];
      Real sum[4][2]={{}};
      #pragma unroll 1
      for(int k=0;k<{64 if reverse else width};k+=16){{
        int t=threadIdx.x;
        #pragma unroll
        for(int r=t/16;r<16;r+=8)
            x[r][t%16]=row+r<end?X[(row+r)*{64 if reverse else width}+k+t%16]:0.f;
        #pragma unroll
        for(int j=0;j<8;++j){{
    """
    if reverse:
        code += f"""
            int c=blockIdx.x*64+t/16+j*8;
            const Real* p=c<{a}? A+c*64:B+(c-{a})*64;
            wt[t%16][c%64]=p[k+t%16]*(c<{a}?Real({scale1:.17e}):Real({scale2:.17e}));
        """
    else:
        code += f"""
            int c=k+t/64+j*2;
            const Real* p=c<{a}? A+c*64:B+(c-{a})*64;
            wt[c%16][t%64]=p[t%64]*(c<{a}?Real({scale1:.17e}):Real({scale2:.17e}));
        """
    return (
        code
        + f"""
        }}
        __syncthreads();
        #pragma unroll
        for(int kk=0;kk<16;++kk){{
            #pragma unroll
            for(int i=0;i<4;++i){{
                Real v=x[w+i*4][kk];
                sum[i][0]=fma(v,wt[kk][l],sum[i][0]);
                sum[i][1]=fma(v,wt[kk][l+32],sum[i][1]);
            }}
        }}
        __syncthreads();
      }}
      #pragma unroll
      for(int i=0;i<4;++i){{
        int r=row+w+i*4;
        if(r<end){{
            Real* p=Y+r*{width if reverse else 64}+blockIdx.x*64+l;
            p[0]=sum[i][0];p[32]=sum[i][1];
        }}
      }}
    }}"""
    )


def project(x, paths, weights, ends, reverse):
    if (
        not x.is_cuda
        or x.dtype not in (torch.float32, torch.float64)
        or not x.is_contiguous()
        or ends.dtype != torch.long
        or ends.device != x.device
        or not ends.is_contiguous()
        or any(
            w.dtype != x.dtype
            or w.device != x.device
            or w.stride(-1) != 1
            or len(w) != len(ends)
            for w in weights
        )
        or any(
            p[4] != 64 or q[4] != 64 or p[5] != q[5] or (p[3] + q[3]) % 64
            for p, q in paths
        )
    ):
        raise ValueError(
            "Grouped projection requires packed FP32/FP64 release matrices with 64 output channels."
        )
    n = len(x)
    output = sum((p[3] + q[3] if reverse else 64) * p[5] for p, q in paths)
    y = x.new_empty(n, output)
    a, b = weights
    code = [
        real_source(source(p[3], q[3], p[5], p[6], q[6], reverse), x.dtype)
        for p, q in paths
    ]
    table = kernels(code, x.device)
    calls = []
    start = dest = 0
    for src, (p, q) in zip(code, paths, strict=True):
        d, ci = p[5], p[3] + q[3]
        mw, ow = (64, ci) if reverse else (ci, 64)
        args = [
            x.data_ptr() + x.element_size() * start,
            a.data_ptr() + x.element_size() * p[1],
            b.data_ptr() + x.element_size() * q[1],
            y.data_ptr() + x.element_size() * dest,
            ends.data_ptr(),
            len(ends),
            a.stride(0),
            b.stride(0),
        ]
        calls.append((table[src], args, ow // 64, n * d // 16 + len(ends), 128, 0))
        start += n * d * mw
        dest += n * d * ow
    runtime().launch(calls, torch.cuda.current_stream(x.device).cuda_stream)
    return y


class SpeciesProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, paths, weights, order, ends):
        ctx.paths, ctx.weights, ctx.order, ctx.ends = paths, weights, order, ends
        ctx.spec = tuple((p[5], 64) for p, q in paths)
        return restore(project(x, paths, weights, ends, False), ctx.spec, order, len(x))

    @staticmethod
    def backward(ctx, g):
        dy = restore(g, ctx.spec, ctx.order, len(g), True)
        return (
            project(dy, ctx.paths, ctx.weights, ctx.ends, True),
            None,
            None,
            None,
            None,
        )
