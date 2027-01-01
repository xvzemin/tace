################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Tile the frozen CG and rotary distance heads as a single batched matrix program."""

from functools import lru_cache

import torch

from equivariantx.ops.common.cuda.pointwise import launch, real_source


@lru_cache(maxsize=4)
def kernel(first, eps, layers, densities):
    # One density head follows each CG head. TECE adds one rotary head per pair.
    stride = 1 + layers // densities
    width = 64 * stride
    bias = (
        f"Real av0=bias[l*{width}+ch],av1=bias[l*{width}+ch+32];"
        if first
        else "Real av0=bias[l*64+ch],av1=bias[l*64+ch+32];"
    )
    ind = (
        f"I p=l*{width}+ch, xi=i*{width * densities}+p, xd=xi+rows*{width * densities};"
        if first
        else "I xi=(l*rows*2+i)*64+ch,xd=xi+rows*64;I p=l*64+ch;"
    )
    if first:
        src = f"((x[xi]+av0)+dst[(l*nt+t[i])*{width}+ch])+src[(l*nt+s[i])*{width}+ch]"
        src2 = (
            src.replace("xi]", "xi+32]").replace("av0", "av1").replace("ch]", "ch+32]")
        )
    else:
        src, src2 = "x[xi]+av0", "x[xi+32]+av1"
    norm = f"""
    {ind} {bias}
    Real a={src},b={src2};
    Real av=sum(a+b)/64.f;a-=av;b-=av;
    Real inv=rsqrt(sum(a*a+b*b)/64.f+Real({float(eps).hex()}));a*=inv;b*=inv;
    Real u=x[xd],v=x[xd+32],mean=sum(u+v)/64.f,cov=sum(u*a+v*b)/64.f;
    Real za=a*gain[p]+shift[p], zb=b*gain[p+32]+shift[p+32];
    Real sa=1.f/(1.f+exp(-za)),sb=1.f/(1.f+exp(-zb));
    Real ha=za*sa,hb=zb*sb;
    Real da=(u-mean-a*cov)*inv*gain[p]*sa*(1.f+za*(1.f-sa));
    Real db=(v-mean-b*cov)*inv*gain[p+32]*sb*(1.f+zb*(1.f-sb));
    """
    if first:
        ids = f"""I block=warp/{stride},i=block%rows,l=block/rows;
        int head=warp%{stride},ch=lane+head*64;
        I layer=l*{stride - 1}+(head==2);"""
        end = """
        if(head==1){
          Real raw=sum(ha*dw[l*64+lane]+hb*dw[l*64+lane+32])+dbias[l];
          Real dot=sum(da*dw[l*64+lane]+db*dw[l*64+lane+32]);
          if(!lane){Real d=tanh(raw*raw); D[l*total+offset+i]=d; DD[l*total+offset+i]=dot*(2.f*raw)*(1.f-d*d);}
        }else{
          I k=(layer*2*rows+i)*64+lane;
          stage[k]=ha;stage[k+32]=hb;stage[k+rows*64]=da;stage[k+rows*64+32]=db;
        }"""
    else:
        ids = "I i=warp%rows,l=warp/rows;int ch=lane;"
        end = """I k=(l*total+offset+i)*64+ch; H[k]=ha;H[k+32]=hb; DH[k]=da;DH[k+32]=db;"""
    return (
        """
    using I=long long;
    __device__ Real sum(Real a){
      #pragma unroll
      for(int d=16;d;d/=2)a+=__shfl_xor_sync(0xffffffff,a,d);
      return a;
    }
    extern "C" __global__ void run(const Real* x,const I* s,const I* t,const Real* src,
      const Real* dst,const Real* bias,const Real* gain,const Real* shift,const Real* dw,const Real* dbias,
      Real* stage,Real* H,Real* DH,Real* D,Real* DD,I rows,I total,I offset,I nt){
      int lane=threadIdx.x%32;
      for(I warp=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32;warp<rows*"""
        + str(layers + densities if first else layers)
        + """;
          warp+=I(gridDim.x)*blockDim.x/32){"""
        + ids
        + norm
        + end
        + "}}"
    )


@torch.library.custom_op(
    "eqx_tace_7m::batch_radial", mutates_args=(), device_types="cuda"
)
def batch_radial(
    f: torch.Tensor,
    df: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    p: list[torch.Tensor],
    eps1: float,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w, src, dst, bias, g1, b1, w2, b2, g2, s2, dw, db = p
    n, layers, densities = len(f), len(w2), len(dw)
    h, dh = (f.new_empty((layers, n, 64)) for _ in range(2))
    d, dd = (f.new_empty((densities, n, 1)) for _ in range(2))
    for lo in range(0, n, 16384):
        sl = slice(lo, lo + 16384)
        r = len(f[sl])
        pre = torch.cat((f[sl], df[sl]), 0) @ w
        buf = f.new_empty((layers, 2 * r, 64))
        outputs = (buf, h, dh, d, dd)
        extra = (r, n, lo, src.shape[1])
        launch(
            real_source(kernel(True, eps1, layers, densities), f.dtype),
            (pre, s[sl], t[sl], src, dst, bias, g1, b1, dw, db, *outputs),
            extra,
            r * 32 * (layers + densities),
        )
        mid = torch.bmm(buf, w2)
        launch(
            real_source(kernel(False, eps2, layers, densities), f.dtype),
            (mid, s[sl], t[sl], src, dst, b2, g2, s2, dw, db, *outputs),
            extra,
            r * 32 * layers,
        )
    return h, d, dh, dd


@batch_radial.register_fake
def fake_batch(f, df, s, t, p, eps1, eps2):
    return tuple(
        f.new_empty((p[j].size(0), f.size(0), k)) for j, k in ((6, 64), (10, 1)) * 2
    )
