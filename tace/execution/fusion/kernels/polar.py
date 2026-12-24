################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Streaming Gaussian interactions and their force-loss derivatives."""

import math
import operator
from functools import cache

import torch

from equivariantx.ops.common.cuda.pointwise import launch
from tace.models.spherical.polar import (
    COULOMB,
    FIELD_CONSTANT,
    SIGMA,
    SPIN_SCALE,
    WIDTHS,
)


def reciprocal_modes(cell, periodic, cutoff):
    """Enumerate the nonzero half sphere of each periodic cell, in graph order."""
    cell = cell.double()
    cell = torch.where(periodic[:, None, None], cell, torch.eye(3, device=cell.device))
    a, b, c = cell.unbind(1)
    dual = torch.stack(
        (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)),
        1,
    )
    det = (a * dual[:, 0]).sum(-1)
    if not bool((torch.isfinite(det) & det.ne(0)).all()):
        raise ValueError("Periodic Polar requires finite, nonsingular cells.")
    reciprocal = (2 * math.pi * dual) / det[:, None, None]
    bounds = (cell.norm(dim=-1) * (cutoff / (2 * math.pi)) + 1e-12).long()
    sides = 2 * bounds + 1
    # Pack consecutive half-box indices into one bit mask per warp.
    sizes = sides.prod(-1) // 2 * periodic
    warps = (sizes + 31) // 32
    groups = torch.repeat_interleave(warps)
    if not groups.numel():
        return groups.new_empty((0, 3)), groups
    starts = warps.cumsum(0) - warps
    mask, counts = groups.new_empty((2, groups.numel()), dtype=torch.int32)
    radius2 = float(cutoff**2 * (1 + 8e-15))
    src = (
        f"constexpr double radius2 = {radius2.hex()};\n"
        + r"""
using I = long long;
extern "C" __global__ void run(
    const double* basis, const I* sides, const I* sizes, const I* starts,
    const I* groups, unsigned* mask, int* counts, const I* ends, I* modes,
    I* owner, I n, I emit) {
    const int lane = threadIdx.x % 32;
    for (I w=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32; w<n;
         w+=I(gridDim.x)*blockDim.x/32) {
        I graph=groups[w], size=sizes[graph];
        I t=32*(w-starts[graph])+lane;
        I u=size+1+t;
        const I* side=sides+3*graph;
        I xy=u/side[2];
        I a=xy/side[1]-side[0]/2, b=xy%side[1]-side[1]/2, c=u%side[2]-side[2]/2;
        if (!emit) {
            double k2[3];
            #pragma unroll
            for (int d=0; d<3; ++d) {
                const double* r=basis+9*graph+d;
                double k=__dmul_rn(double(a),r[0])+__dmul_rn(double(b),r[3])
                        +__dmul_rn(double(c),r[6]);
                k2[d]=__dmul_rn(k,k);
            }
            // Match the reduction order of torch.sum on contiguous triples at the cutoff.
            double norm2=(k2[0]+k2[2])+k2[1];
            unsigned bits=__ballot_sync(0xffffffff,t<size && norm2<=radius2);
            if (lane==0) { mask[w]=bits; counts[w]=__popc(bits); }
        } else {
            unsigned bits=mask[w];
            if (bits & (1u<<lane)) {
                I j=ends[w]-__popc(bits>>lane);
                modes[3*j]=a;
                modes[3*j+1]=b;
                modes[3*j+2]=c;
                owner[j]=graph;
            }
        }
    }
}
"""
    )
    args = (
        reciprocal.contiguous(),
        sides.contiguous(),
        sizes,
        starts,
        groups,
        mask,
        counts,
    )
    dummy = groups.new_empty(0)
    n = groups.numel()
    launch(src, (*args, dummy, dummy, dummy), (n, 0), 32 * n)
    ends = counts.cumsum(0)
    owner = groups.new_empty(int(ends[-1]))
    modes = groups.new_empty((owner.numel(), 3))
    launch(src, (*args, ends, modes, owner), (n, 1), 32 * n)
    return modes, owner


@cache
def weight_source(order):
    # a = C exp(-rate x)/(x V), b = a (1 - exp(-gamma_s x)), x = |k|².
    rates = ", ".join((0.5 * (width**2 + SIGMA**2)).hex() for width in WIDTHS)
    return (
        f"""
constexpr int order={order}, W={len(WIDTHS)};
constexpr double gamma_s={SPIN_SCALE.hex()}, C={FIELD_CONSTANT.hex()};
__device__ constexpr double rates[W]={{{rates}}};
"""
        + r"""
using I=long long;
extern "C" __global__ void run(
    const double* k2, const double* volume, const double* weights,
    const double* g, const double* u, const double* v,
    double* gx, double* gv, double* out, I count) {
    for (I i=I(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=I(blockDim.x)*gridDim.x) {
        double x=k2[i], V=volume[i];
        double screen=order ? 0. : -expm1(-gamma_s*x);
        double du=order==2 ? u[i] : 0., dv=order==2 ? v[i]/V : 0.;
        double sx=0., sv=0.;
        #pragma unroll
        for (int j=0; j<W; ++j) {
            I t=i*2*W+j;
            if (!order) {
                double a=C*exp(-rates[j]*x)/(x*V);
                out[t]=a;
                out[t+W]=a*screen;
                continue;
            }
            double a=weights[t], b=weights[t+W];
            double h=rates[j]+1./x, p=gamma_s*(a-b);
            double ax=-h*a, bx=p-h*b;
            double ga=g[t], gb=g[t+W];
            if (order==1) {
                sx+=ax*ga+bx*gb;
                sv-=a*ga+b*gb;
            } else {
                double h2=h*h+1./(x*x);
                double axx=h2*a, bxx=h2*b-(2*h+gamma_s)*p;
                out[t]=du*ax-dv*a;
                out[t+W]=du*bx-dv*b;
                sx+=ga*(du*axx-dv*ax)+gb*(du*bxx-dv*bx);
                sv+=ga*(2*dv*a-du*ax)+gb*(2*dv*b-du*bx);
            }
        }
        if (order) { gx[i]=sx; gv[i]=sv/V; }
    }
}
"""
    )


@torch.library.custom_op(
    "tace_polar::mode_weights", mutates_args=(), device_types="cuda"
)
def mode_weights(args: list[torch.Tensor], order: int) -> list[torch.Tensor]:
    """Evaluate reciprocal Gaussian weights or their first and second adjoints."""
    k2, volume, *extra = args
    if order not in (0, 1, 2) or len(extra) != 2 * order:
        raise ValueError("Invalid Gaussian weight derivative order.")
    if (
        k2.ndim != 1
        or k2.shape != volume.shape
        or any(t.dtype != torch.float64 for t in args)
    ):
        raise ValueError("Gaussian weights require float64 wave norms and volumes.")
    if order:
        shape = (k2.numel(), 2, len(WIDTHS))
        if any(t.shape != shape for t in extra[:2]) or any(
            t.shape != k2.shape for t in extra[2:]
        ):
            raise ValueError("Invalid Gaussian weight adjoints.")
    out = weight_shapes(args, order)
    unused = k2.new_empty(0)
    tensors = [t.contiguous() for t in args] + [unused] * (6 - len(args))
    tensors.extend(out[:2] if order else (unused, unused))
    tensors.append(out[-1] if order != 1 else unused)
    launch(weight_source(order), tensors, (k2.numel(),), k2.numel())
    return out


@mode_weights.register_fake
def weight_shapes(args, order):
    x = args[0]
    out = [x.new_empty(x.shape), x.new_empty(x.shape)] if order else []
    if order != 1:
        out.append(x.new_empty((x.numel(), 2, len(WIDTHS))))
    return out


def weight_setup(ctx, inputs, output):
    args, ctx.order = inputs
    if not ctx.order:
        args = [*args, output[0].detach()]
    ctx.save_for_backward(*args)


def weight_backward(ctx, grad):
    if ctx.order == 2:
        raise RuntimeError("Gaussian weights support derivatives through second order.")
    out = mode_weights([*ctx.saved_tensors, *grad], ctx.order + 1)
    if ctx.order:
        return [out[0], out[1], None, out[2]], None
    return out, None


mode_weights.register_autograd(weight_backward, setup_context=weight_setup)


def preamble(order, geometry, lanes=32):
    # The tangent of the adjoint supplies the force-loss VJP.
    return (
        f"""
#define ORDER {order}
#define LANES {lanes}
#define GEOMETRY {int(geometry)}
constexpr int W = {len(WIDTHS)};
constexpr double C = {COULOMB.hex()};
constexpr double variance = {SIGMA**2};
constexpr double screening = {2 * SPIN_SCALE};
"""
        + r"""
using I = long long;
struct Dual {
    double x, t;
    __device__ Dual(double x=0., double t=0.): x(x), t(t) {}
    __device__ Dual operator+(Dual b) const { return {x+b.x, t+b.t}; }
    __device__ Dual operator-(Dual b) const { return {x-b.x, t-b.t}; }
    __device__ Dual operator*(Dual b) const { return {x*b.x, t*b.x+x*b.t}; }
    __device__ double value() const { return ORDER == 2 ? t : x; }
};
__device__ inline double reduce(double a) {
    for (int off=LANES/2; off>0; off/=2)
        a += __shfl_down_sync(0xffffffff, a, off);
    return a;
}
"""
    )


@torch.library.custom_op(
    "tace_polar::mode_vectors", mutates_args=(), device_types="cuda"
)
def mode_vectors(
    modes: torch.Tensor,
    owner: torch.Tensor,
    ptr: torch.Tensor,
    x: torch.Tensor,
    volume: torch.Tensor,
    transpose: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project integer modes onto the reciprocal basis or sum their cell adjoints."""
    count = modes.size(0)
    graphs = ptr.numel() - 1
    if (
        modes.shape != (count, 3)
        or owner.shape != (count,)
        or ptr.ndim != 1
        or graphs < 1
        or any(t.dtype != torch.long for t in (modes, owner, ptr))
        or x.dtype != torch.float64
        or volume.dtype != torch.float64
        or x.shape != ((count, 3) if transpose else (graphs, 3, 3))
        or volume.shape != ((count,) if transpose else (graphs,))
        or any(t.device != x.device for t in (modes, owner, ptr, volume))
    ):
        raise ValueError("Invalid reciprocal mode indices, cell vectors or volumes.")
    # Target 128 modes per tile without per-mode matrix storage.
    stride = graphs * 128
    tiles = min(4096, max(1, (count + stride - 1) // stride)) if transpose else 1
    out = x.new_empty((tiles, graphs, 3, 3) if transpose else (count, 3))
    vol = x.new_empty((tiles, graphs) if transpose else (count,))
    source = (
        preamble(0, False)
        + r"""
extern "C" __global__ void run(
    const I* modes,const I* owner,const I* ptr,const double* x,const double* volume,double* y,double* vol,
    I n,I graphs,I tiles,I transpose) {
    I start=I(blockIdx.x)*blockDim.x+threadIdx.x,step=I(gridDim.x)*blockDim.x;
    if(!transpose) {
        for(I t=start;t<n;t+=step) {
            const I *m=modes+3*t;
            const double *b=x+9*owner[t];
            vol[t]=volume[owner[t]];
            #pragma unroll
            for(int j=0;j<3;++j)
                y[3*t+j]=__dmul_rn(double(m[0]),b[j])+__dmul_rn(double(m[1]),b[3+j])
                        +__dmul_rn(double(m[2]),b[6+j]);
        }
        return;
    }
    const int lane=threadIdx.x%32;
    for(I w=start/32;w<graphs*tiles;w+=step/32) {
        I graph=w%graphs,tile=w/graphs;
        double s[9]={}, v=0.;
        for(I t=ptr[graph]+tile*32+lane;t<ptr[graph+1];t+=tiles*32) {
            v+=volume[t];
            #pragma unroll
            for(int j=0;j<9;++j)
                s[j]+=double(modes[3*t+j/3])*x[3*t+j%3];
        }
        #pragma unroll
        for(int j=0;j<9;++j) {
            double value=reduce(s[j]);
            if(!lane) y[9*w+j]=value;
        }
        v=reduce(v);
        if(!lane) vol[w]=v;
    }
}
"""
    )
    args = (
        modes.contiguous(),
        owner.contiguous(),
        ptr.contiguous(),
        x.contiguous(),
        volume.contiguous(),
        out,
        vol,
    )
    launch(
        source,
        args,
        (count, graphs, tiles, int(transpose)),
        32 * graphs * tiles if transpose else count,
    )
    return (out.sum(0), vol.sum(0)) if transpose else (out, vol)


@mode_vectors.register_fake
def fake_mode_vectors(modes, owner, ptr, x, volume, transpose):
    n = ptr.numel() - 1 if transpose else modes.size(0)
    return x.new_empty((n, 3, 3) if transpose else (n, 3)), x.new_empty(n)


def vector_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3])
    ctx.transpose = inputs[-1]


def vector_backward(ctx, grad, grad_vol):
    return (
        None,
        None,
        None,
        *mode_vectors(*ctx.saved_tensors, grad, grad_vol, not ctx.transpose),
        None,
    )


mode_vectors.register_autograd(vector_backward, setup_context=vector_setup)


PAIR_CAPACITY = 1 << 19  # At most 200 MiB for five widths and five radial orders.
PAIRS_PER_NODE = 80


def radial_preamble(order, geometry):
    coefficients = ", ".join(
        ((-1) ** i / ((2 * i + 2 * order + 5) * math.factorial(i))).hex()
        for i in range(15)
    )
    return (
        preamble(order, geometry)
        + r"""
// B_m = (1/r d/dr)^m erf(r / (sqrt(2)*sigma)) / r.
__device__ inline void radial(double r2, double var, double *b) {
    double t = 0.5*r2/var, a = 0.7978845608028654*C/sqrt(var);
    if (t < 0.5) {
        // Evaluate the highest Boys function once, then recurse down to F_0.
        constexpr double coeff[15]={BOYS_COEFFICIENTS};
        double sum=0., e=exp(-t);
        #pragma unroll
        for (int i=14; i>=0; --i) sum=sum*t+coeff[i];
        b[2+ORDER]=sum;
        #pragma unroll
        for (int m=1+ORDER; m>=0; --m) b[m]=(e+2*t*b[m+1])*(1./(2*m+1));
        #pragma unroll
        for (int m=0; m<=2+ORDER; ++m) {
            b[m] *= a;
            a *= -1./var;
        }
    } else {
        double ir2=1./r2;
        b[0]=C*erf(sqrt(t))/sqrt(r2);
        a *= exp(-t);
        #pragma unroll
        for (int m=1; m<=2+ORDER; ++m) {
            b[m] = (a-(2*m-1)*b[m-1])*ir2;
            a *= -1./var;
        }
    }
}
__device__ inline void pair_values(double r2, int w, double2 *coeff) {
    constexpr double widths[W]={WIDTH_VALUES};
    double full[5], broad[5];
    const double var=variance+widths[w]*widths[w];
    radial(r2,var,full);
    radial(r2,var+screening,broad);
    #pragma unroll
    for (int m=0; m<=2+ORDER; ++m)
        coeff[m]={full[m],full[m]-broad[m]};
}
""".replace("WIDTH_VALUES", ", ".join(map(str, WIDTHS))).replace(
            "BOYS_COEFFICIENTS", coefficients
        )
    )


@cache
def pair_kernel():
    return (
        radial_preamble(2, False)
        + r"""
extern "C" __global__ void run(
    const double* x, const I* batch, const I* ptr, const I* offsets,
    double2* table, I capacity, I sites) {
    const int lane=threadIdx.x & 31;
    for (I i=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32; i<sites;
         i+=I(gridDim.x)*blockDim.x/32) {
        const I graph=batch[i];
        if (graph<0) continue;
        const I start=ptr[graph], row=i-start;
        const I base=offsets[graph]+row*(row-1)/2;
        for (I col=lane; col<row && base+col<capacity; col+=32) {
            double r2=0.;
            #pragma unroll
            for (int d=0; d<3; ++d) {
                const double dx=x[3*i+d]-x[3*(start+col)+d];
                r2+=dx*dx;
            }
            #pragma unroll 1
            for (int w=0; w<W; ++w) {
                double2 coeff[5];
                pair_values(r2,w,coeff);
                #pragma unroll
                for (int m=0; m<5; ++m)
                    table[(5*w+m)*capacity+base+col]=coeff[m];
            }
        }
    }
}
"""
    )


@cache
def kernel(order, geometry=True):
    return (
        radial_preamble(order, geometry)
        + r"""
__device__ inline Dual dot(const Dual *d, const Dual *m) {
    return d[0]*m[1] + d[1]*m[2] + d[2]*m[3];
}
__device__ inline void project(const Dual *d, const Dual *b, const Dual *src, double *y) {
    Dual z=dot(d,src);
    y[0]+=(b[0]*src[0]-b[1]*z).value();
    #pragma unroll
    for (int k=0; k<3; ++k)
        y[1+k]+=((b[1]*src[0]-b[2]*z)*d[k]-b[1]*src[1+k]).value();
}
// Gradient in d of a^T K(d) c, with K(-d) = K(d)^T.
__device__ inline void gradient(const Dual *d, const Dual *b, const Dual *a,
                                const Dual *c, double *dx) {
    Dual A=dot(d,a), B=dot(d,c);
    Dual scale=b[1]*a[0]*c[0]+b[2]*(A*c[0]-a[0]*B-dot(a+1,c))-b[3]*A*B;
    #pragma unroll
    for (int k=0; k<3; ++k) {
        dx[k]+=(scale*d[k]+b[1]*(a[k+1]*c[0]-a[0]*c[k+1])
                -b[2]*(a[k+1]*B+c[k+1]*A)).value();
    }
}

extern "C" __global__ void run(
    const double* x, const double* q, const I* batch, const I* ptr,
#if ORDER == 1
    const double* g, double* dx, double* dq,
#elif ORDER == 2
    const double* g, const double* u, const double* v,
    double* dx, double* dq, double* y,
#else
    double* y,
#endif
    const I* offsets, const double2* table, I capacity, I sites) {
    const int lane = threadIdx.x & 31;
    for (I i=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32; i<sites;
         i+=I(gridDim.x)*blockDim.x/32) {
        const I graph=batch[i];
        const I begin=graph<0 ? 0 : ptr[graph], end=graph<0 ? 0 : ptr[graph+1];
        double force[3]={}, charge[8]={};
        #pragma unroll 1
        for (int w=0; w<W; ++w) {
            double field[8]={};
            for (I j=begin+lane; j<end; j+=32) {
                if (j==i) continue;
                Dual d[3];
                double r2=0., dt=0.;
                #pragma unroll
                for (int k=0; k<3; ++k) {
                    d[k]=x[3*i+k]-x[3*j+k];
                    r2+=d[k].x*d[k].x;
#if ORDER == 2
                    d[k].t=u[3*i+k]-u[3*j+k];
                    dt+=d[k].x*d[k].t;
#endif
                }
                const I row=max(i,j)-begin, col=min(i,j)-begin;
                const I index=offsets[graph]+row*(row-1)/2+col;
                double2 coeff[5];
                if (index<capacity) {
                    #pragma unroll
                    for (int m=0; m<=2+ORDER; ++m)
                        coeff[m]=table[(5*w+m)*capacity+index];
                } else {
                    pair_values(r2,w,coeff);
                }
                #pragma unroll
                for (int s=0; s<2; ++s) {
                    Dual b[4], qi[4], qj[4], gi[4], gj[4];
                    #pragma unroll
                    for (int m=0; m<3+(ORDER>0); ++m) {
                        b[m]=s ? coeff[m].y : coeff[m].x;
#if ORDER == 2
                        b[m].t=dt*(s ? coeff[m+1].y : coeff[m+1].x);
#endif
                    }
                    #pragma unroll
                    for (int k=0; k<4; ++k) {
                        int c=s*4+k;
                        qi[k]=q[8*i+c];
                        qj[k]=q[8*j+c];
#if ORDER >= 1
                        gi[k]=g[((2*i+s)*W+w)*4+k];
                        gj[k]=g[((2*j+s)*W+w)*4+k];
#endif
#if ORDER == 2
                        qi[k].t=v[8*i+c];
                        qj[k].t=v[8*j+c];
#endif
                    }
#if ORDER != 1
                    project(d,b,qj,field+4*s);
#endif
#if ORDER >= 1
                    project(d,b,gj,charge+4*s);
#if GEOMETRY
                    gradient(d,b,gi,qj,force);
                    gradient(d,b,qi,gj,force);
#endif
#endif
                }
            }
#if ORDER != 1
            #pragma unroll
            for (int c=0; c<8; ++c) {
                double sum=reduce(field[c]);
                if (!lane) y[((2*i+c/4)*W+w)*4+c%4]=sum;
            }
#endif
        }
#if ORDER >= 1
#if GEOMETRY
        #pragma unroll
        for (int k=0; k<3; ++k) {
            double sum=reduce(force[k]);
            if (!lane) dx[3*i+k]=sum;
        }
#endif
        #pragma unroll
        for (int c=0; c<8; ++c) {
            double sum=reduce(charge[c]);
            if (!lane) dq[8*i+c]=sum;
        }
#endif
    }
}
"""
    )


@torch.library.custom_op("tace_polar::pair_table", mutates_args=(), device_types="cuda")
def pair_table(
    x: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    offsets: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Tabulate charge and spin radial derivatives for unordered molecular pairs."""
    if x.dtype != torch.float64 or x.shape != (batch.numel(), 3):
        raise ValueError("Polar pair positions must have shape [nodes, 3] in float64.")
    table = x.new_empty((len(WIDTHS), 5, capacity, 2))
    if capacity:
        launch(
            pair_kernel(),
            (x.contiguous(), batch.contiguous(), ptr.contiguous(), offsets, table),
            (capacity, x.size(0)),
            32 * x.size(0),
            threads=128,
        )
    return table


@pair_table.register_fake
def fake_pair_table(x, batch, ptr, offsets, capacity):
    return x.new_empty((len(WIDTHS), 5, capacity, 2))


def molecular_pairs(x, batch, ptr, counts, nodes):
    """Pack the lower triangle per molecule, evaluating uncached pairs on demand."""
    pairs = counts * (counts - 1) // 2
    offsets = pairs.cumsum(0) - pairs
    capacity = torch.sym_min(
        PAIR_CAPACITY, nodes * torch.sym_min(PAIRS_PER_NODE, nodes // 2)
    )
    return offsets, pair_table(x.detach(), batch.long(), ptr.long(), offsets, capacity)


def apply(order, x, q, batch, ptr, offsets, table, *derivatives, geometry=True):
    if x.dtype != torch.float64 or q.dtype != torch.float64:
        raise TypeError("Gaussian multipoles require float64 positions and sources.")
    if x.shape != (batch.numel(), 3) or q.shape != (x.shape[0], 2, 4):
        raise ValueError("Expected positions [N, 3] and multipoles [N, 2, 4].")
    args = (
        x.contiguous(),
        q.contiguous(),
        batch.long().contiguous(),
        ptr.long().contiguous(),
    )
    outputs = []
    if order:
        outputs.extend(
            (x.new_empty(x.shape if geometry else (0,)), q.new_empty(q.shape))
        )
    if order != 1:
        outputs.append(q.new_empty((x.shape[0], 2, len(WIDTHS), 4)))
    launch(
        kernel(order, geometry),
        (*args, *(t.contiguous() for t in derivatives), *outputs, offsets, table),
        (table.size(2), x.shape[0]),
        32 * x.shape[0],
        threads=128,
    )
    return tuple(outputs)


@torch.library.custom_op("tace_polar::potential", mutates_args=(), device_types="cuda")
def potential(
    x: torch.Tensor,
    q: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    offsets: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    return apply(0, x, q, batch, ptr, offsets, table)[0]


@potential.register_fake
def fake_potential(x, q, batch, ptr, offsets, table):
    return q.new_empty((x.shape[0], 2, len(WIDTHS), 4))


@torch.library.custom_op("tace_polar::vjp", mutates_args=(), device_types="cuda")
def vjp(
    x: torch.Tensor,
    q: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    offsets: torch.Tensor,
    table: torch.Tensor,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply(1, x, q, batch, ptr, offsets, table, g)


@vjp.register_fake
def fake_vjp(x, q, batch, ptr, offsets, table, g):
    return x.new_empty(x.shape), q.new_empty(q.shape)


@torch.library.custom_op(
    "tace_polar::vjp_backward", mutates_args=(), device_types="cuda"
)
def vjp_backward(
    x: torch.Tensor,
    q: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    offsets: torch.Tensor,
    table: torch.Tensor,
    g: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return apply(2, x, q, batch, ptr, offsets, table, g, u, v)


@vjp_backward.register_fake
def fake_vjp_backward(x, q, batch, ptr, offsets, table, g, u, v):
    return x.new_empty(x.shape), q.new_empty(q.shape), g.new_empty(g.shape)


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def backward(ctx, grad):
    dx, dq = vjp(*ctx.saved_tensors, grad)
    return dx, dq, None, None, None, None


def double_backward(ctx, u, v):
    dx, dq, dg = vjp_backward(*ctx.saved_tensors, u, v)
    return dx, dq, None, None, None, None, dg


potential.register_autograd(backward, setup_context=setup)
vjp.register_autograd(double_backward, setup_context=setup)


AXIS_MODES = 256
PHASE_CAPACITY = 1 << 25  # 512 MiB of double2 values


def axis_rows(nodes, capacity, max_rows):
    # Keep the three-axis layout for systems too large for the paired table.
    return torch.sym_ite(nodes * max_rows <= capacity, max_rows, max_rows // 2)


def phase_capacity(nodes, modes, capacity, max_rows):
    # Switch to axis factors when the direct table for 128 atoms would fill up.
    rows = axis_rows(nodes, capacity, max_rows)
    limit = nodes * rows + torch.sym_ite(modes * 128 >= capacity, 0, capacity)
    full = torch.sym_min(modes * torch.sym_min(nodes, 128), capacity)
    return torch.sym_min(full, limit)


def factored_phases(x, k, values):
    rows = axis_rows(x.size(0), PHASE_CAPACITY, 6 * AXIS_MODES)
    return k.size(0) * 128 >= PHASE_CAPACITY and values.size(0) == rows * x.size(0)


def axis_phases(x, batch, modes, owner, reciprocal, values):
    """Tabulate lattice phases, combining two axes when the cell fits."""
    codes = modes.new_empty(modes.size(0), dtype=torch.long)
    rows = axis_rows(x.size(0), PHASE_CAPACITY, 6 * AXIS_MODES)
    graphs = owner[:, None].expand_as(modes)
    bounds = modes.new_zeros((2, reciprocal.size(0), 3))
    bounds[0].scatter_reduce_(0, graphs, modes, "amin")
    bounds[1].scatter_reduce_(0, graphs, modes, "amax")
    src = (
        f"constexpr int width={AXIS_MODES}, rows={rows};\n"
        + r"""
using I = long long;
struct Axes {
    int a,b,c,nb,nc,pairs;
    I low[3];
    bool paired;
    __device__ Axes(const I* lo, const I* hi, I graph) {
        I d[3];
        bool valid=true;
        #pragma unroll
        for (int i=0; i<3; ++i) {
            low[i]=lo[3*graph+i];
            I high=hi[3*graph+i];
            valid &= low[i]>=-width/2 && high<width/2;
            d[i]=high-low[i]+1;
        }
        // Prefer x,y for the original complex multiplication order.
        c=2;
        if (d[0]*d[1]+d[2]>rows) {
            if (d[1]>d[c]) c=1;
            if (d[0]>d[c]) c=0;
        }
        a=(c==0 ? 1 : 0);
        b=(c==2 ? 1 : 2);
        nb=d[b]; nc=d[c]; pairs=d[a]*nb;
        paired=valid && pairs+nc<=rows;
    }
};
__device__ inline double2 phase(const double* r, const double* b, I m) {
    double t=(b[0]*r[0]+b[1]*r[1]+b[2]*r[2])*m;
    double2 z;
    sincos(t,&z.y,&z.x);
    return z;
}
extern "C" __global__ void run(
    const double* x, const I* batch, const I* modes, const I* owner,
    const I* lo, const I* hi, const double* basis,
    I* codes, double2* values, I nodes, I count) {
    const I start=I(blockIdx.x)*blockDim.x+threadIdx.x, step=I(gridDim.x)*blockDim.x;
    for (I m=start; m<count; m+=step) {
        Axes f(lo,hi,owner[m]);
        const I* v=modes+3*m;
        if (f.paired) {
            // Two table offsets fit in one word under PHASE_CAPACITY.
            I ab=(v[f.a]-f.low[f.a])*f.nb+v[f.b]-f.low[f.b];
            I c=f.pairs+v[f.c]-f.low[f.c];
            codes[m]=ab*nodes+((c*nodes)<<32);
        } else {
            I a=v[0]+width/2, b=v[1]+width/2, c=v[2]+width/2;
            codes[m]=a>=0 && a<width && b>=0 && b<width && c>=0 && c<width
                ? -2-a-width*(b+width*c) : -1;
        }
    }
    for (I j=start; j<rows*nodes; j+=step) {
        I i=j%nodes, row=j/nodes, graph=batch[i];
        const double* r=x+3*i;
        const double* b=basis+9*graph;
        Axes f(lo,hi,graph);
        if (!f.paired) {
            if (row<3*width)
                values[j]=phase(r,b+3*(row/width),row%width-width/2);
        } else if (row<f.pairs) {
            double2 u=phase(r,b+3*f.a,row/f.nb+f.low[f.a]);
            double2 v=phase(r,b+3*f.b,row%f.nb+f.low[f.b]);
            values[j]={u.x*v.x-u.y*v.y,u.y*v.x+u.x*v.y};
        } else if (row<f.pairs+f.nc) {
            values[j]=phase(r,b+3*f.c,row-f.pairs+f.low[f.c]);
        }
    }
}
"""
    )
    launch(
        src,
        (
            x.contiguous(),
            batch.long().contiguous(),
            modes.long().contiguous(),
            owner.long().contiguous(),
            *bounds.unbind(),
            reciprocal.contiguous(),
            codes,
            values,
        ),
        (x.size(0), modes.size(0)),
        max(modes.size(0), values.size(0)),
    )
    return codes, values


def phases(x, k, owner, ptr, batch, modes, reciprocal):
    # Include layout constants in the compiled graph's cache key.
    return phase_table(
        x, k, owner, ptr, batch, modes, reciprocal, PHASE_CAPACITY, 6 * AXIS_MODES
    )


@torch.library.custom_op(
    "tace_polar::phase_table", mutates_args=(), device_types="cuda"
)
def phase_table(
    x: torch.Tensor,
    k: torch.Tensor,
    owner: torch.Tensor,
    ptr: torch.Tensor,
    batch: torch.Tensor,
    modes: torch.Tensor,
    reciprocal: torch.Tensor,
    capacity: int,
    max_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache packed Fourier phases or their separable lattice factors."""
    if any(t.dtype != torch.float64 for t in (x, k, reciprocal)):
        raise TypeError("Polar positions and reciprocal vectors must be float64.")
    if capacity != PHASE_CAPACITY or max_rows != 6 * AXIS_MODES:
        raise ValueError("Invalid Polar phase table layout.")
    values = x.new_empty((phase_capacity(x.size(0), k.size(0), capacity, max_rows), 2))
    if factored_phases(x, k, values):
        return axis_phases(x, batch, modes, owner, reciprocal, values)
    owner, ptr = owner.long().contiguous(), ptr.long().contiguous()
    offsets = ptr.diff()[owner].cumsum(0) - ptr[owner + 1]
    launch(
        r"""
using I = long long;
extern "C" __global__ void run(
    const double* x, const double* k, const I* owner, const I* ptr,
    const I* offsets, double2* values, I count, I capacity) {
    const int lane=threadIdx.x & 31;
    for (I m=(I(blockIdx.x)*blockDim.x+threadIdx.x)/32; m<count;
         m+=I(gridDim.x)*blockDim.x/32) {
        const I graph=owner[m], offset=offsets[m];
        for (I i=ptr[graph]+lane; i<ptr[graph+1] && offset+i<capacity; i+=32) {
            double t=k[3*m]*x[3*i]+k[3*m+1]*x[3*i+1]+k[3*m+2]*x[3*i+2];
            double2 p;
            sincos(t, &p.y, &p.x);
            values[offset+i]=p;
        }
    }
}
""",
        (x.contiguous(), k.contiguous(), owner, ptr, offsets, values),
        (k.size(0), values.size(0)),
        32 * k.size(0),
        threads=128,
    )
    return offsets, values


@phase_table.register_fake
def fake_phases(x, k, owner, ptr, batch, modes, reciprocal, capacity, max_rows):
    return (
        owner.new_empty(owner.shape, dtype=torch.long),
        x.new_empty((phase_capacity(x.size(0), k.size(0), capacity, max_rows), 2)),
    )


@cache
def cell_tangent_kernel():
    """Flag cells with a nonzero wave-vector or Gaussian-weight tangent."""
    return (
        preamble(0, False)
        + r"""
extern "C" __global__ void run(
    const I* ptr, const double* uk, const double* uw, int* active, I graphs) {
    for (I graph=blockIdx.x; graph<graphs; graph+=gridDim.x) {
        const I begin=ptr[graph], end=ptr[graph+1];
        bool changed=false;
        for (I i=3*begin+threadIdx.x; i<3*end && !changed; i+=blockDim.x)
            changed=uk[i]!=0.;
        for (I i=2*W*begin+threadIdx.x; i<2*W*end && !changed; i+=blockDim.x)
            changed=uw[i]!=0.;
        int value=__syncthreads_or(changed);
        if (!threadIdx.x) active[graph]=value;
    }
}
"""
    )


@cache
def spectral_kernel(
    order, to_modes, geometry=True, axis_modes=0, lanes=32, rows=0, channels=1
):
    # A = Fourier transform of a monopole and a dipole. The adjoint reuses
    # both A q and sum_w W_w A g_w without expanding the multipoles.
    return (
        preamble(order, geometry, lanes)
        + f"\n#define TO_MODES {int(to_modes)}\n"
        + f"#define CHANNELS {channels}\n"
        + f"#define AXES {axis_modes}\n#define AXIS_ROWS {rows}\n"
        + r"""
__device__ inline Dual dot3(const Dual *k, const Dual *q) {
    double value=0., tangent=0.;
    #pragma unroll
    for (int d=0; d<3; ++d) {
        value+=k[d].x*q[d].x;
        tangent+=k[d].t*q[d].x;
        tangent+=k[d].x*q[d].t;
    }
    return {value, tangent};
}

struct Phase {
    double c, s, dtheta;
    __device__ Phase(const Dual *k, const Dual *x, const double2* table, I code, I i, I size) {
        Dual p=dot3(k,x);
#if AXES
        if (code>=0) {
            double2 u=table[(code&0xffffffff)+i];
            double2 v=table[(code>>32)+i];
            c=u.x*v.x-u.y*v.y;
            s=u.y*v.x+u.x*v.y;
        } else if (code!=-1) {
            I n=size/AXIS_ROWS;
            code=-code-2;
            double2 a=table[(code%AXES)*n+i];
            double2 b=table[(AXES+(code/AXES)%AXES)*n+i];
            double2 d=table[(2*AXES+code/(AXES*AXES))*n+i];
            double cr=a.x*b.x-a.y*b.y, sr=a.y*b.x+a.x*b.y;
            c=cr*d.x-sr*d.y;
            s=sr*d.x+cr*d.y;
#else
        if (code+i<size) {
            double2 z=table[code+i];
            c=z.x;
            s=z.y;
#endif
        } else {
            sincos(p.x, &s, &c);
        }
        dtheta=p.t;
    }
    __device__ void add(Dual q, Dual mu, Dual *z) const {
        // d[e^(-i theta) (q - i mu)] = e^(-i theta) (dq - i dm).
        double dq=q.t-dtheta*mu.x, dm=mu.t+dtheta*q.x;
        z[0].x+=c*q.x;
        z[0].x-=s*mu.x;
        z[1].x-=s*q.x;
        z[1].x-=c*mu.x;
        z[0].t+=c*dq;
        z[0].t-=s*dm;
        z[1].t-=s*dq;
        z[1].t-=c*dm;
    }
    __device__ void adjoint(const Dual *z, Dual &a, Dual &b) const {
        a.x=c*z[0].x-s*z[1].x;
        b.x=-s*z[0].x-c*z[1].x;
        a.t=c*z[0].t-s*z[1].t+dtheta*b.x;
        b.t=-s*z[0].t-c*z[1].t-dtheta*a.x;
    }
};
__device__ inline Dual broadcast(Dual a) {
    if (LANES==1) return a;
    double x=reduce(a.x), t=reduce(a.t);
    return {__shfl_sync(0xffffffff, x, 0), __shfl_sync(0xffffffff, t, 0)};
}

// The field adjoint is fixed when differentiating its projection.
template<bool tangent>
__device__ inline void project_probe(const Dual* w, const double* g, Dual* probe) {
    #pragma unroll
    for (int l=0; l<W; ++l) {
        #pragma unroll
        for (int d=0; d<4; ++d) {
            const double v=g[4*l+d];
            probe[d].x+=w[l].x*v;
            if (tangent) probe[d].t+=w[l].t*v;
        }
    }
}

template<bool frozen> struct Cell { static constexpr bool fixed=frozen; };

extern "C" __global__ void run(
    const double* x, const double* q, const double* wave, const double* weights,
    const I* group, const I* ptr,
#if ORDER > 0
    const double* g,
#if ORDER == 2
    const double* ux, const double* uq, const double* uk, const double* uw,
#endif
    double* dx, double* dq, double* dk, double* dw,
#endif
#if ORDER != 1
    double* field,
#endif
    double* modes, const I* offsets, const double2* table,
#if ORDER == 2 && !GEOMETRY && !TO_MODES
    const int* active,
#endif
    I capacity, I count) {
    // The source-only VJP needs the transform of the field adjoint, not A q.
    constexpr bool probe_only=ORDER==1 && !GEOMETRY;
    constexpr int D=ORDER==0 || probe_only ? 2 : 4;
    constexpr int STRIDE=ORDER==2 ? 2*D : D;
    const int lane=threadIdx.x & (LANES-1);
    constexpr int S=CHANNELS;
    const int spin=(blockIdx.y*S) & 1;
    const int tile=TO_MODES ? 0 : blockIdx.y*S/2;
    const int stride=TO_MODES ? LANES : 32*(gridDim.y*S/2);
    for (I a=(I(blockIdx.x)*blockDim.x+threadIdx.x)/LANES; a<count;
         a+=I(gridDim.x)*blockDim.x/LANES) {
        const I begin=ptr[group[a]], end=ptr[group[a]+1];
#if TO_MODES && ORDER == 1 && GEOMETRY
        // For A = sum exp(-ikr) (q - i k.mu) and G = sum_l w_l G_l,
        // differentiate 2 Re(conj(G) A) using the same pass over the atoms.
        const I row=2*a+spin;
        const double *k = wave + 3*a;
        double da[3][2]={}, dg[3][2]={}, spectrum[W][2]={};
        double real=0, imag=0;
        Dual kv[3]={k[0], k[1], k[2]};
        for (I i=begin+lane; i<end; i+=LANES) {
            const I j=2*i+spin;
            const double *s=q+4*j, *r=x+3*i;
            Dual rv[3]={r[0],r[1],r[2]};
            Phase phase(kv,rv,table,offsets[a],i,capacity);
            const double c=phase.c, t=phase.s;
            const double mu=k[0]*s[1]+k[1]*s[2]+k[2]*s[3];
            const double ar=c*s[0]-t*mu, ai=-t*s[0]-c*mu;
            real+=ar; imag+=ai;
            double scalar=0, dipole[3]={};
            #pragma unroll
            for (int l=0; l<W; ++l) {
                const double *u=g+4*(W*j+l);
                const double w=weights[row*W+l];
                const double dot=k[0]*u[1]+k[1]*u[2]+k[2]*u[3];
                spectrum[l][0]+=c*u[0]; spectrum[l][0]-=t*dot;
                spectrum[l][1]-=t*u[0]; spectrum[l][1]-=c*dot;
                scalar+=w*u[0];
                #pragma unroll
                for (int d=0; d<3; ++d) dipole[d]+=w*u[d+1];
            }
            const double dip=k[0]*dipole[0]+k[1]*dipole[1]+k[2]*dipole[2];
            const double gr=c*scalar-t*dip, gi=-t*scalar-c*dip;
            // dA/dk = -i (r A + exp(-ikr) mu) for each source.
            #pragma unroll
            for (int d=0; d<3; ++d) {
                da[d][0]+=r[d]*ai; da[d][0]-=t*s[d+1];
                da[d][1]-=r[d]*ar; da[d][1]-=c*s[d+1];
                dg[d][0]+=r[d]*gi; dg[d][0]-=t*dipole[d];
                dg[d][1]-=r[d]*gr; dg[d][1]-=c*dipole[d];
            }
        }
        real=reduce(real); imag=reduce(imag);
        double br=0, bi=0;
        #pragma unroll
        for (int l=0; l<W; ++l) {
            double gr=reduce(spectrum[l][0]), gi=reduce(spectrum[l][1]);
            br+=weights[row*W+l]*gr; bi+=weights[row*W+l]*gi;
            if (!lane) dw[row*W+l]=2*(real*gr+imag*gi);
        }
        #pragma unroll
        for (int d=0; d<3; ++d) {
            double r1=reduce(da[d][0]),i1=reduce(da[d][1]);
            double r2=reduce(dg[d][0]),i2=reduce(dg[d][1]);
            if (!lane) dk[row*3+d]=2*(br*r1+bi*i1+real*r2+imag*i2);
        }
        if (!lane) {
            modes[4*row]=real; modes[4*row+1]=imag;
            modes[4*row+2]=br; modes[4*row+3]=bi;
        }
#else
#if ORDER == 2 && TO_MODES && !GEOMETRY
        // One weight tangent per mode, shared by all atoms of its graph.
        bool weight_tangent=false;
        #pragma unroll
        for (int l=0; l<S*W; ++l) weight_tangent |= uw[W*(2*a+spin)+l]!=0;
#else
        constexpr bool weight_tangent=ORDER==2;
#endif
        struct Accumulator {
            Dual modes[D];
            double v[3], grad[4], out[4*W], gw[W];
        } acc[S]={};
        auto run_pass = [&](int pass, auto cell) {
            constexpr bool fixed=decltype(cell)::fixed;
            for (I b=begin+lane+32*tile; b<end; b+=stride) {
                const I i=TO_MODES ? b : a, m=TO_MODES ? a : b;
                Dual r[3], k[3];
                #pragma unroll
                for (int d=0; d<3; ++d) {
                    r[d]=x[3*i+d]; k[d]=wave[3*m+d];
#if ORDER == 2
                    r[d].t=ux[3*i+d];
                    if (!fixed) k[d].t=uk[3*m+d];
#endif
                }
                Phase phase(k,r,table,offsets[m],i,capacity);
                #pragma unroll
                for (int o=0; o<S; ++o) {
                    const I j=2*i+spin+o, h=2*m+spin+o;
                    Dual src[4], w[W], *z=acc[o].modes;
                    auto &total=acc[o];
                    #pragma unroll
                    for (int d=0; d<4; ++d) {
                        src[d]=q[4*j+d];
#if ORDER == 2
                        src[d].t=uq[4*j+d];
#endif
                    }
                    #pragma unroll
                    for (int l=0; l<W; ++l) {
                        w[l]=weights[W*h+l];
#if ORDER == 2
                        if (!fixed) w[l].t=uw[W*h+l];
#endif
                    }
                    Dual mu=dot3(k,src+1);
#if ORDER > 0
                    Dual probe[4];
                    if (weight_tangent) project_probe<true>(w,g+4*W*j,probe);
                    else project_probe<false>(w,g+4*W*j,probe);
                    Dual dip=dot3(k,probe+1);
#endif
#if TO_MODES
                    if (pass==0) {
                        if (!probe_only) phase.add(src[0],mu,z);
#if ORDER > 0
                        phase.add(probe[0],dip,z+D-2);
#endif
                        continue;
                    }
#else
                    #pragma unroll
                    for (int t=0; t<D; ++t) {
                        z[t]=modes[STRIDE*h+t];
#if ORDER == 2
                        z[t].t=modes[STRIDE*h+D+t];
#endif
                    }
#endif
                    Dual aq,bq;
                    phase.adjoint(z,aq,bq);
#if ORDER > 0
                    Dual ag,bg;
                    phase.adjoint(z+D-2,ag,bg);
                    Dual slope=bg*src[0]-ag*mu+bq*probe[0]-aq*dip;
                    #pragma unroll
                    for (int d=0; d<3; ++d) {
#if TO_MODES
                        total.v[d]+=(slope*r[d]+bg*src[1+d]+bq*probe[1+d]).value();
#else
                        total.v[d]+=(slope*k[d]).value();
                        total.grad[1+d]+=(bg*k[d]).value();
#endif
                    }
#if TO_MODES
                    #pragma unroll
                    for (int l=0; l<W; ++l) {
                        const double *p=g+4*(W*j+l);
                        total.gw[l]+=(aq*p[0]+bq*(k[0]*p[1]+k[1]*p[2]+k[2]*p[3])).value();
                    }
#else
                    total.grad[0]+=ag.value();
#endif
#endif
#if !TO_MODES && ORDER != 1
                    // Share the scalar and vector components across Gaussian widths.
                    Dual component[4]={aq,bq*k[0],bq*k[1],bq*k[2]};
                    #pragma unroll
                    for (int l=0; l<W; ++l) {
                        #pragma unroll
                        for (int d=0; d<4; ++d) {
#if ORDER == 2
                            total.out[4*l+d]+=w[l].x*component[d].t;
                            if (!fixed) total.out[4*l+d]+=w[l].t*component[d].x;
#else
                            total.out[4*l+d]+=w[l].x*component[d].x;
#endif
                        }
                    }
#endif
                }
            }
#if TO_MODES
            if (pass==0) {
                #pragma unroll
                for (int o=0; o<S; ++o) {
                    const int channel=spin+o;
                    Dual *z=acc[o].modes;
                    #pragma unroll
                    for (int t=0; t<D; ++t) {
                        z[t]=broadcast(z[t]);
                        if (!lane) {
                            modes[STRIDE*(2*a+channel)+t]=z[t].x;
#if ORDER == 2
                            modes[STRIDE*(2*a+channel)+D+t]=z[t].t;
#endif
                        }
                    }
                }
            }
#endif
        };
#if ORDER == 2 && !GEOMETRY && !TO_MODES
        // The inverse transform shares one cell across all modes of an atom.
        if (active[group[a]]) run_pass(0,Cell<false>{});
        else run_pass(0,Cell<true>{});
#else
        run_pass(0,Cell<false>{});
#if TO_MODES && ORDER > 0 && GEOMETRY
        run_pass(1,Cell<false>{});
#endif
#endif
        #pragma unroll
        for (int o=0; o<S; ++o) {
            auto &total=acc[o];
            I row=2*(a+count*tile)+spin+o;
#if ORDER > 0 && GEOMETRY
            #pragma unroll
            for (int d=0; d<3; ++d) {
                double sum=reduce(total.v[d]);
                if (!lane) (TO_MODES ? dk : dx)[3*row+d]=2*sum;
            }
#endif
#if ORDER > 0
#if TO_MODES
#if GEOMETRY
            #pragma unroll
            for (int l=0; l<W; ++l) {
                double sum=reduce(total.gw[l]);
                if (!lane) dw[W*row+l]=2*sum;
            }
#endif
#else
            #pragma unroll
            for (int d=0; d<4; ++d) {
                double sum=reduce(total.grad[d]);
                if (!lane) dq[4*row+d]=2*sum;
            }
#endif
#endif
#if !TO_MODES && ORDER != 1
            #pragma unroll
            for (int l=0; l<4*W; ++l) {
                double sum=reduce(total.out[l]);
                if (!lane) field[4*W*row+l]=2*sum;
            }
#endif
        }
#endif
    }
}
"""
    )


def spectral_apply(
    order,
    x,
    q,
    k,
    w,
    batch,
    ptr,
    owner,
    mode_ptr,
    offsets,
    table,
    *derivatives,
    geometry=True,
):
    n, m = x.shape[0], k.shape[0]
    if any(t.dtype != torch.float64 for t in (x, q, k, w, table, *derivatives)):
        raise TypeError("Reciprocal Polar requires float64 tensors.")
    if q.shape != (n, 2, 4) or k.shape != (m, 3) or w.shape != (m, 2, len(WIDTHS)):
        raise ValueError("Invalid Polar multipoles, wave vectors or Gaussian weights.")
    modes = x.new_empty((m, 2, (2, 4 if geometry else 2, 8)[order]))
    # Distribute long inverse transforms across warps, bounding scratch by atom count.
    large_spectrum = m >= 16384
    tiles = 4 if large_spectrum and n <= 16384 else 1
    args = tuple(t.contiguous() for t in (x, q, k, w))
    extra = tuple(t.contiguous() for t in derivatives)
    outputs = []
    if order:
        outputs.extend(
            (
                x.new_empty((tiles, n, 2, 3) if geometry else (0,)),
                q.new_empty((tiles, n, 2, 4)),
                k.new_empty((m, 2, 3) if geometry else (0,)),
                w.new_empty(w.shape if geometry else (0,)),
            )
        )
    if order != 1:
        outputs.append(q.new_empty((tiles, n, 2, len(WIDTHS), 4)))
    axis_modes = AXIS_MODES if factored_phases(x, k, table) else 0
    phase_rows = axis_rows(n, PHASE_CAPACITY, 6 * AXIS_MODES) if axis_modes else 0
    # Share each factored lattice phase across charge and spin. Geometry
    # adjoints keep separate accumulators to limit register pressure.
    channels = 2 if axis_modes and (order == 0 or not geometry) else 1
    for to_modes, group, starts in ((True, owner, ptr), (False, batch, mode_ptr)):
        rows = group.numel()
        starts = starts.long().contiguous()
        cell_args = ()
        if order == 2 and not geometry and not to_modes:
            graphs = starts.numel() - 1
            active = starts.new_empty(graphs, dtype=torch.int32)
            launch(
                cell_tangent_kernel(),
                (starts, extra[-2], extra[-1], active),
                (graphs,),
                graphs * 256,
            )
            cell_args = (active,)
        # Large spectra reuse the same source across adjacent wave vectors.
        lanes = 1 if to_modes and large_spectrum else 32
        launch(
            spectral_kernel(
                order, to_modes, geometry, axis_modes, lanes, phase_rows, channels
            ),
            (
                *args,
                group.long().contiguous(),
                starts,
                *extra,
                *outputs,
                modes,
                offsets.long().contiguous(),
                table.contiguous(),
                *cell_args,
            ),
            (table.size(0), rows),
            lanes * rows,
            threads=128,
            groups=(2 // channels) * (1 if to_modes else tiles),
        )
    if order and geometry:
        outputs[0] = outputs[0].sum((0, 2))
        outputs[2] = outputs[2].sum(1)
    if order:
        outputs[1] = outputs[1].sum(0) if tiles > 1 else outputs[1][0]
    if order != 1:
        outputs[-1] = outputs[-1].sum(0) if tiles > 1 else outputs[-1][0]
    return tuple(outputs)


@torch.library.custom_op("tace_polar::reciprocal", mutates_args=(), device_types="cuda")
def reciprocal(
    x: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    owner: torch.Tensor,
    mode_ptr: torch.Tensor,
    offsets: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    return spectral_apply(0, x, q, k, w, batch, ptr, owner, mode_ptr, offsets, table)[0]


@reciprocal.register_fake
def fake_reciprocal(x, q, k, w, batch, ptr, owner, mode_ptr, offsets, table):
    return q.new_empty((x.shape[0], 2, len(WIDTHS), 4))


@torch.library.custom_op(
    "tace_polar::reciprocal_vjp", mutates_args=(), device_types="cuda"
)
def reciprocal_vjp(
    x: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    owner: torch.Tensor,
    mode_ptr: torch.Tensor,
    offsets: torch.Tensor,
    table: torch.Tensor,
    g: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return spectral_apply(1, x, q, k, w, batch, ptr, owner, mode_ptr, offsets, table, g)


@reciprocal_vjp.register_fake
def fake_reciprocal_vjp(x, q, k, w, batch, ptr, owner, mode_ptr, offsets, table, g):
    return (
        x.new_empty(x.shape),
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        w.new_empty(w.shape),
    )


@torch.library.custom_op(
    "tace_polar::reciprocal_vjp_backward", mutates_args=(), device_types="cuda"
)
def reciprocal_vjp_backward(
    x: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    batch: torch.Tensor,
    ptr: torch.Tensor,
    owner: torch.Tensor,
    mode_ptr: torch.Tensor,
    offsets: torch.Tensor,
    table: torch.Tensor,
    g: torch.Tensor,
    ux: torch.Tensor,
    uq: torch.Tensor,
    uk: torch.Tensor,
    uw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return spectral_apply(
        2, x, q, k, w, batch, ptr, owner, mode_ptr, offsets, table, g, ux, uq, uk, uw
    )


@reciprocal_vjp_backward.register_fake
def fake_reciprocal_vjp_backward(
    x, q, k, w, batch, ptr, owner, mode_ptr, offsets, table, g, ux, uq, uk, uw
):
    return (
        x.new_empty(x.shape),
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        w.new_empty(w.shape),
        g.new_empty(g.shape),
    )


def spectral_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def spectral_backward(ctx, grad):
    return (
        *reciprocal_vjp(*ctx.saved_tensors, grad),
        None,
        None,
        None,
        None,
        None,
        None,
    )


def spectral_double_backward(ctx, ux, uq, uk, uw):
    dx, dq, dk, dw, dg = reciprocal_vjp_backward(*ctx.saved_tensors, ux, uq, uk, uw)
    return dx, dq, dk, dw, None, None, None, None, None, None, dg


reciprocal.register_autograd(spectral_backward, setup_context=spectral_setup)
reciprocal_vjp.register_autograd(spectral_double_backward, setup_context=spectral_setup)


@torch.library.custom_op(
    "tace_polar::parameter_vjp", mutates_args=(), device_types="cuda"
)
def parameter_vjp(
    inputs: list[torch.Tensor], order: int, periodic: bool
) -> list[torch.Tensor]:
    """Return the source and field adjoints of a differentiated training graph."""
    fn = spectral_apply if periodic else apply
    outputs = fn(order, *inputs, geometry=False)
    return [outputs[1], outputs[-1]] if order == 2 else [outputs[1]]


@parameter_vjp.register_fake
def fake_parameter_vjp(inputs, order, periodic):
    outputs = [torch.empty_like(inputs[1], memory_format=torch.contiguous_format)]
    if order == 2:
        outputs.append(inputs[1].new_empty((inputs[0].size(0), 2, len(WIDTHS), 4)))
    return outputs


def prune_polar_gradients(graph):
    """Skip geometric adjoint outputs only when all consumers select source or field."""
    ops = torch.ops.tace_polar
    variants = {
        ops.vjp.default: (1, False, (1,)),
        ops.vjp_backward.default: (2, False, (1, 2)),
        ops.reciprocal_vjp.default: (1, True, (1,)),
        ops.reciprocal_vjp_backward.default: (2, True, (1, 4)),
    }
    count = 0
    for node in graph.nodes:
        variant = variants.get(node.target)
        if variant is None or node.kwargs:
            continue
        order, periodic, keep = variant
        if not all(
            user.target is operator.getitem and user.args[1] in keep
            for user in node.users
        ):
            continue
        node.target = ops.parameter_vjp.default
        node.args = (list(node.args), order, periodic)
        node.meta["val"] = [node.meta["val"][i] for i in keep]
        for user in list(node.users):
            user.args = (node, keep.index(user.args[1]))
        count += 1
    return count
