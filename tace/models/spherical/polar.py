################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Spin-resolved Gaussian multipoles and self-consistent polarization."""

import math

import torch
from e3nn import o3
from torch import nn

from ..linear import e3nnLinear, torchLinear
from ..long_range import gaussian_radial, isolated_pairs, reciprocal_pairs
from ..merge import get_merge_layer
from .base import LongRangeInteraction, LongRangeProduct
from .fused import UuuTensorProduct
from .nonlinear import get_nonlinear_layer

FIELD_CONSTANT = 1 / 5.526349406e-3
COULOMB = FIELD_CONSTANT / (4 * math.pi)
SIGMA = 1.5
WIDTHS = (0.5, 0.8, 1.2, SIGMA, 3.0)
SPIN_ALPHA = 0.5
SPIN_SCALE = 1 / (4 * SPIN_ALPHA**2)
K_CUTOFF = 1.5 * 2.25 * 2**0.3 / min(WIDTHS)
SOURCE = "0e+1o+0e+1o"
POTENTIAL = "5x0e+5x1o+5x0e+5x1o"
PAIR_INPUTS = ("polar_atom", "polar_index", "polar_pair_i", "polar_pair_j")
POLAR_INPUTS = (
    "polar_nodes",
    "polar_modes",
    "polar_owner",
    *PAIR_INPUTS,
    "polar_periodic_nodes",
)


def prepare_polar(data, *, higher_order=False):
    """Select real atoms and reciprocal modes before differentiating the geometry."""
    cell = data["lattice"]
    ptr = data["ptr"]
    charge, spin = data["total_charge"], data["total_spin"]
    if "pbc" not in data:
        data["pbc"] = cell.ne(0).any(dim=(-2, -1))[:, None].expand(-1, 3)
    pbc = data["pbc"]
    if pbc.shape != (len(cell), 3) or pbc.dtype != torch.bool:
        raise ValueError("Polar requires boolean pbc with shape [graphs, 3].")
    counts = ptr.diff()
    valid = torch.isfinite(charge) & torch.isfinite(spin) & (spin >= 0)
    empty = (counts == 0) & ((charge != 0) | (spin > 1))
    periodic = pbc.any(-1)
    if cell.is_cuda and not higher_order:
        from tace.execution.planner import enabled

        if enabled():
            nodes = torch.arange(data["positions"].shape[0], device=cell.device)
            batch = data["batch"].long()
            index = batch.clamp(0, len(cell) - 1)
            packed = (batch == index) & (nodes >= ptr[index]) & (nodes < ptr[index + 1])
            supported = valid.all() & ~empty.any() & (periodic == pbc.all(-1)).all()
            supported &= (
                (ptr[0] == 0) & (counts >= 0).all() & (ptr[-1] <= nodes.numel())
            )
            supported &= (packed | (nodes >= ptr[-1])).all()
            n, use_kernel, has_cell, n_periodic = torch.stack(
                (ptr[-1], supported, periodic.any(), (periodic * counts).sum())
            ).tolist()
            if use_kernel:
                from tace.execution.fusion.kernels import polar

                if has_cell:
                    data["polar_modes"], data["polar_owner"] = polar.reciprocal_modes(
                        cell.detach(), periodic, K_CUTOFF
                    )
                    if n_periodic < n:
                        # Skip molecular rows in the Fourier table, not in graph IDs.
                        skip = ((~periodic) * counts).cumsum(0)
                        offsets = torch.repeat_interleave(
                            skip, counts * periodic, output_size=n_periodic
                        )
                        data["polar_periodic_nodes"] = nodes[:n_periodic] + offsets
                data["polar_nodes"] = nodes[:n]
                return
    nodes = torch.arange(int(ptr[-1]), device=cell.device)
    batch = data["batch"][nodes]
    if not bool(valid.all()):
        raise ValueError(
            "Polar requires finite total_charge and nonnegative total_spin."
        )
    if bool(empty.any()):
        raise ValueError("Empty structures cannot carry a net charge or spin.")
    if bool((periodic & ~pbc.all(-1)).any()):
        raise ValueError("Polar supports only molecules and fully periodic cells.")
    volume = torch.linalg.det(cell.detach()[periodic])
    if not bool((torch.isfinite(volume) & volume.ne(0)).all()):
        raise ValueError("Periodic Polar requires finite, nonsingular cells.")
    data["polar_nodes"] = nodes
    data["polar_modes"], data["polar_owner"], *pairs = reciprocal_pairs(
        cell, batch, periodic, 2 * math.pi / K_CUTOFF
    )
    pairs.extend(isolated_pairs(batch, periodic))
    data.update(zip(PAIR_INPUTS, pairs, strict=True))


def reduce_by(x, index, size):
    return x.new_zeros((size, *x.shape[1:])).index_add(0, index, x)


def charge_spin(full, broad):
    """Stack the Coulomb kernel and its screened spin counterpart."""
    return torch.stack((full, full - broad), dim=-2)


def pair_field(dr, source, radial):
    """Contract Gaussian monopoles and dipoles with their analytic derivatives."""
    b0, b1, b2 = radial
    q, mu = source[..., :1], source[..., 1:]
    dot = (mu * dr[:, None]).sum(-1, keepdim=True)
    scalar = b0 * q - b1 * dot
    vector = (b1 * q - b2 * dot)[..., None] * dr[:, None, None]
    vector = vector - b1[..., None] * mu[:, :, None]
    return torch.cat((scalar[..., None], vector), -1)


class GaussianField:
    """Project Gaussian charge and screened spin densities onto five widths."""

    def __init__(self, data):
        nodes = data["polar_nodes"]
        self.batch = data["batch"][nodes]
        self.positions = positions = data["positions"][nodes].double()
        self.size = data["lattice"].shape[0]
        widths = positions.new_tensor(WIDTHS)
        self.vector_scale = math.pi * math.sqrt(1.5) * widths
        self.scalar_scale = math.sqrt(4 * math.pi)
        self.ptr = data["ptr"] if "polar_atom" not in data else None
        if self.ptr is not None and (
            "polar_modes" not in data or "polar_periodic_nodes" in data
        ):
            from tace.execution.fusion.kernels.polar import molecular_pairs

            counts = self.ptr.diff()
            self.molecular_batch = self.batch
            n = positions.shape[0]
            if "polar_periodic_nodes" in data:
                periodic = data["pbc"].all(-1)
                self.molecular_batch = torch.where(periodic[self.batch], -1, self.batch)
                counts = counts * ~periodic
                n -= data["polar_periodic_nodes"].size(0)
            self.pairs = molecular_pairs(
                positions, self.molecular_batch, self.ptr, counts, n
            )
        if "polar_modes" not in data:
            return
        modes, owner = data["polar_modes"], data["polar_owner"]
        periodic = data["pbc"].all(-1)
        self.periodic = periodic[self.batch]
        cell = torch.where(
            periodic[:, None, None],
            data["lattice"].double(),
            torch.eye(3, device=positions.device, dtype=positions.dtype),
        )
        variance = widths.square() + SIGMA**2
        both = torch.stack((variance, variance + 2 * SPIN_SCALE))
        self_q = COULOMB * math.sqrt(2 / math.pi) * both.rsqrt()
        self.self_q = charge_spin(*self_q.unbind())
        self.self_mu = charge_spin(*(self_q / (3 * both)).unbind())
        a, b, c = cell.unbind(1)
        dual = torch.stack(
            (
                torch.linalg.cross(b, c),
                torch.linalg.cross(c, a),
                torch.linalg.cross(a, b),
            ),
            1,
        )
        det = (a * dual[:, 0]).sum(-1)
        self.spin_zero = FIELD_CONSTANT * SPIN_SCALE / det.abs()
        reciprocal = 2 * math.pi * dual / det[:, None, None]
        if self.ptr is not None:
            from tace.execution.fusion.kernels.polar import (
                mode_vectors,
                mode_weights,
                phases,
            )

            self.mode_ptr = torch.searchsorted(
                owner, torch.arange(self.size + 1, device=owner.device)
            )
            k, volume = mode_vectors(
                modes, owner, self.mode_ptr, reciprocal, det.abs(), False
            )
            self.k = k
            self.weights = mode_weights([k.square().sum(-1), volume], 0)[0]
            self.periodic_nodes = data.get("polar_periodic_nodes")
            if self.periodic_nodes is None:
                self.periodic_positions, self.periodic_ptr, self.periodic_batch = (
                    positions,
                    self.ptr,
                    self.batch,
                )
            else:
                self.periodic_positions = positions[self.periodic_nodes]
                self.periodic_batch = self.batch[self.periodic_nodes]
                self.periodic_ptr = torch.nn.functional.pad(
                    (self.ptr.diff() * periodic).cumsum(0), (1, 0)
                )
            self.owner = owner
            # The reciprocal adjoints differentiate positions and wave vectors directly.
            self.phases = phases(
                self.periodic_positions.detach(),
                k.detach(),
                owner,
                self.periodic_ptr,
                self.periodic_batch,
                modes,
                reciprocal.detach(),
            )
            return
        k = (modes[:, :, None] * reciprocal[owner]).sum(1)
        k2 = k.square().sum(-1)
        volume = det[owner].abs()
        weights = (
            FIELD_CONSTANT
            * torch.exp(-0.5 * k2[:, None] * variance)
            / (k2 * volume)[:, None]
        )
        screened = -torch.expm1(-SPIN_SCALE * k2)
        self.weights = torch.stack((weights, weights * screened[:, None]), 1)
        self.atom, self.index, self.i, self.j = (data[key] for key in PAIR_INPUTS)
        self.dr = positions[self.i] - positions[self.j]
        r2 = self.dr.square().sum(-1)[:, None, None]
        self.radial = tuple(
            COULOMB * charge_spin(*value.unbind(1))
            for value in gaussian_radial(r2, both.sqrt(), max_order=2)
        )
        self.k = k[self.index]
        phase = (positions[self.atom] * self.k).sum(-1, keepdim=True)
        self.cos, self.sin = phase.cos(), phase.sin()

    def spectrum(self, density):
        q = density[self.atom, :, 0]
        dipole = (density[self.atom, :, 1:] * self.k[:, None]).sum(-1)
        real = self.cos * q - self.sin * dipole
        imag = -self.sin * q - self.cos * dipole
        modes = torch.stack((real, imag), -1)
        return reduce_by(modes, self.index, self.weights.shape[0])

    def direct_sum(self, sources):
        values = sources.new_zeros((sources.shape[0], 2, len(WIDTHS), 4))
        for i, j, dr in ((self.i, self.j, self.dr), (self.j, self.i, -self.dr)):
            values = values.index_add(0, i, pair_field(dr, sources[j], self.radial))
        real, imag = self.spectrum(sources)[self.index].unbind(-1)
        potential = self.cos * real - self.sin * imag
        gradient = -(self.sin * real + self.cos * imag)
        components = torch.cat(
            (potential[..., None], gradient[..., None] * self.k[:, None]), -1
        )
        weighted = 2 * components[:, :, None] * self.weights[self.index, :, :, None]
        return values.index_add(0, self.atom, weighted)

    def projections(self, density):
        """Return unscaled charge and spin fields of shape (N, 2, 5, 4)."""
        up, down = density.double().unbind(1)
        sources = torch.stack((up + down, up - down), dim=1)
        if self.ptr is None:
            values = self.direct_sum(sources)
        else:
            from tace.execution.fusion.kernels.polar import potential, reciprocal

            if not hasattr(self, "k"):
                return potential(
                    self.positions, sources, self.batch, self.ptr, *self.pairs
                )
            indices = self.periodic_nodes
            values = reciprocal(
                self.periodic_positions,
                sources if indices is None else sources[indices],
                self.k,
                self.weights,
                self.periodic_batch,
                self.periodic_ptr,
                self.owner,
                self.mode_ptr,
                *self.phases,
            )
            if indices is not None:
                local = potential(
                    self.positions, sources, self.molecular_batch, self.ptr, *self.pairs
                )
                values = local.index_add(0, indices, values)
        periodic = sources * self.periodic[:, None, None]
        # The screened zero mode has a finite limit, unlike the Coulomb mode.
        spin = reduce_by(periodic[:, 1, 0], self.batch, self.size) * self.spin_zero
        zero = torch.stack((torch.zeros_like(spin), spin), -1)[self.batch]
        scalar = values[..., 0] - periodic[..., :1] * self.self_q + zero[..., None]
        vector = values[..., 1:] - periodic[:, :, None, 1:] * self.self_mu[..., None]
        return torch.cat((scalar[..., None], vector), -1)

    def normalize(self, field, external=None):
        scalar, vector = field[..., 0], field[..., 1:]
        if external is not None:
            counts = reduce_by(
                torch.ones_like(self.positions[:, :1]), self.batch, self.size
            )
            center = reduce_by(
                self.positions, self.batch, self.size
            ) / counts.clamp_min(1)
            ext = external[self.batch]
            potential = ((self.positions - center[self.batch]) * ext).sum(-1)
            scalar = (
                scalar
                + torch.stack((potential, torch.zeros_like(potential)), 1)[..., None]
            )
            vector = vector + torch.stack((ext, torch.zeros_like(ext)), 1)[:, :, None]
        return 0.5 * torch.cat(
            (
                scalar * (self.scalar_scale / 20),
                (vector * (self.vector_scale / 0.5)[:, None]).flatten(2),
            ),
            -1,
        ).flatten(1)

    def energy(self, density, field):
        """Read the charge field at the source width and restore the self energy."""
        total = density.double().sum(1)
        local = self.positions * total[:, :1] + total[:, 1:]
        dipole = reduce_by(local, self.batch, self.size)
        onsite = total[:, 0].square() + total[:, 1:].square().sum(-1) / (6 * SIGMA**2)
        onsite = COULOMB / (math.sqrt(math.pi) * SIGMA) * onsite
        pair = (total * field[:, 0, WIDTHS.index(SIGMA)]).sum(-1)
        return 0.5 * reduce_by(onsite + pair, self.batch, self.size), dipole


def fukui_weights(fukui, batch, size):
    """Normalize signed atom weights per graph and spin with a uniform remainder."""
    f = fukui.double()
    count = reduce_by(torch.ones_like(f[:, :1]), batch, size)[batch]
    mean_square = reduce_by(f.square(), batch, size)[batch] / count
    empty = mean_square == 0
    f = torch.where(empty, 1.0, f)
    rms2 = torch.where(empty, 1.0, mean_square)
    magnitude = (f.square() + 1e-6 * rms2).sqrt()
    sums = reduce_by(torch.cat((f, magnitude), dim=-1), batch, size)
    norm, scale = sums[batch].chunk(2, dim=-1)
    regularizer = (0.1 * scale).square()
    return (f * norm + regularizer / count) / (norm.square() + regularizer)


def project(density, fukui, batch, target):
    """Conserve both spin populations and smoothly limit the charge dipole."""
    q = density[..., 0].double()
    weights = fukui_weights(fukui, batch, target.shape[0])
    residual = target - reduce_by(q, batch, target.shape[0])
    q = q + weights * residual[batch]
    mu = density[..., 1:].double()
    total = mu.sum(1, keepdim=True)
    length = total.square().sum(-1, keepdim=True).clamp_min(4.0).sqrt()
    capped = 2 + 2 * torch.tanh((length - 2) / 2)
    mu = mu + 0.5 * (capped / length - 1) * total
    return torch.cat((q[..., None], mu), -1).to(density.dtype)


class Dot(nn.Module):
    """Contract equal degrees to scalars with channel weights in uvu layout."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, channels, channels))
        self.channels = channels

    def forward(self, x, y):
        c = self.channels
        xs, xv = x.split((c, 3 * c), dim=-1)
        ys, yv = y.split((c, 3 * c), dim=-1)
        ws, wv = self.weight.unbind()
        scalar = xs * (ys @ ws.T)
        xv = xv.unflatten(1, (c, 3)).transpose(1, 2)
        yv = yv.unflatten(1, (c, 3)).transpose(1, 2)
        mixed = (yv.reshape(-1, c) @ wv.T).reshape_as(yv)
        vector = (xv * mixed).sum(1)
        return scalar / math.sqrt(2 * c) + vector / math.sqrt(6 * c)


class MultipoleCgtpInteraction(LongRangeInteraction):
    """Compress the hidden state, spin multipoles and projected fields."""

    def __init__(self, hidden, bias):
        super().__init__()
        inputs = hidden + o3.Irreps(SOURCE) + o3.Irreps(POTENTIAL)
        self.linear_down = e3nnLinear(inputs, hidden, bias=bias)

    def forward(self, h, density, field):
        return self.linear_down(torch.cat((h, density.flatten(1), field), -1))


class MultipoleNonlinearCgtpProduct(LongRangeProduct):
    """Gate the first- and second-order CG paths independently per channel."""

    def __init__(self, hidden, bias):
        super().__init__()
        self.tp = UuuTensorProduct(hidden, hidden, hidden)
        paths = self.tp.irreps_out
        gates = hidden.num_irreps + paths.num_irreps
        self.linear_up = e3nnLinear(
            hidden, hidden * 2 + o3.Irreps(f"{gates}x0e"), bias=bias
        )
        self.sizes = (hidden.dim, hidden.dim, gates)
        repeats = torch.tensor(
            [ir.dim for mul, ir in hidden + paths for _ in range(mul)]
        )
        self.register_buffer(
            "gate_index",
            torch.arange(gates).repeat_interleave(repeats),
            persistent=False,
        )
        self.first = e3nnLinear(hidden, hidden, bias=bias)
        self.second = e3nnLinear(paths.simplify(), hidden, bias=bias)
        self.linear_down = e3nnLinear(hidden, hidden, bias=bias)

    def forward(self, h):
        x, y, gates = self.linear_up(h).split(self.sizes, dim=-1)
        weights = torch.nn.functional.silu(gates).index_select(-1, self.gate_index)
        size = self.sizes[0]
        first = self.first(x * weights[:, :size])
        second = self.second(self.tp(x, y) * weights[:, size:])
        return self.linear_down(first + second)


LONG_RANGE_INTERACTIONS = {"cgtp": MultipoleCgtpInteraction}
LONG_RANGE_PRODUCTS = {"nl_cgtp": MultipoleNonlinearCgtpProduct}


class MultipoleLayer(nn.Module):
    """Predict spin multipoles and Fukui weights from fixed node features."""

    def __init__(self, hidden, config, resnet, layer):
        super().__init__()
        interaction = config["interaction"]
        product = config["product"]
        self.interaction = LONG_RANGE_INTERACTIONS[interaction["type"]](
            hidden, bias=interaction["bias"]
        )
        self.product = LONG_RANGE_PRODUCTS[product["type"]](
            hidden, bias=product["bias"]
        )
        self.residual = resnet["type"] if layer or resnet["use_first_resnet"] else None
        count = (1 + int(resnet["use_first_resnet"])) * (
            1 + int(self.residual == "BAB")
        )
        if self.residual == "BAB":
            self.interaction_merge = get_merge_layer(
                resnet["merge_type"], hidden, count
            )
        if self.residual in ("BB", "AB", "BAB"):
            self.product_merge = get_merge_layer(resnet["merge_type"], hidden, count)

        bias = config["bias"]
        gate, output, features = get_nonlinear_layer(
            "gate",
            o3.Irreps("32x0e+32x1o"),
            o3.Irreps(SOURCE + "+2x0e"),
            gate_m0=False,
            scalar_act="silu",
            tensor_act="sigmoid",
            bias=bias,
        )
        self.readout = nn.Sequential(
            e3nnLinear(hidden, features, bias=bias), gate, output
        )

    def forward(self, h, density, field):
        message = self.interaction(h, density, field)
        if self.residual == "BAB":
            message = self.interaction_merge(message, h)
        update = self.product(message)
        if self.residual in ("BB", "AB", "BAB"):
            update = self.product_merge(update, h if self.residual == "BB" else message)
        delta, fukui = self.readout(update).split((8, 2), -1)
        return density + 0.25 * delta.unflatten(1, (2, 4)), fukui


class Polar(nn.Module):
    """Update spin-resolved monopoles and dipoles twice and add their energy.

    Parameters
    ----------
    irreps : sequence of Irreps
        Node descriptors from each product, in layer order.
    channels : int
        Multiplicity of each hidden degree.
    config : dict
        Polar interaction, product and scalar bias options.
    resnet : dict
        Residual positions and merge rule of the short-range representation.
    """

    def __init__(self, irreps, channels, config, resnet):
        super().__init__()
        bias = config["bias"]
        hidden = o3.Irreps([(channels, ir) for ir in ("0e", "1o")])
        self.mix = nn.ModuleList(e3nnLinear(ir, hidden, bias=bias) for ir in irreps)
        self.sources = nn.ModuleList(e3nnLinear(ir, SOURCE, bias=bias) for ir in irreps)
        self.fukui = nn.Sequential(
            e3nnLinear(irreps[-1], "16x0e", bias=bias),
            nn.SiLU(),
            torchLinear(16, 2, bias=bias),
        )
        self.layers = nn.ModuleList(
            MultipoleLayer(hidden, config, resnet, layer) for layer in range(2)
        )
        self.source = e3nnLinear(SOURCE, hidden, bias=bias)
        self.field = e3nnLinear(POTENTIAL, hidden, bias=bias)
        self.source_dot = Dot(channels)
        self.field_dot = Dot(channels)
        self.energy = nn.Sequential(
            torchLinear(2 * channels, 128, bias=bias),
            nn.SiLU(),
            torchLinear(128, 1, bias=bias),
        )
        self.last = tuple(tuple(irreps[-1]).index(ir) for ir in hidden)

    def initialize_spectral_gains(self):
        """Start with small multipoles and nearly uniform spin corrections."""
        gain = 1 / 32
        for projection in (
            *self.sources,
            *(layer.readout[-1] for layer in self.layers),
        ):
            for block in projection.sigma_reparam.blocks:
                nn.init.constant_(block.gamma, gain)

        # The final two scalar outputs in each update are Fukui weights.
        if self.fukui[-1].bias is not None:
            nn.init.ones_(self.fukui[-1].bias)
            nn.init.constant_(self.fukui[-1].sigma_reparam.gamma, gain)
            for layer in self.layers:
                nn.init.ones_(layer.readout[-1].bias[-2:])

    def forward(self, descriptors, data):
        """Return graph energies, total dipoles and atomwise spin multipoles."""
        geometry = GaussianField(data)
        batch = geometry.batch
        nodes = data["polar_nodes"]
        h = [x[nodes] for x in descriptors]
        h0 = sum(layer(x) for layer, x in zip(self.mix, h))
        density = sum(layer(x) for layer, x in zip(self.sources, h)).reshape(-1, 2, 4)
        charge = data["total_charge"]
        multiplicity = data["total_spin"]
        spin = torch.where(multiplicity == 0, 0.0, multiplicity - 1)
        target = 0.5 * torch.stack((charge + spin, charge - spin), -1)
        initial = project(density, self.fukui(h[-1]), batch, target)
        density = initial
        external = data.get("electric_field")
        projections = geometry.projections(density)
        for layer in self.layers:
            field = geometry.normalize(projections, external).to(h0.dtype)
            density, fukui = layer(h0, density, field)
            density = project(density, fukui, batch, target)
            projections = geometry.projections(density)

        field = geometry.normalize(projections, external).to(h0.dtype)
        slices = self.mix[-1].irreps_in.slices()
        last = torch.cat([h[-1][:, slices[i]] for i in self.last], -1)
        source = self.source((initial + density).flatten(1))
        invariants = torch.cat(
            (self.source_dot(last, source), self.field_dot(last, self.field(field))), -1
        )
        local = reduce_by(
            self.energy(invariants).flatten().double(), batch, geometry.size
        )
        electrostatic, dipole = geometry.energy(density, projections)
        energy = local + electrostatic
        if external is not None:
            energy = energy + (dipole * external).sum(-1)
        return {
            "polar_energy": energy,
            "polar_electron_energy": local,
            "polar_electrostatic_energy": electrostatic,
            "polar_multipoles": density,
            "polar_charges": density[:, :, 0].sum(1),
            "polar_spins": density[:, 0, 0] - density[:, 1, 0],
            "polar_dipole": dipole,
        }
