"""Weight layouts shared by equivariant linear maps."""

import math

import torch

from .finetune import AdaptableWeights


def weight_matrices(weight, shapes):
    """View flat weights or independent matrices in instruction order."""
    if isinstance(weight, torch.Tensor):
        sizes = tuple(math.prod(shape) for shape in shapes)
        if weight.ndim < 1 or weight.shape[-1] != sum(sizes):
            raise ValueError(f"Weights must end in {sum(sizes)} coefficients.")
        return tuple(
            value.reshape(*weight.shape[:-1], *shape)
            for value, shape in zip(weight.split(sizes, dim=-1), shapes)
        )
    if not isinstance(weight, (list, tuple, torch.nn.ParameterList)):
        raise TypeError("Weights must be a tensor or a sequence of tensors.")
    if len(weight) != len(shapes):
        raise ValueError("Supply one weight tensor per non-bias instruction.")
    for value, shape in zip(weight, shapes):
        if not isinstance(value, torch.Tensor) or tuple(
            value.shape[-len(shape) :]
        ) != tuple(shape):
            raise ValueError(f"Instruction weights must end in {tuple(shape)}.")
    return tuple(weight)


def flat_weights(weight, shapes, reference):
    """Pack instruction weights for kernels with a flat coefficient interface."""
    if isinstance(weight, torch.Tensor):
        size = sum(math.prod(shape) for shape in shapes)
        if weight.ndim == 0 or weight.shape[-1] != size:
            raise ValueError(f"Weights must end in {size} coefficients.")
        return weight
    matrices = weight_matrices(weight, shapes)
    if not matrices:
        return reference.new_empty(0)
    values = tuple(value.flatten(-len(shape)) for value, shape in zip(matrices, shapes))
    if len(values) == 1:
        return values[0]
    leading = values[0].shape[:-1]
    if not all(value.shape[:-1] == leading for value in values[1:]):
        leading = torch.broadcast_shapes(*(value.shape[:-1] for value in values))
        values = tuple(value.expand(*leading, value.shape[-1]) for value in values)
    return torch.cat(values, dim=-1)


class TensorProductWeights(AdaptableWeights):
    """Store one parameter per weighted tensor-product instruction.

    A fully connected path stores the map from channel pairs to output channels
    as a matrix. Its instruction view retains e3nn's three channel axes.
    """

    def init_instruction_weights(self):
        paths = [ins for ins in self.instructions if ins.has_weight]
        self.path_shapes = tuple(tuple(ins.path_shape) for ins in paths)
        self.channel_maps = tuple(
            ins.connection_mode in ("uvw", "uuw", "u<vw") for ins in paths
        )
        self.weight_shapes = tuple(
            (math.prod(shape[:-1]), shape[-1]) if channel_map else (math.prod(shape),)
            for shape, channel_map in zip(self.path_shapes, self.channel_maps)
        )
        if self.internal_weights and self.weight_numel:
            flat = self.weight.detach()
            del self.weight
            self.weight = torch.nn.ParameterList(
                torch.nn.Parameter(value.clone())
                for value in weight_matrices(flat, self.weight_shapes)
            )

    def base_matrices(self):
        return tuple(self.weight)

    def internal_path_weights(self):
        weights = self.raw_matrices()
        if hasattr(self, "sigma_reparam"):
            return tuple(
                scale(value) if scale is not None else value
                for value, scale in zip(weights, self.sigma_reparam)
            )
        return weights

    def path_matrices(self, weight):
        if not isinstance(weight, (tuple, list, torch.nn.ParameterList)):
            raise TypeError(
                "Supply flat weights or one tensor per weighted instruction."
            )
        if len(weight) != len(self.weight_shapes):
            raise ValueError("Supply one tensor per weighted instruction.")
        matrices = []
        for value, shape, stored in zip(weight, self.path_shapes, self.weight_shapes):
            if (
                (self.shared_weights or value.ndim > len(shape))
                and value.shape[-len(shape) :] == shape
                and stored != shape
            ):
                value = value.reshape(*value.shape[: -len(shape)], *stored)
            elif value.shape[-len(stored) :] != stored and value.shape[-1:] == (
                math.prod(shape),
            ):
                value = value.unflatten(-1, stored)
            if value.shape[-len(stored) :] != stored:
                raise ValueError(
                    f"Instruction weights must end in {shape} or {stored}."
                )
            matrices.append(value)
        return matrices

    def get_weights(self, weight=None):
        if weight is None:
            if self.weight_numel and not self.internal_weights:
                raise RuntimeError(
                    "Weights must be provided when internal_weights=False."
                )
            weight = self.weight
            if isinstance(weight, torch.nn.ParameterList):
                weight = self.internal_path_weights()
                if len(weight) == 1:
                    return weight[0].reshape(-1)
                return torch.cat([value.reshape(-1) for value in weight])
        if isinstance(weight, torch.Tensor):
            if weight.ndim < 1 or weight.shape[-1] != self.weight_numel:
                raise ValueError(
                    f"Weights must end in {self.weight_numel} coefficients."
                )
            return weight
        matrices = self.path_matrices(weight)
        if not matrices:
            return (
                self.weight
                if isinstance(self.weight, torch.Tensor)
                else self.output_mask.new_empty(0)
            )
        return flat_weights(matrices, self.weight_shapes, matrices[0])

    def weight_view_for_instruction(self, instruction, weight=None):
        """Return the e3nn channel axes of one weighted instruction."""
        ins = self.instructions[instruction]
        if not ins.has_weight:
            raise ValueError("The instruction has no weights.")
        index = sum(p.has_weight for p in self.instructions[:instruction])
        w = self.weight if weight is None else weight
        if isinstance(w, torch.Tensor):
            w = self.get_weights(weight)
            start = sum(math.prod(s) for s in self.path_shapes[:index])
            return w.narrow(-1, start, math.prod(ins.path_shape)).unflatten(
                -1, ins.path_shape
            )
        value = w[index] if weight is None else self.path_matrices(w)[index]
        if self.weight_shapes[index] != self.path_shapes[index]:
            value = value.reshape(
                *value.shape[: -len(self.weight_shapes[index])], *ins.path_shape
            )
        return value

    def weight_views(self, weight=None, yield_instruction=False):
        """Iterate over weighted instructions in declaration order."""
        for i, ins in enumerate(self.instructions):
            if ins.has_weight:
                view = self.weight_view_for_instruction(i, weight)
                yield (i, ins, view) if yield_instruction else view


def load_weight_layout(module, state_dict, prefix):
    """Convert checkpoint weights to the receiving module's layout."""
    weight = module.weight
    key = prefix + "weight"
    if not module.internal_weights:
        if (
            not isinstance(weight, torch.Tensor)
            and key in state_dict
            and state_dict[key].numel() == 0
        ):
            state_dict.pop(key)
        elif isinstance(weight, torch.Tensor) and weight.numel() == 0:
            state_dict.setdefault(key, weight)
        return
    if isinstance(weight, torch.nn.ParameterList):
        if key in state_dict:
            value = state_dict.pop(key)
            shapes = module.weight_shapes
            for index, matrix in enumerate(
                module.channel_matrices(value)
                if getattr(module, "f_in", None) is not None
                else weight_matrices(value, shapes)
            ):
                state_dict[f"{key}.{index}"] = matrix
    elif isinstance(weight, torch.Tensor) and key not in state_dict:
        keys = [f"{key}.{index}" for index in range(len(module.weight_shapes))]
        if not keys:
            state_dict[key] = weight.new_empty(module.weight_shape)
        elif all(name in state_dict for name in keys):
            values = [state_dict.pop(name) for name in keys]
            state_dict[key] = (
                module.get_weights(values, weight)
                if getattr(module, "f_in", None) is not None
                else flat_weights(values, module.weight_shapes, weight)
            )


def bias_indices(irreps_out, biases):
    """Select invariant scalar output blocks in their original order."""
    if isinstance(biases, bool):
        return tuple(
            i for i, (_, ir) in enumerate(irreps_out) if biases and ir.is_scalar()
        )
    if len(biases) != len(irreps_out):
        raise ValueError("biases must have one value per output entry.")
    indices = tuple(i for i, enabled in enumerate(biases) if enabled)
    if any(not irreps_out[i].ir.is_scalar() for i in indices):
        raise ValueError("Biases must select invariant scalar outputs.")
    return indices


class LinearRepr:
    """Show the channel map without expanding its per-path parameter lists."""

    def extra_repr(self):
        if hasattr(self, "bias_indices"):
            indices = self.bias_indices
            bias = bool(indices)
            if bias and indices != bias_indices(self.irreps_out, True):
                bias = f"out{list(indices)}"
        elif hasattr(self, "bias_numel"):
            bias = self.bias_numel > 0
        else:
            value = getattr(self, "bias", None)
            bias = value is not None and value.numel() > 0
        return f"{self.irreps_in} -> {self.irreps_out}, bias={bias}"

    def __repr__(self):
        return f"{self._get_name()}({self.extra_repr()})"


class LinearWeights(LinearRepr, AdaptableWeights):
    """Store and expose independent instruction weights for a linear module."""

    def init_weights(self, weight_layout="list", leading_shape=()):
        if weight_layout not in ("list", "flat"):
            raise ValueError("weight_layout must be 'list' or 'flat'.")
        self.weight_layout = weight_layout
        self.weight_shapes = tuple(
            tuple(ins.path_shape) for ins in self.instructions if ins.i_in >= 0
        )
        self.channel_matrix_shapes = (
            tuple((self.f_in * ci, self.f_out * co) for ci, co in self.weight_shapes)
            if getattr(self, "f_in", None) is not None
            else self.weight_shapes
        )
        self.weight_shape = (*leading_shape, self.weight_numel)
        if self.internal_weights:
            values = torch.randn(self.weight_shape)
            if weight_layout == "list":
                self.weight = torch.nn.ParameterList(
                    torch.nn.Parameter(matrix.clone())
                    for matrix in self.channel_matrices(values)
                )
            else:
                self.weight = torch.nn.Parameter(values)
        elif weight_layout == "list":
            self.weight = torch.nn.ParameterList()
        else:
            self.register_buffer("weight", torch.empty(0))

    def channel_matrices(self, weight):
        """Return the input-to-output channel map for each instruction."""
        if getattr(self, "f_in", None) is None:
            return weight_matrices(weight, self.weight_shapes)
        if isinstance(weight, torch.Tensor):
            weight = weight_matrices(weight, self.weight_shapes)
        if len(weight) != len(self.weight_shapes):
            raise ValueError("Supply one weight matrix per instruction.")
        values = []
        for value, (ci, co), shape in zip(
            weight, self.weight_shapes, self.channel_matrix_shapes
        ):
            if value.shape[-4:] == (self.f_in, self.f_out, ci, co):
                value = value.transpose(-3, -2).reshape(*value.shape[:-4], *shape)
            elif value.shape[-2:] != shape:
                raise ValueError(
                    f"Expected a feature channel matrix ending in {shape}."
                )
            values.append(value)
        return tuple(values)

    def instruction_matrices(self, weights):
        if getattr(self, "f_in", None) is None:
            return weights
        return tuple(
            value.reshape(*value.shape[:-2], self.f_in, ci, self.f_out, co).transpose(
                -3, -2
            )
            for value, (ci, co) in zip(weights, self.weight_shapes)
        )

    def base_matrices(self):
        if isinstance(self.weight, torch.nn.ParameterList):
            return tuple(self.weight)
        return self.channel_matrices(self.weight)

    def internal_linear_weights(self):
        if hasattr(self, "sigma_reparam"):
            return self.sigma_reparam(self.raw_matrices())
        if hasattr(self, "ft_adapters"):
            return self.raw_matrices()
        return self.weight

    def get_weights(self, weight=None, reference=None):
        """Return kernel weights from internal storage or either external layout."""
        if reference is None:
            reference = self.bias
        if weight is None:
            if not self.internal_weights and self.weight_numel:
                raise RuntimeError(
                    "Weights must be provided when internal_weights=False."
                )
            weight = (
                self.internal_linear_weights()
                if self.internal_weights
                else reference.new_empty(self.weight_shape)
            )
        if getattr(self, "f_in", None) is not None and not isinstance(
            weight, torch.Tensor
        ):
            weight = self.instruction_matrices(self.channel_matrices(weight))
        return flat_weights(weight, self.weight_shapes, reference)

    def weight_view_for_instruction(self, instruction, weight=None):
        """Return the matrix of one non-bias instruction.

        Parameters
        ----------
        instruction : int
            Index in the module's instructions.
        weight : torch.Tensor or sequence of torch.Tensor, optional
            External coefficients in either layout. Defaults to internal weights.

        Returns
        -------
        torch.Tensor
            Matrix ending in the instruction's path shape, without a copy.
        """
        ins = self.instructions[instruction]
        if ins.i_in < 0:
            raise ValueError("Bias instructions have no weights.")
        if weight is None:
            if not self.internal_weights:
                raise RuntimeError(
                    "Weights must be provided when internal_weights=False."
                )
            weight = self.weight
        index = sum(ins.i_in >= 0 for ins in self.instructions[:instruction])
        return self.instruction_matrices(self.channel_matrices(weight))[index]

    def weight_views(self, weight=None, yield_instruction=False):
        """Iterate over matrices in non-bias instruction order.

        Parameters
        ----------
        weight : torch.Tensor or sequence of torch.Tensor, optional
            External coefficients in either layout. Defaults to internal weights.
        yield_instruction : bool, optional
            Yield ``(index, instruction, matrix)`` instead of each matrix.

        Yields
        ------
        torch.Tensor or tuple
            A weight view, optionally preceded by its instruction metadata.
        """
        for index, ins in enumerate(self.instructions):
            if ins.i_in >= 0:
                value = self.weight_view_for_instruction(index, weight)
                yield (index, ins, value) if yield_instruction else value
