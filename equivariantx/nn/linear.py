"""Weight layouts shared by equivariant linear maps."""

import math

import torch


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
    matrices = weight_matrices(weight, shapes)
    if isinstance(weight, torch.Tensor):
        return weight
    if not matrices:
        return reference.new_empty(0)
    leading = torch.broadcast_shapes(
        *(value.shape[: -len(shape)] for value, shape in zip(matrices, shapes))
    )
    values = [
        value.expand(*leading, *shape).reshape(*leading, math.prod(shape))
        for value, shape in zip(matrices, shapes)
    ]
    return values[0] if len(values) == 1 else torch.cat(values, dim=-1)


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
            for index, matrix in enumerate(weight_matrices(value, shapes)):
                state_dict[f"{key}.{index}"] = matrix
    elif isinstance(weight, torch.Tensor) and key not in state_dict:
        keys = [f"{key}.{index}" for index in range(len(module.weight_shapes))]
        if not keys:
            state_dict[key] = weight.new_empty(module.weight_shape)
        elif all(name in state_dict for name in keys):
            state_dict[key] = flat_weights(
                [state_dict.pop(name) for name in keys], module.weight_shapes, weight
            )


class LinearWeights:
    """Store and expose independent instruction weights for a linear module."""

    def init_weights(self, weight_layout="list", leading_shape=()):
        if weight_layout not in ("list", "flat"):
            raise ValueError("weight_layout must be 'list' or 'flat'.")
        self.weight_layout = weight_layout
        self.weight_shapes = tuple(
            tuple(ins.path_shape) for ins in self.instructions if ins.i_in >= 0
        )
        self.weight_shape = (*leading_shape, self.weight_numel)
        if self.internal_weights:
            values = torch.randn(self.weight_shape)
            if weight_layout == "list":
                self.weight = torch.nn.ParameterList(
                    torch.nn.Parameter(matrix.clone())
                    for matrix in weight_matrices(values, self.weight_shapes)
                )
            else:
                self.weight = torch.nn.Parameter(values)
        elif weight_layout == "list":
            self.weight = torch.nn.ParameterList()
        else:
            self.register_buffer("weight", torch.empty(0))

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
                self.weight
                if self.internal_weights
                else reference.new_empty(self.weight_shape)
            )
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
        return weight_matrices(weight, self.weight_shapes)[index]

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
