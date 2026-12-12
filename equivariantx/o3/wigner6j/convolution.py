"""Node--edge--node convolutions with Wigner-6j recoupling."""

from functools import wraps

import torch

from ...ops.precision import validate_module_precision
from ...ops.torch.o3.wigner6j import convolution as torch_kernel
from .tensor_product import Wigner6jTensorProduct


class Wigner6jTensorProductConv(Wigner6jTensorProduct):
    """Sum node--edge--node products using shared angular coupling schedules.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_in3 : e3nn.o3.Irreps or str
        First-node, edge, and third-node representations.
    irreps_mid, irreps_out : e3nn.o3.Irreps or str
        Intermediate and output representations of the standard coupling tree.
    instructions1, instructions2 : list of tuple
        Instructions for the two standard ``uvu`` tensor products.
    irrep_normalization, path_normalization : str, optional
        Normalizations of the standard tensor products.
    internal_weights, shared_weights : bool, optional
        Store internal weights and share weights between edges.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CUDA or PyTorch evaluation.
    recouple : bool, optional
        Force recoupled or standard evaluation. ``None`` selects by angular
        work and node reuse. Internal execution switches take precedence.

    Notes
    -----
    On CUDA, wide standard trees with single-copy attributes and separate
    per-edge weights can run as two indexed contractions. The first writes
    a bounded tile of intermediate edge features; the second sums directly
    at destinations. Dynamic exports tile the two contractions at runtime
    without specializing the number of edges.

    Examples
    --------
    >>> import torch
    >>> import equivariantx as eqx
    >>> layer = eqx.o3.Wigner6jTensorProductConv(
    ...     "2x1o", "1o", "1e", "2x1e", "2x0e+2x1e+2x2e",
    ...     [(0, 0, 0, "uvu", True)],
    ...     [(0, 0, i, "uvu", True) for i in range(3)], backend="torch",
    ... )
    >>> x, attrs, spin = torch.randn(3, 6), torch.randn(4, 3), torch.randn(3, 3)
    >>> edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> layer(x, attrs, spin, edges).shape
    torch.Size([3, 18])
    """

    @wraps(Wigner6jTensorProduct.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Many independent, channel-preserving paths otherwise issue one
        # angular operation per path. Reuse the two *original* weighted
        # tensor products; no expanded Racah weights or new model state.
        if (
            len(self.schedule.second_paths) >= 32
            and torch.cuda.is_available()
            and not torch.version.hip
            and self.recouple is not True
            and all(mul == 1 for _, mul, _ in self.schedule.input_sections[1])
            and all(mul == 1 for _, mul, _ in self.schedule.input_sections[2])
            and all(
                ins.has_weight for tp in (self.tp1, self.tp2) for ins in tp.instructions
            )
            and not self.shared_weights
        ):
            from ...ops.cuda.o3.wigner6j.convolution import standard_expression
            from ...utils.module import default_dtype
            from ..cgtp.convolution import O3TensorProductConv

            # Kernel metadata captures Python coefficients: preserve double
            # accuracy even if a model constructed in FP32 is later cast.
            with default_dtype(torch.float64):
                self.standard12 = O3TensorProductConv(
                    self.tp1, backend="cuda", batch_paths=True
                )
                self.standard123 = O3TensorProductConv(
                    self.tp2, backend="cuda", batch_paths=True
                )
            self.standard12.to(self.tp1.output_mask)
            self.standard123.to(self.tp2.output_mask)
            self.standard_metadata = standard_expression(self)

    def forward(
        self,
        x1,
        x2,
        x3,
        edge_index,
        weight1=None,
        weight2=None,
        num_nodes=None,
        *,
        backend=None,
        edge_pairs=None,
    ):
        """Sum recoupled edge messages at destination nodes.

        Parameters
        ----------
        x1, x3 : torch.Tensor
            Node features of shape ``(nodes, irreps_inN.dim)``. Both are
            gathered at the source node in the standard reference.
        x2 : torch.Tensor
            Edge features of shape ``(edges, irreps_in2.dim)``.
        edge_index : torch.Tensor
            Source and target indices of shape ``(2, edges)``.
        weight1, weight2 : torch.Tensor, optional
            Standard tensor-product weights, shared or one vector per edge.
        num_nodes : int, optional
            Destination-node count. Defaults to the first input's node count.
        backend : {None, "torch", "cuda"}, optional
            Override the construction-time backend for this call.
        edge_pairs : EdgePairs or pair of EdgePairs or None, optional
            Pair maps for the two external weight tables. A single map is
            shared by both. Use None for a directional factor.

        Returns
        -------
        torch.Tensor
            Destination features of shape ``(num_nodes, irreps_out.dim)``.
        """
        if self.x1_layout is not None:
            x1 = self.x1_layout(x1)
        if self.x2_layout is not None:
            x2 = self.x2_layout(x2)
        if self.x3_layout is not None:
            x3 = self.x3_layout(x3)
        result = self.forward_native(
            x1,
            x2,
            x3,
            edge_index,
            weight1,
            weight2,
            num_nodes,
            backend=backend,
            edge_pairs=edge_pairs,
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_native(
        self,
        x1,
        x2,
        x3,
        edge_index,
        weight1=None,
        weight2=None,
        num_nodes=None,
        *,
        backend=None,
        edge_pairs=None,
    ):
        validate_module_precision(
            self, (x1, x2, x3, edge_index, weight1, weight2, num_nodes, backend)
        )
        if x1.ndim != 2 or x2.ndim != 2 or x3.ndim != 2:
            raise ValueError("Convolution inputs must be matrices.")
        if x1.shape[0] != x3.shape[0] or edge_index.shape != (2, x2.shape[0]):
            raise ValueError("Node and edge counts must match their inputs.")
        for value, width in zip((x1, x2, x3), self.input_dims):
            if value.shape[-1] != width:
                raise ValueError("Input widths must match their irreps.")
        weight1, weight2 = self.get_weights(weight1, weight2)
        backend = self.backend if backend is None else backend
        if backend not in ("cuda", "torch"):
            raise ValueError("backend must be cuda or torch.")
        num_nodes = x1.shape[0] if num_nodes is None else num_nodes
        if edge_pairs is not None:
            from ...ops.common.edge_pairs import EdgePairs

            maps = (
                (edge_pairs, edge_pairs)
                if isinstance(edge_pairs, EdgePairs)
                else edge_pairs
            )
            if len(maps) != 2:
                raise ValueError("Provide one pair map or one map per weight.")
            weights = (weight1, weight2)
            rows = []
            for w, m in zip(weights, maps):
                if w.ndim == 1 or (w.ndim == 2 and w.shape[0] == 1):
                    continue
                count = x2.shape[0] if m is None else m.representatives.numel()
                if w.ndim != 2 or w.shape[0] != count:
                    raise ValueError(
                        "Each weight table must match its pair map or edge count."
                    )
                rows.append(m)
            common = rows[0] if rows and all(m is rows[0] for m in rows) else None
            if common is not None and backend == "cuda" and x1.is_cuda:
                from ...ops.cuda.o3.wigner6j import convolution as cuda_kernel

                values = (x1, x2, x3, *weights)
                if cuda_kernel.use_pair_contraction(self, values, common):
                    return cuda_kernel.recoupled(
                        self, values, edge_index, num_nodes, common
                    )
            weight1, weight2 = (
                pairs.expand(w)
                if pairs is not None and w.ndim == 2 and w.shape[0] != 1
                else w
                for pairs, w in zip(maps, (weight1, weight2), strict=True)
            )
        if any(
            weight.ndim > 2
            or (weight.ndim == 2 and weight.shape[0] not in (1, x2.shape[0]))
            for weight in (weight1, weight2)
        ):
            raise ValueError("Weights must be shared or have one row per edge.")
        values = x1, x2, x3, weight1, weight2
        if backend == "cuda" and x1.is_cuda:
            from ...ops.cuda.o3.wigner6j import convolution as cuda_kernel

            return cuda_kernel.evaluate(self, values, edge_index, num_nodes)
        return torch_kernel.evaluate(self, values, edge_index, num_nodes)

    def forward_reference(
        self, x1, x2, x3, edge_index, weight1=None, weight2=None, num_nodes=None
    ):
        """Evaluate the standard edge-level tree and sum at destinations."""
        if self.x1_layout is not None:
            x1 = self.x1_layout(x1)
        if self.x2_layout is not None:
            x2 = self.x2_layout(x2)
        if self.x3_layout is not None:
            x3 = self.x3_layout(x3)
        result = self.forward_reference_native(
            x1, x2, x3, edge_index, weight1, weight2, num_nodes
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_reference_native(
        self, x1, x2, x3, edge_index, weight1=None, weight2=None, num_nodes=None
    ):
        message = super().forward_reference_native(
            x1[edge_index[0]], x2, x3[edge_index[0]], weight1, weight2
        )
        num_nodes = x1.shape[0] if num_nodes is None else num_nodes
        return message.new_zeros((num_nodes, self.output_dim)).index_add(
            0, edge_index[1], message
        )
