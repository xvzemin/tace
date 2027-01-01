################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""One feature row per remote owner, independent of the number of periodic images."""

import atexit
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


@lru_cache(maxsize=1)
def device_communicator(device):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_nccl_available():
        return None
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError):
        return None
    comm = MPI.COMM_WORLD
    if comm.size == 1 or not hasattr(dist.ProcessGroupNCCL, "shutdown"):
        return None
    devices = comm.allgather(
        (MPI.Get_processor_name(), str(torch.cuda.get_device_properties(device).uuid))
    )
    if len(set(devices)) != comm.size or len({host for host, _ in devices}) != 1:
        return None
    # Keep the application's default PyTorch process group untouched.
    directory = TemporaryDirectory(prefix="tace-halo-") if not comm.rank else None
    root = comm.bcast(directory.name if directory else None)
    store = dist.FileStore(str(Path(root) / "nccl"), comm.size)
    group = dist.ProcessGroupNCCL(store, comm.rank, comm.size)
    atexit.register(group.shutdown)
    return comm, group, directory


class HaloExchange:
    """Exchange only the remote sources of the current ML-IAP graph."""

    def __init__(self, group, data, batch):
        comm, self.group, _ = group
        n, count = data.nlocal, data.ntotal
        self.nlocal, self.npairs = n, data.npairs
        src = batch["edge_index"][0]
        local = torch.arange(count, device=src.device)
        # ML-IAP transports floats. Two exactly represented integers identify an owner.
        identity = torch.stack(
            (local.new_full((count,), comm.rank), local), dim=1
        ).double()
        owners = torch.empty_like(identity)
        torch.cuda.current_stream(src.device).synchronize()
        data.forward_exchange(identity, owners, 2)
        torch.cuda.synchronize(src.device)
        used = torch.zeros(count, dtype=torch.bool, device=src.device)
        used[src] = True
        ghosts = local[n:][used[n:]]
        peers, ids = owners[ghosts].long().unbind(1)
        remote = peers != comm.rank
        keys, inverse = ((peers[remote] << 32) | ids[remote]).unique(
            return_inverse=True
        )
        numbering = local.clone()
        numbering[ghosts[~remote]] = ids[~remote]
        numbering[ghosts[remote]] = n + inverse
        src.copy_(numbering[src])
        self.ntotal = n + len(keys)
        species = batch["node_type"]
        compact = species.new_empty(self.ntotal)
        compact[:n] = species[:n]
        compact[n:].scatter_reduce_(
            0, inverse, species[ghosts[remote]], "amin", include_self=False
        )
        batch.update(node_type=compact, natoms=(n, len(keys)), lmp_data=self)
        request = (keys & 0xFFFFFFFF).cpu().numpy()
        self.receive = (keys >> 32).bincount(minlength=comm.size).cpu().numpy()
        self.send = np.empty_like(self.receive)
        comm.Alltoall(self.receive, self.send)
        requested = np.empty(self.send.sum(), dtype=np.int64)
        comm.Alltoallv((request, (self.receive, None)), (requested, (self.send, None)))
        self.rows = torch.as_tensor(requested, device=src.device)
        self.receive, self.send = self.receive.tolist(), self.send.tolist()

    def interior_first(self, index):
        # A receiver is interior iff none of its senders lives on another rank.
        flags = index.new_zeros(self.nlocal)
        flags.scatter_reduce_(0, index[1], (index[0] >= self.nlocal).long(), "amax")
        order = flags.argsort(stable=True)
        undo = torch.arange(self.ntotal, device=index.device)
        undo[order] = torch.arange(self.nlocal, device=index.device)
        self.rows = undo[self.rows]
        return order, undo, self.nlocal - int(flags.sum())

    def transfer(self, source, target, outgoing, incoming):
        return self.group.alltoall_base(
            target.detach(), source.detach(), incoming, outgoing
        )

    def begin_forward(self, features):
        return self.transfer(
            features.index_select(0, self.rows),
            features[self.nlocal :],
            self.send,
            self.receive,
        )

    def forward_exchange(self, features, output, width):
        pending = self.transfer(
            features.index_select(0, self.rows),
            output[self.nlocal :],
            self.send,
            self.receive,
        )
        output[: self.nlocal].copy_(features[: self.nlocal])
        pending.wait()

    def reverse_exchange(self, gradients, output, width):
        peers = gradients.new_empty(len(self.rows), width)
        pending = self.transfer(
            gradients[self.nlocal :], peers, self.receive, self.send
        )
        output[: self.nlocal].copy_(gradients[: self.nlocal])
        output[self.nlocal :].zero_()
        pending.wait()
        output.index_add_(0, self.rows, peers)
