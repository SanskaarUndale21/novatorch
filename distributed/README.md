# distributed/

Multi-GPU data-parallel training over NCCL.

## Status

This is the one part of the framework that is **not exercised by the test suite
on the development machine**, because NCCL is Linux-only and the reference setup
is a single Windows GPU. The code is compiled out unless CMake finds NCCL: every
entry point throws a clear "built without NCCL" error otherwise. Treat it as a
reference implementation to validate on a multi-GPU Linux box before relying on
it.

CMake enables it automatically when `find_library(NCCL_LIB nccl)` succeeds,
which defines `novatorch_NCCL`.

## `nccl_comm.h`

- **`DistConfig`** - `world_size`, `rank`, `backend`.
- **`ProcessGroup(world_size, rank, device_id)`** - wraps an `ncclComm_t`:
  - `all_reduce(tensor, op)` - sum/max/min in place across ranks; this is the
    gradient synchronization primitive.
  - `broadcast(tensor, root)` - used to align initial weights.
  - `all_gather(local)` - concatenates each rank's tensor.
  - `reduce_scatter(input)` - the sharded counterpart of all-reduce.
  - `barrier()`, `rank()`, `world_size()`.
- **`DataParallel`** - helper that replicates a module across devices, scatters a
  batch, and all-reduces gradients after `backward()`.

## Intended usage

```cpp
distributed::ProcessGroup pg(world_size, rank, /*device_id=*/rank);
// after loss.backward():
for (auto& p : model.parameters())
    if (p.get().has_grad()) pg.all_reduce(p.get().grad(), "sum");
// then scale gradients by 1 / world_size and step
```

## Single-node alternative

For one machine with several GPUs you can shard a batch manually with
`nt.set_device(i)` and average gradients on the host; that path needs no NCCL
and works on Windows.
