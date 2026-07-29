# cuda/

GPU infrastructure: the caching allocator, stream/event wrappers, and all raw
CUDA kernels.

## Files

### `memory_pool.h`
`CachingAllocator` - a per-device caching allocator in the style of PyTorch's.

- Allocations are rounded up to 512 bytes and served from a free list keyed by
  block size (best fit via `lower_bound`).
- Freed blocks go back to the free list instead of calling `cudaFree`, so the
  steady state of a training loop performs no driver allocations at all.
- `empty_cache()` releases every cached block back to the driver.
- `stats()` reports live bytes, peak bytes, total reserved and allocation count;
  these are what `nt.cuda_memory_stats()` returns.
- `cuda_malloc` / `cuda_free` / `empty_cache` are the free-function wrappers used
  by `Storage`, and `DeviceBuffer<T>` is a small RAII buffer for scratch memory.

### `streams.h`
RAII wrappers around CUDA streams and events: `Stream` (with priority support),
`Event` (timing and cross-stream sync), and helpers for the default stream.
Used by the profiler for kernel timing.

## Subdirectory

### `kernels/`
Every `__global__` function in the project. See `kernels/README.md`.

## Conventions

- Kernel launches always go through a host-side wrapper that checks
  `cudaGetLastError()` via `CUDA_CHECK_LAST()`.
- Kernels take `int64_t` element counts and use grid-stride loops, so a single
  launch handles any size.
- Anything a kernel needs per-dimension is passed by value in a fixed-size
  `DimArray` (max 8 dims) instead of a device allocation.
