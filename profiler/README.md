# profiler/

Kernel timing and training-metric collection. Feeds both the console report and
the live dashboard.

## `profiler.h`

- **`Profiler`** (singleton, `Profiler::instance()`)
  - `enable()` / `disable()` - profiling is off by default, so the scopes cost
    nothing in normal runs.
  - `record(name, ms, in_bytes, out_bytes, ...)` - accumulate one kernel timing.
  - `record_step(loss, lr, throughput)` - one training step.
  - `print_report()` - table sorted by total time: calls, total ms, average ms,
    effective bandwidth.
  - `to_json()` - the same data for the dashboard.
  - `sample_gpu(device)` - VRAM used/total from the CUDA runtime.
  - `records()` / `step_records()` / `reset()`.

- **`KernelRecord`** - name, call count, total and last duration, byte counts,
  and a computed `bandwidth_gb()`.

- **`GPUMetrics`** - a VRAM/temperature/power/clock snapshot. Temperature,
  power and clocks need NVML; the dashboard fills those in with `pynvml` when
  it is installed.

- **`ProfileScope`** - RAII CUDA-event timer. Records `start` on construction
  and `stop` + `cudaEventElapsedTime` on destruction, and does nothing at all
  when the profiler is disabled.

- **Macros** - `NOVATORCH_PROFILE("name")` and
  `NOVATORCH_PROFILE_BW("name", in_bytes, out_bytes)` for the bandwidth column.

## Usage

C++:

```cpp
{
    NOVATORCH_PROFILE("layer_norm");
    out = ops::layer_norm(x, {dim});
}
profiler::Profiler::instance().print_report();
```

Python:

```python
with nt.profiler.profile():
    loss = model(x)
    loss.backward()
nt.profiler.report()

nt.profiler.record_step(loss.item(), opt.get_lr(), samples_per_sec)
```

`nt.profiler.timer("block")` is a simpler wall-clock context manager that
synchronizes the device around the block.

## Caveat

`ProfileScope` measures the wall time of the enclosing scope on the current
stream, including any launch overhead. It is meant for finding the expensive
parts of a model, not for micro-benchmarking a single kernel: use
`examples/benchmark.py`, which times a warmed-up loop, for that.
