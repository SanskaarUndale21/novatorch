# dashboard/

A live GPU and training dashboard: a FastAPI server that streams metrics over a
WebSocket to a single-file HTML page.

## Running it

```bash
pip install -r dashboard/requirements.txt
python dashboard/server.py
# open http://localhost:8000
```

## Files

### `server.py`
- **Metric collection**
  - `get_gpu_metrics()` - utilization, VRAM, temperature, power and clocks via
    `pynvml` when it is installed; falls back to novatorch's own allocator
    statistics, and finally to a simulated curve so the UI is never empty.
  - `get_training_stats()` - the last 200 steps recorded with
    `Profiler.record_step()` plus the per-kernel timings from the profiler. The
    payload carries a `simulated` flag so the page can say whether the numbers
    are real.
- **HTTP endpoints** - `/` (the page), `/api/metrics`, `/api/memory`,
  `/api/profiler`.
- **WebSocket** - `/ws` pushes a metrics frame every second;
  `ConnectionManager` tracks clients and drops dead sockets.
- **`INLINE_HTML`** - the whole dashboard (Chart.js from a CDN, dark theme, GPU
  cards, loss/throughput charts, kernel table). No build step, no `npm`.

### `requirements.txt`
`fastapi`, `uvicorn[standard]`, `websockets`, `pynvml` - all optional; the rest
of the framework does not depend on them.

## Feeding it real data

The dashboard shows placeholder curves until your training loop reports:

```python
import novatorch as nt

with nt.profiler.profile():          # optional: also collects kernel timings
    for step, (x, y) in enumerate(loader):
        loss = loss_fn(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        nt.profiler.record_step(loss.item(), opt.get_lr(), samples_per_sec)
```

The profiler singleton is process-wide, so run the server in the same process as
training (for example on a background thread) if you want live data; otherwise
the page will show GPU metrics from NVML and simulated training curves.

## Notes

- `pynvml` is what provides temperature, power and clocks; without it those
  fields read zero.
- The page is served inline from `server.py`, so `dashboard/frontend/dist` is
  optional: if you build a frontend there, `/` serves it instead.
