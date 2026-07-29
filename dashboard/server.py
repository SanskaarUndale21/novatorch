"""
novatorch Real-Time GPU Dashboard

FastAPI + WebSocket server that streams live GPU metrics and
training stats to a React frontend.

Usage:
    pip install fastapi uvicorn websockets pynvml
    python dashboard/server.py

Then open http://localhost:8000 in your browser.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

# Try to import novatorch and NVML for real metrics
try:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import novatorch as tc
    _HAS_TC = True
except ImportError:
    _HAS_TC = False

try:
    import pynvml
    pynvml.nvmlInit()
    _HAS_NVML = True
except ImportError:
    _HAS_NVML = False

app = FastAPI(title="novatorch Dashboard", version="0.1.0")

# -----------------------------------------------------------------------
# Connected WebSocket clients
# -----------------------------------------------------------------------
class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        self.active.remove(ws)

    async def broadcast(self, data: dict):
        msg = json.dumps(data)
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.active.remove(ws)


manager = ConnectionManager()

# -----------------------------------------------------------------------
# GPU metrics collection
# -----------------------------------------------------------------------
def get_gpu_metrics():
    metrics = []
    if _HAS_NVML:
        num_gpus = pynvml.nvmlDeviceGetCount()
        for i in range(num_gpus):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem  = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = 0
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
            except Exception:
                power = 0
            try:
                sm_clock  = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                mem_clock = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
            except Exception:
                sm_clock, mem_clock = 0, 0

            raw_name = pynvml.nvmlDeviceGetName(h)
            gpu_name = raw_name if isinstance(raw_name, str) else raw_name.decode()
            metrics.append({
                "device_id":        i,
                "name":             gpu_name,
                "utilization_pct":  util.gpu,
                "memory_used_mb":   mem.used // (1024 * 1024),
                "memory_total_mb":  mem.total // (1024 * 1024),
                "memory_pct":       100 * mem.used / mem.total,
                "temperature_c":    temp,
                "power_w":          power,
                "sm_clock_mhz":     sm_clock,
                "mem_clock_mhz":    mem_clock,
            })
    elif _HAS_TC and tc.cuda_available():
        # No NVML: report what the CUDA runtime and the allocator know.
        # Temperature, power and clocks need pynvml and stay at zero.
        for i in range(tc.num_gpus()):
            props = tc.device_properties(i)
            sample = tc.Profiler.instance().sample_gpu(i)
            stats = tc.cuda_memory_stats(i)
            total = max(sample["total_vram"], 1)
            metrics.append({
                "device_id":        i,
                "name":             props["name"],
                "utilization_pct":  0,
                "memory_used_mb":   sample["used_vram"] // (1024 * 1024),
                "memory_total_mb":  total // (1024 * 1024),
                "memory_pct":       100.0 * sample["used_vram"] / total,
                "temperature_c":    0,
                "power_w":          0,
                "sm_clock_mhz":     0,
                "mem_clock_mhz":    0,
                "allocator_mb":     stats["current_bytes"] // (1024 * 1024),
                "allocator_peak_mb": stats["peak_bytes"] // (1024 * 1024),
            })
    else:
        # Simulated metrics for demo
        t = time.time()
        metrics.append({
            "device_id":        0,
            "name":             "Simulated GPU",
            "utilization_pct":  50 + 40 * abs(0.5 - (t % 10) / 10),
            "memory_used_mb":   4096,
            "memory_total_mb":  16384,
            "memory_pct":       25.0,
            "temperature_c":    65 + 10 * abs(0.5 - (t % 20) / 20),
            "power_w":          200,
            "sm_clock_mhz":     1800,
            "mem_clock_mhz":    9501,
        })
    return metrics


def get_training_stats():
    """Steps recorded with Profiler.record_step() plus per-kernel timings."""
    if _HAS_TC:
        try:
            prof = tc.Profiler.instance()
            steps = prof.step_records()          # list of dicts
            payload = json.loads(prof.to_json())
            if steps:
                return {
                    "steps": [
                        {"loss": s["loss"], "lr": s["lr"], "throughput": s["throughput"]}
                        for s in steps[-200:]
                    ],
                    "kernels": payload.get("kernels", []),
                    "simulated": False,
                }
        except Exception:
            pass
    # Nothing recorded yet: show a placeholder curve so the UI has something
    t = time.time()
    n_steps = int(t) % 200
    return {
        "steps": [{"loss": 2.0 * (1 - i / 200) + 0.1 * abs(0.5 - (i % 10) / 10),
                   "lr": 1e-3 * (1 - i / 400),
                   "throughput": 1000 + 200 * abs(0.5 - (i % 20) / 20)}
                  for i in range(n_steps)],
        "kernels": [],
        "simulated": True,
    }

# -----------------------------------------------------------------------
# HTTP endpoints
# -----------------------------------------------------------------------
@app.get("/")
async def index():
    """Serve the dashboard HTML."""
    html_path = Path(__file__).parent / "frontend" / "dist" / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse(INLINE_HTML)


@app.get("/api/metrics")
async def api_metrics():
    return JSONResponse({
        "gpu":      get_gpu_metrics(),
        "training": get_training_stats(),
        "timestamp": time.time(),
    })


@app.get("/api/memory")
async def api_memory():
    if _HAS_TC and tc.cuda_available():
        return JSONResponse({
            str(i): tc.cuda_memory_stats(i)
            for i in range(tc.num_gpus())
        })
    return JSONResponse({})


@app.get("/api/profiler")
async def api_profiler():
    if _HAS_TC:
        try:
            return JSONResponse(json.loads(tc.Profiler.instance().to_json()))
        except Exception:
            pass
    return JSONResponse({"kernels": [], "steps": []})


# -----------------------------------------------------------------------
# WebSocket endpoint - streams live metrics every second
# -----------------------------------------------------------------------
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            data = {
                "type":      "metrics",
                "gpu":       get_gpu_metrics(),
                "training":  get_training_stats(),
                "timestamp": time.time(),
            }
            await ws.send_text(json.dumps(data))
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        manager.disconnect(ws)


# -----------------------------------------------------------------------
# Background broadcast task
# -----------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    asyncio.create_task(broadcast_loop())


async def broadcast_loop():
    while True:
        if manager.active:
            data = {
                "type":      "metrics",
                "gpu":       get_gpu_metrics(),
                "training":  get_training_stats(),
                "timestamp": time.time(),
            }
            await manager.broadcast(data)
        await asyncio.sleep(1.0)


# -----------------------------------------------------------------------
# Inline dashboard HTML (no build step required)
# -----------------------------------------------------------------------
INLINE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>novatorch Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0f1117; color: #e2e8f0; font-family: 'Segoe UI', monospace; }
  .header { background: linear-gradient(90deg, #1a1f2e, #16213e);
            padding: 16px 24px; border-bottom: 1px solid #2d3748;
            display: flex; align-items: center; gap: 16px; }
  .header h1 { font-size: 1.5rem; color: #63b3ed; letter-spacing: 1px; }
  .badge { background: #2d3748; color: #68d391; padding: 3px 10px;
           border-radius: 12px; font-size: 0.75rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
          gap: 16px; padding: 16px; }
  .card { background: #1a1f2e; border: 1px solid #2d3748; border-radius: 10px;
          padding: 16px; }
  .card h2 { font-size: 0.85rem; color: #a0aec0; text-transform: uppercase;
             letter-spacing: 0.5px; margin-bottom: 12px; }
  .metric { display: flex; justify-content: space-between; align-items: center;
            margin: 8px 0; }
  .metric-label { color: #718096; font-size: 0.85rem; }
  .metric-value { font-size: 1.1rem; font-weight: bold; color: #63b3ed; font-family: monospace; }
  .bar-container { background: #2d3748; height: 8px; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; transition: width 0.5s ease;
              background: linear-gradient(90deg, #4299e1, #63b3ed); }
  .bar-fill.hot { background: linear-gradient(90deg, #e53e3e, #fc8181); }
  .chart-container { position: relative; height: 180px; margin-top: 8px; }
  .status-dot { width: 8px; height: 8px; border-radius: 50%;
                background: #68d391; display: inline-block; margin-right: 8px;
                animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.5} }
  .kernel-table { width: 100%; font-size: 0.78rem; }
  .kernel-table th { color: #718096; padding: 4px 8px; text-align: left; border-bottom: 1px solid #2d3748; }
  .kernel-table td { padding: 4px 8px; color: #e2e8f0; }
  .kernel-table tr:hover td { background: #2d3748; }
</style>
</head>
<body>
<div class="header">
  <span class="status-dot" id="status-dot"></span>
  <h1>novatorch Dashboard</h1>
  <span class="badge" id="connection-badge">Connecting...</span>
  <span class="badge" style="background:#1a365d;color:#63b3ed" id="step-badge">Step 0</span>
</div>

<div class="grid">
  <!-- GPU Card -->
  <div class="card" id="gpu-card">
    <h2>GPU 0</h2>
    <div class="metric">
      <span class="metric-label">Utilization</span>
      <span class="metric-value" id="gpu-util">--</span>
    </div>
    <div class="bar-container"><div class="bar-fill" id="gpu-util-bar" style="width:0%"></div></div>
    <div class="metric">
      <span class="metric-label">VRAM</span>
      <span class="metric-value" id="gpu-mem">--</span>
    </div>
    <div class="bar-container"><div class="bar-fill" id="gpu-mem-bar" style="width:0%"></div></div>
    <div class="metric">
      <span class="metric-label">Temperature</span>
      <span class="metric-value" id="gpu-temp">--</span>
    </div>
    <div class="metric">
      <span class="metric-label">Power</span>
      <span class="metric-value" id="gpu-power">--</span>
    </div>
    <div class="metric">
      <span class="metric-label">SM Clock</span>
      <span class="metric-value" id="gpu-clock">--</span>
    </div>
  </div>

  <!-- Loss Chart -->
  <div class="card">
    <h2>Training Loss</h2>
    <div class="chart-container">
      <canvas id="loss-chart"></canvas>
    </div>
  </div>

  <!-- Throughput Chart -->
  <div class="card">
    <h2>Throughput (samples/s)</h2>
    <div class="chart-container">
      <canvas id="throughput-chart"></canvas>
    </div>
  </div>

  <!-- GPU Util Chart -->
  <div class="card">
    <h2>GPU Utilization History</h2>
    <div class="chart-container">
      <canvas id="util-chart"></canvas>
    </div>
  </div>

  <!-- Kernel Table -->
  <div class="card" style="grid-column: span 2">
    <h2>CUDA Kernel Timings</h2>
    <table class="kernel-table">
      <thead><tr>
        <th>Kernel</th><th>Calls</th><th>Total (ms)</th><th>Avg (ms)</th>
      </tr></thead>
      <tbody id="kernel-table-body">
        <tr><td colspan="4" style="color:#718096;padding:12px">No kernel data yet...</td></tr>
      </tbody>
    </table>
  </div>
</div>

<script>
const HISTORY = 60;
const lossData      = [];
const throughputData= [];
const utilData      = [];

function makeChart(id, label, color, yLabel='') {
  const ctx = document.getElementById(id).getContext('2d');
  return new Chart(ctx, {
    type: 'line',
    data: { labels: [], datasets: [{ label, data: [], borderColor: color,
            backgroundColor: color+'22', borderWidth: 2, pointRadius: 0,
            tension: 0.4, fill: true }] },
    options: {
      responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { display: false },
        y: { grid: { color: '#2d3748' }, ticks: { color: '#718096' },
             title: { display: !!yLabel, text: yLabel, color: '#718096' } }
      }
    }
  });
}

const lossChart      = makeChart('loss-chart',       'Loss',         '#f6ad55');
const throughputChart= makeChart('throughput-chart',  'Samples/s',   '#68d391');
const utilChart      = makeChart('util-chart',        'GPU Util %',  '#63b3ed');

function pushChart(chart, val) {
  chart.data.labels.push('');
  chart.data.datasets[0].data.push(val);
  if (chart.data.labels.length > HISTORY) {
    chart.data.labels.shift();
    chart.data.datasets[0].data.shift();
  }
  chart.update('none');
}

let step = 0;

const ws = new WebSocket(`ws://${location.host}/ws`);
ws.onopen  = () => {
  document.getElementById('connection-badge').textContent = 'Live';
  document.getElementById('connection-badge').style.background = '#276749';
};
ws.onclose = () => {
  document.getElementById('connection-badge').textContent = 'Disconnected';
  document.getElementById('connection-badge').style.background = '#742a2a';
};

ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);

  // GPU metrics
  if (d.gpu && d.gpu.length > 0) {
    const g = d.gpu[0];
    document.getElementById('gpu-card').querySelector('h2').textContent =
      g.name || 'GPU 0';
    document.getElementById('gpu-util').textContent = g.utilization_pct.toFixed(0) + '%';
    document.getElementById('gpu-util-bar').style.width = g.utilization_pct + '%';
    const hot = g.utilization_pct > 80;
    document.getElementById('gpu-util-bar').className = 'bar-fill' + (hot ? ' hot' : '');

    document.getElementById('gpu-mem').textContent =
      `${g.memory_used_mb} / ${g.memory_total_mb} MB`;
    document.getElementById('gpu-mem-bar').style.width = g.memory_pct + '%';

    document.getElementById('gpu-temp').textContent  = g.temperature_c.toFixed(0) + ' °C';
    document.getElementById('gpu-power').textContent = g.power_w.toFixed(0) + ' W';
    document.getElementById('gpu-clock').textContent = g.sm_clock_mhz + ' MHz';

    pushChart(utilChart, g.utilization_pct);
  }

  // Training stats
  if (d.training) {
    const steps = d.training.steps;
    if (steps.length > 0) {
      const last = steps[steps.length - 1];
      pushChart(lossChart, last.loss);
      pushChart(throughputChart, last.throughput);
      step = steps.length;
      document.getElementById('step-badge').textContent = `Step ${step}`;
    }

    // Kernel table
    if (d.training.kernels && d.training.kernels.length > 0) {
      const tbody = document.getElementById('kernel-table-body');
      const sorted = d.training.kernels.sort((a,b) => b.total_ms - a.total_ms);
      tbody.innerHTML = sorted.slice(0, 10).map(k => `
        <tr>
          <td>${k.name}</td>
          <td>${k.count}</td>
          <td>${k.total_ms.toFixed(3)}</td>
          <td>${k.avg_ms.toFixed(3)}</td>
        </tr>`).join('');
    }
  }
};
</script>
</body>
</html>"""


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="novatorch Dashboard Server")
    p.add_argument("--host",   default="0.0.0.0",  help="Host to bind to")
    p.add_argument("--port",   default=8000, type=int, help="Port number")
    p.add_argument("--reload", action="store_true",   help="Auto-reload on code change")
    args = p.parse_args()

    print(f"\nnovatorch Dashboard running at http://localhost:{args.port}")
    print("Press Ctrl+C to stop\n")

    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        app_dir=str(Path(__file__).parent),
    )
