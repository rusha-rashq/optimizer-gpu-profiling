"""
profile_optimizers.py -- per-step GPU cost of Adam, Muon and Shampoo on a T4.

Colab (Runtime > Change runtime type > T4 GPU):
    !pip -q install nvidia-ml-py
    !python profile_optimizers.py --quick        # smoke test, ~2 min
    !python profile_optimizers.py                # full sweep, DIM 512..4096 (~15-25 min)
    !zip -r results.zip results                  # download and share

Outputs in ./results/:
    results.csv      one row per (DIM, optimizer config): time, FLOPs, bytes, roofline, kernels
    phases.csv       per-phase GPU time (momentum / NS / stats / eigh / ...)
    kernels.csv      top kernels per config from torch.profiler
    eigh_check.csv   eigh time on low-rank vs full-rank matrices, cuSOLVER vs MAGMA
    ns_accuracy.csv  FP16 / fused / batched Newton-Schulz vs the FP32 reference
    schedule_check.csv   real precond_every schedule vs the amortization formula
    env.json         GPU, driver, torch version, clocks
    step_time_vs_dim.png, phase_breakdown.png, roofline.png
"""

import argparse, contextlib, csv, json, math, os, statistics, threading, time
from collections import defaultdict

import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity, record_function

# ----------------------------------------------------------------------------
# T4 constants. PEAK_FP32 is the best cuBLAS SGEMM median from the cuda-gemm
# project (6.28 TFLOP/s at N=1024, a seconds-long benchmark), not the 8.1 TFLOP/s
# datasheet number. Bandwidth and the FP16 tensor-core number are datasheet values.
# Classification does NOT use these nominal peaks: it uses clock-adjusted roofs
# built from each row's measured SM clock (see clock_peak / classify).
# ----------------------------------------------------------------------------
PEAK_FP32 = 6.3e12
PEAK_FP16_TC = 65e12
PEAK_BW = 320e9
RIDGE_FP32 = PEAK_FP32 / PEAK_BW          # ~20 FLOP/byte
FP32_FLOP_PER_CLK = 2560 * 2              # 2560 CUDA cores x 1 FMA
TC_FP16_FLOP_PER_CLK = 320 * 64 * 2       # 320 tensor cores x 64 FP16 FMA = 40960 FLOP/clk (65 TF/s at 1590 MHz)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CUDA = DEV == "cuda"
OUT = "results"


# ============================================================================
# Timing helpers
# ============================================================================
def sync():
    if CUDA:
        torch.cuda.synchronize()


class GpuTimer:
    """Wall time of a region on the GPU stream (CUDA events), CPU fallback for smoke tests."""
    def __enter__(self):
        sync()
        self.c0 = time.perf_counter()
        if CUDA:
            self.s = torch.cuda.Event(enable_timing=True)
            self.e = torch.cuda.Event(enable_timing=True)
            self.s.record()
        return self

    def __exit__(self, *a):
        if CUDA:
            self.e.record()
        self.cpu_ms = (time.perf_counter() - self.c0) * 1e3   # host time to *launch* (before sync)
        sync()
        self.ms = self.s.elapsed_time(self.e) if CUDA else (time.perf_counter() - self.c0) * 1e3


class PhaseTimer:
    """Accumulates GPU time per named phase inside optimizer.step() with CUDA events.
    Also emits a record_function range so phases show up in torch.profiler traces."""
    def __init__(self):
        self.on, self.segs = False, []

    @contextlib.contextmanager
    def __call__(self, name):
        with record_function(name):
            if self.on and CUDA:
                s = torch.cuda.Event(enable_timing=True); s.record()
            elif self.on:
                t0 = time.perf_counter()
            try:
                yield
            finally:
                if self.on and CUDA:
                    e = torch.cuda.Event(enable_timing=True); e.record()
                    self.segs.append((name, s, e))
                elif self.on:
                    self.segs.append((name, (time.perf_counter() - t0) * 1e3, None))

    def collect(self):
        sync()
        out = defaultdict(float)
        for name, s, e in self.segs:
            out[name] += s.elapsed_time(e) if e is not None else s
        self.segs = []
        return dict(out)


PT = PhaseTimer()


class ClockMonitor:
    """Samples SM clock and board power every 50 ms (needs nvidia-ml-py). Catches power-cap throttling."""
    def __init__(self):
        self.ok = False
        if CUDA:
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nv, self.h, self.ok = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0), True
            except Exception:
                print("  [warn] nvidia-ml-py not available: clocks/power not logged")

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append((self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM),
                                     self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0))
            except Exception:
                pass
            time.sleep(0.05)

    def __enter__(self):
        self.samples, self._stop = [], threading.Event()
        if self.ok:
            self.t = threading.Thread(target=self._run, daemon=True); self.t.start()
        return self

    def __exit__(self, *a):
        if self.ok:
            self._stop.set(); self.t.join()

    def summary(self):
        if not self.samples:
            return dict(sm_mhz=float("nan"), sm_mhz_min=float("nan"), power_w=float("nan"))
        clk = [s[0] for s in self.samples]; pw = [s[1] for s in self.samples]
        return dict(sm_mhz=statistics.median(clk), sm_mhz_min=min(clk), power_w=statistics.median(pw))


# ============================================================================
# Muon: momentum, then Newton-Schulz orthogonalization of each 2-D update.
# ============================================================================
NS_COEF = (3.4445, -4.7750, 2.0315)        # Keller Jordan's quintic coefficients


def ns_reference(G, steps=5, eps=1e-7):
    """As in the original reference: every scale/add is its own elementwise kernel."""
    a, b, c = NS_COEF
    X = G / (G.norm() + eps)
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.mT if tr else X


def ns_fused(G, steps=5, eps=1e-7, dtype=torch.float32):
    """Same math, but the scale+add is folded into the GEMM (addmm/baddbmm use cuBLAS alpha/beta).
    Accepts (N,N) or a batched stack (L,N,N). dtype=float16 routes the GEMMs to tensor cores on T4.
    The norm is taken in FP32 before the cast so it cannot overflow FP16."""
    a, b, c = NS_COEF
    X = (G / (G.norm(dim=(-2, -1), keepdim=True) + eps)).to(dtype)
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    mm = torch.baddbmm if X.dim() == 3 else torch.addmm
    for _ in range(steps):
        A = X @ X.mT
        B = mm(A, A, A, beta=b, alpha=c)          # b*A + c*A@A
        X = mm(X, B, X, beta=a, alpha=1.0)        # a*X + B@X
    if tr:
        X = X.mT
    return X.to(G.dtype)


MUON_VARIANTS = ["fp32_ref", "fp32_fused", "fp32_fused_batched", "fp16_fused", "fp16_fused_batched"]


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5, variant="fp32_ref"):
        assert variant in MUON_VARIANTS
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps, variant=variant))

    @torch.no_grad()
    def step(self):
        g = self.param_groups[0]
        ps = [p for p in g["params"] if p.grad is not None]
        with PT("muon/momentum"):
            for p in ps:
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                st["buf"].mul_(g["momentum"]).add_(p.grad)      # heavy-ball (not Nesterov)
        W = [p for p in ps if p.ndim == 2]
        v, n = g["variant"], g["ns_steps"]
        with PT("muon/ns"):
            dt = torch.float16 if v.startswith("fp16") else torch.float32
            if v == "fp32_ref":
                ups = [ns_reference(self.state[p]["buf"], n) for p in W]
            elif v.endswith("batched"):          # one batched GEMM per NS op for all layers
                ups = ns_fused(torch.stack([self.state[p]["buf"] for p in W]), n, dtype=dt).unbind(0)
            else:
                ups = [ns_fused(self.state[p]["buf"], n, dtype=dt) for p in W]
        with PT("muon/update"):
            for p, u in zip(W, ups):
                p.add_(u, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)
            for p in ps:
                if p.ndim != 2:                  # biases: momentum SGD
                    p.add_(self.state[p]["buf"], alpha=-g["lr"])


# ============================================================================
# Shampoo: L += G G^T, R += G^T G, update = L^{-1/4} G R^{-1/4}.
# Inverse roots via eigh, recomputed every precond_every steps.
# ============================================================================
def inv_root(M, p, eps):
    with PT("shampoo/eigh"):
        vals, vecs = torch.linalg.eigh(M + eps * torch.eye(M.size(0), device=M.device, dtype=M.dtype))
    with PT("shampoo/recon"):
        d = vals.clamp_min(eps).pow(-1.0 / p)
        return (vecs * d) @ vecs.mT              # V diag(d) V^T with ONE GEMM (column scaling)


class Shampoo(torch.optim.Optimizer):
    """warm_stats=True seeds L and R with a full-rank SPD matrix to emulate statistics accumulated
    over a long run. Without it, after a few steps L/R have rank <= BATCH*steps, eigh sees thousands of
    near-zero eigenvalues and cuSOLVER's divide-and-conquer deflates them, so it can look cheaper than
    steady state. eigh_check.csv measures exactly that gap."""
    def __init__(self, params, lr=1e-3, precond_every=1, eps=1e-6, warm_stats=True):
        super().__init__(params, dict(lr=lr, precond_every=precond_every, eps=eps, warm_stats=warm_stats))

    @staticmethod
    def _spd(n, ref):
        A = torch.randn(n, n, device=ref.device, dtype=ref.dtype) / math.sqrt(n)
        return A @ A.mT + 1e-3 * torch.eye(n, device=ref.device, dtype=ref.dtype)

    @torch.no_grad()
    def step(self, refresh=None):
        """refresh=None follows the precond_every schedule; True/False forces a root / cheap step
        (used to time the two step types separately)."""
        g = self.param_groups[0]
        for p in g["params"]:
            if p.grad is None:
                continue
            G, st = p.grad, self.state[p]
            if p.ndim != 2:
                with PT("shampoo/other"):
                    p.add_(G, alpha=-g["lr"])
                continue
            if not st:
                st["t"] = 0
                mk = self._spd if g["warm_stats"] else (lambda n, r: torch.zeros(n, n, device=r.device))
                st["L"], st["R"] = mk(G.size(0), G), mk(G.size(1), G)
            with PT("shampoo/stats"):
                st["L"].addmm_(G, G.mT)          # L += G G^T  (one GEMM, beta=1)
                st["R"].addmm_(G.mT, G)          # R += G^T G
            do = (st["t"] % g["precond_every"] == 0) if refresh is None else refresh
            if do or "Linv" not in st:
                st["Linv"] = inv_root(st["L"], 4, g["eps"])
                st["Rinv"] = inv_root(st["R"], 4, g["eps"])
            st["t"] += 1
            with PT("shampoo/precond"):
                p.add_(st["Linv"] @ G @ st["Rinv"], alpha=-g["lr"])


# ============================================================================
# Analytical cost model: FLOPs and *compulsory* DRAM bytes per optimizer step.
# Multiply-add = 2 FLOPs. Bytes = every operand read once + result written once (FP32 = 4 B).
# This is a LOWER bound on traffic (real GEMMs re-read tiles; elementwise chains re-read temps),
# so arithmetic intensity here is an UPPER bound.
# ============================================================================
def gemm(m, k, n, bpe=4, beta=False):
    return 2 * m * k * n, bpe * (m * k + k * n + m * n + (m * n if beta else 0))


def ew(numel, flops_per, passes, bpe=4):
    """Elementwise op: flops_per FLOPs per element, `passes` = tensors read + written."""
    return flops_per * numel, bpe * passes * numel


def add(*ts):
    return sum(t[0] for t in ts), sum(t[1] for t in ts)


def scale(t, s):
    return t[0] * s, t[1] * s


EIGH_FLOP_CONST = 9.0   # symmetric eigensolver with eigenvectors ~9 N^3 (Golub & Van Loan convention)


def cost_model(N, layers):
    """Returns {component: (flops, bytes)} for ONE step over all `layers` N x N weights (+ biases)."""
    P = N * N
    c = {}
    # --- Adam: per element m-lerp(3) v-update(4) sqrt(1) /bc2(1) +eps(1) m/denom*lr and p-=(3) ~ 13 FLOPs
    # fused: read p,g,m,v + write p,m,v = 7 passes. foreach (PyTorch _multi_tensor_adam): lerp_ 3,
    # mul_ 2, addcmul_ 3, sqrt 2, div_ 2, add_ 2, addcdiv_ 4 = 18 passes.
    c["adam_fused"] = scale(ew(P + N, 13, 7), layers)
    c["adam_foreach"] = scale(ew(P + N, 13, 18), layers)
    # --- Muon (fp32_ref as written), per layer
    mom = ew(P, 2, 5)                                  # mul_ (2 passes) + add_ (3 passes)
    ns_iter = add(gemm(N, N, N), gemm(N, N, N), gemm(N, N, N), ew(P, 5, 12))  # 3 GEMMs + 5 elementwise ops
    ns = add(ew(P, 2, 1), ew(P, 1, 2), scale(ns_iter, 5))                     # norm, divide, 5 iterations
    upd = ew(P, 2, 3)
    c["muon/momentum"], c["muon/ns"], c["muon/update"] = (scale(x, layers) for x in (mom, ns, upd))
    c["muon_ns_gemm_only"] = scale(scale(gemm(N, N, N), 15), layers)
    # --- Shampoo, per layer
    stats = add(gemm(N, N, N, beta=True), gemm(N, N, N, beta=True))           # L += GG^T, R += G^TG
    precond = add(gemm(N, N, N), gemm(N, N, N), ew(P, 2, 3))                  # Linv@G@Rinv, p.add_
    # eigh bytes: tridiagonalization (sytrd) does half its 4/3 N^3 FLOPs as BLAS-2 symv, each streaming the
    # trailing (N-i)^2/2 triangle from DRAM -> sum ~ N^3/6 elements = (2/3) N^3 bytes. That term dominates.
    eigh_one = (EIGH_FLOP_CONST * N ** 3, 4 * N ** 3 / 6 + 4 * 3 * P)
    eye_add = ew(P, 2, 6)                                                     # eye alloc, eps*eye, M+
    recon_one = add(ew(P, 1, 2), gemm(N, N, N))                               # V*d, (V d) V^T
    c["shampoo/stats"] = scale(stats, layers)
    c["shampoo/precond"] = scale(precond, layers)
    c["shampoo/eigh"] = scale(add(eigh_one, eye_add), 2 * layers)
    c["shampoo/recon"] = scale(recon_one, 2 * layers)
    return c


def config_cost(name, N, layers, k=1):
    c = cost_model(N, layers)
    if name.startswith("adam"):
        return c[name]
    if name.startswith("muon"):
        f, b = add(c["muon/momentum"], c["muon/ns"], c["muon/update"])
        if "fp16" in name:          # GEMM operands are 2 B; GEMM FLOPs unchanged
            gf, gb = c["muon_ns_gemm_only"]
            b = b - gb / 2
        return f, b
    if name == "shampoo_cheap":
        return add(c["shampoo/stats"], c["shampoo/precond"])
    if name == "shampoo_root":
        return add(c["shampoo/stats"], c["shampoo/precond"], c["shampoo/eigh"], c["shampoo/recon"])
    if name.startswith("shampoo_k"):
        cheap = config_cost("shampoo_cheap", N, layers)
        roots = add(c["shampoo/eigh"], c["shampoo/recon"])
        return add(cheap, scale(roots, 1.0 / k))
    raise KeyError(name)


# ============================================================================
# Benchmark harness
# ============================================================================
def make_model(dim, layers):
    torch.manual_seed(0)
    return nn.Sequential(*[nn.Linear(dim, dim) for _ in range(layers)]).to(DEV)


def fill_grads(model, dim, batch):
    """Real gradients from a fresh random batch every step (outside the timed region)."""
    x = torch.randn(batch, dim, device=DEV)
    model.zero_grad(set_to_none=False)
    model(x).pow(2).mean().backward()


def state_bytes(opt):
    return sum(t.numel() * t.element_size() for st in opt.state.values() for t in st.values()
               if torch.is_tensor(t))


def measure(model, step_fn, dim, batch, warmup=3, target_ms=250.0, max_steps=50):
    """Median over runs of the per-run mean step time. Each run is >= target_ms of timed step()
    work (or 1 step if a single step is longer). Gradients recomputed before every step, outside the timer."""
    for _ in range(warmup):
        fill_grads(model, dim, batch); step_fn()
    fill_grads(model, dim, batch)
    with GpuTimer() as t:
        step_fn()
    steps = max(1, min(max_steps, math.ceil(target_ms / max(t.ms, 1e-3))))
    runs = 5 if t.ms < 1500 else 3
    run_means, cpu = [], []
    with ClockMonitor() as mon:
        for _ in range(runs):
            ts = []
            for _ in range(steps):
                fill_grads(model, dim, batch)
                with GpuTimer() as t:
                    step_fn()
                ts.append(t.ms); cpu.append(t.cpu_ms)
            run_means.append(statistics.mean(ts))
    med = statistics.median(run_means)
    return dict(ms=med, spread_pct=100 * (max(run_means) - min(run_means)) / med, runs=runs,
                steps_per_run=steps, cpu_launch_ms=statistics.median(cpu), **mon.summary())


GEMM_KEYS = ("gemm", "s1688", "h1688", "xmma", "s884", "h884")


def kernel_profile(model, step_fn, dim, batch, tag):
    """One profiled step: kernel launches, kernel time, GEMM-kernel share, host syncs, top kernels."""
    fill_grads(model, dim, batch); sync()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if CUDA else [])
    with profile(activities=acts) as prof:
        step_fn(); sync()
    evs = prof.key_averages()
    attr = "device_time_total" if hasattr(evs[0], "device_time_total") else "cuda_time_total"
    kern, syncs, top = [], 0, []
    for ev in evs:
        is_dev = ev.device_type.name in ("CUDA", "PrivateUse1")
        # skip range annotations (ours contain "/"; PyTorch wraps every step in "Optimizer.step#X.step")
        if is_dev and "/" not in ev.key and not ev.key.startswith(("Optimizer.", "ProfilerStep")):
            kern.append((ev.key, ev.count, (getattr(ev, attr, 0) or 0) / 1e3))
        elif not is_dev and ev.key in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"):
            syncs += ev.count
    memops = [k for k in kern if k[0].lower().startswith(("memcpy", "memset"))]
    kern_only = [k for k in kern if k not in memops]
    tot = sum(k[2] for k in kern_only)
    gemm_ms = sum(k[2] for k in kern_only if any(s in k[0].lower() for s in GEMM_KEYS))
    for name, cnt, ms in sorted(kern_only, key=lambda k: -k[2])[:8]:
        top.append(dict(config=tag, kernel=name[:120], count=cnt, ms=round(ms, 4),
                        share=round(ms / tot, 4) if tot else float("nan")))
    return dict(kernels=sum(k[1] for k in kern_only), memops=sum(k[1] for k in memops),
                kernel_ms=tot, gemm_kernel_share=gemm_ms / tot if tot else float("nan"),
                host_syncs=syncs), top


def phase_times(model, step_fn, dim, batch, reps=3):
    """Median per-phase GPU time over a few steps (CUDA events around each phase)."""
    acc = defaultdict(list)
    for _ in range(reps):
        fill_grads(model, dim, batch)
        PT.on = True
        step_fn()
        for k, v in PT.collect().items():
            acc[k].append(v)
        PT.on = False
    return {k: statistics.median(v) for k, v in acc.items()}


def _nan(x):
    return x is None or x != x


def clock_peak(fp16, mhz):
    """Clock-adjusted compute roof (FLOP/s) at the row's measured median SM clock.
    Falls back to the nominal peak if no clock was logged."""
    if _nan(mhz):
        return PEAK_FP16_TC if fp16 else PEAK_FP32
    return (TC_FP16_FLOP_PER_CLK if fp16 else FP32_FLOP_PER_CLK) * mhz * 1e6


def classify(ai, tflops, peak, busy=float("nan"), kernels=float("nan"), syncs=float("nan")):
    """Stated rule, applied against the CLOCK-ADJUSTED roof:
      side  = memory if AI < ridge (= peak / 320 GB/s) else compute
      frac  = achieved FLOP/s / roof, roof = min(peak, AI * 320 GB/s)
      frac >= 0.5                       -> '<side>-bound'
      else >= 500 kernels or >= 8 syncs -> 'latency-bound'   (many small dependent kernels, e.g. eigh)
      else busy < 0.6                   -> 'launch-bound'    (GPU idle between kernels)
      else                              -> '<side>-side (under-utilized)'
    Returns (label, frac)."""
    side = "memory" if ai < peak / PEAK_BW else "compute"
    frac = tflops * 1e12 / min(peak, ai * PEAK_BW)
    if frac >= 0.5:
        return f"{side}-bound", frac
    if (not _nan(kernels) and kernels >= 500) or (not _nan(syncs) and syncs >= 8):
        return "latency-bound", frac
    if not _nan(busy) and busy < 0.6:
        return "launch-bound", frac
    return f"{side}-side (under-utilized)", frac


def derive(row, ref=None):
    """(Re)compute every DERIVED column of a results row from its measured columns
    (ms, sm_mhz, kernels, kernel_ms, host_syncs) and the analytical flops/bytes.
    ref: row whose clock/kernels/syncs to use (eigh rows borrow the Shampoo root step's)."""
    ref = ref or row
    fp16 = "fp16" in row["config"]
    nominal = PEAK_FP16_TC if fp16 else PEAK_FP32
    peak = clock_peak(fp16, ref.get("sm_mhz"))
    row["pct_of_peak_flops"] = 100 * row["tflops"] * 1e12 / nominal
    row["pct_of_peak_bw"] = 100 * row["gbps"] * 1e9 / PEAK_BW
    row["clock_peak_tflops"] = peak / 1e12
    row["clock_ridge_ai"] = peak / PEAK_BW
    label, frac = classify(row["ai"], row["tflops"], peak, row.get("busy_frac"),
                           ref.get("kernels"), ref.get("host_syncs"))
    row["pct_of_clock_roof"] = 100 * frac
    row["bound"] = label
    return row


def label_amortized(row, root, cheap):
    """Amortized Shampoo rows: label by whichever step type dominates the amortized time."""
    k = row.get("k")
    k = int(k) if not _nan(k) else int(row["config"].split("_k")[1])
    root_part, cheap_part = root["ms"] / k, cheap["ms"] * (k - 1) / k
    dom, what = (root, "eigh") if root_part >= cheap_part else (cheap, "GEMM")
    row["bound"] = f"{dom['bound']} ({what}-dominated)"
    return row


def finish_row(row, N, layers, name, k=1):
    f, b = config_cost(name, N, layers, k)
    row.update(flops=f, bytes=b, ai=f / b, tflops=f / (row["ms"] * 1e-3) / 1e12,
               gbps=b / (row["ms"] * 1e-3) / 1e9)
    busy = row.get("kernel_ms", float("nan")) / row["ms"] if row.get("kernel_ms") else float("nan")
    row["busy_frac"] = busy
    return derive(row)


# ============================================================================
# Experiments
# ============================================================================
def eigh_check(dims, batch, out):
    """(a) eigh on a rank-<=BATCH matrix (G G^T from one real gradient) vs a full-rank SPD matrix;
    (b) cuSOLVER vs MAGMA backends. Answers: is the eigh cost we profile the steady-state cost,
    and is the library choice leaving speed on the table?"""
    rows = []
    libs = ["cusolver", "magma"] if CUDA else ["default"]
    for N in dims:
        m = make_model(N, 1); fill_grads(m, N, batch)
        G = m[0].weight.grad
        low = G @ G.mT + 1e-6 * torch.eye(N, device=DEV)
        full = Shampoo._spd(N, G)
        for lib in libs:
            try:
                if CUDA:
                    torch.backends.cuda.preferred_linalg_library(lib)
                for kind, M in (("rank<=%d" % batch, low), ("full-rank", full)):
                    torch.linalg.eigh(M); sync()                         # warm-up / handle creation
                    ts = []
                    for _ in range(3 if N >= 4096 else 5):
                        with GpuTimer() as t:
                            torch.linalg.eigh(M)
                        ts.append(t.ms)
                    ms = statistics.median(ts)
                    floor_ms = (4 * N ** 3 / 6) / PEAK_BW * 1e3
                    rows.append(dict(dim=N, backend=lib, matrix=kind, eigh_ms=ms,
                                     equiv_tflops=EIGH_FLOP_CONST * N ** 3 / (ms * 1e-3) / 1e12,
                                     symv_bw_floor_ms=floor_ms))
                    print(f"  eigh N={N:5d} {lib:9s} {kind:10s} {ms:9.2f} ms  "
                          f"(BLAS-2 bandwidth floor {floor_ms:7.2f} ms)")
            except Exception as ex:
                print(f"  eigh N={N} backend {lib} failed: {ex}")
        del m
    if CUDA:
        torch.backends.cuda.preferred_linalg_library("default")
    write_csv(os.path.join(out, "eigh_check.csv"), rows)


def ns_accuracy(dims, batch, out):
    """Does FP16 / fusing / batching change Muon's update? Compare each variant's NS output O_v with
    the FP32 reference O_ref on (a) a real gradient and (b) a Gaussian matrix. Also report how far
    both are from the exact polar factor U V^T, which quintic NS deliberately does NOT reach
    (its singular values land in roughly [0.7, 1.2]). If FP16 error << that intrinsic deviation,
    FP16 is numerically free for Muon."""
    rows = []
    for N in dims:
        m = make_model(N, 1); fill_grads(m, N, batch)
        inputs = {"real_grad": m[0].weight.grad.clone(),
                  "gaussian": torch.randn(N, N, device=DEV)}
        for src, G in inputs.items():
            ref = ns_reference(G)
            polar = None
            if src == "gaussian" and N <= 2048:
                U, S, Vh = torch.linalg.svd(G.double())
                polar = (U @ Vh).float()
            for v in ["fp32_fused", "fp16_fused", "fp16_fused_batched"]:
                O = ns_fused(G.unsqueeze(0), dtype=torch.float16).squeeze(0) if v == "fp16_fused_batched" \
                    else ns_fused(G, dtype=torch.float16 if "fp16" in v else torch.float32)
                sv = torch.linalg.svdvals(O.double())
                svr = torch.linalg.svdvals(ref.double())
                r = dict(dim=N, input=src, variant=v,
                         rel_err_vs_fp32=((O - ref).norm() / ref.norm()).item(),
                         cosine_vs_fp32=(torch.sum(O * ref) / (O.norm() * ref.norm())).item(),
                         finite=bool(torch.isfinite(O).all()),
                         sv_max=sv.max().item(), sv_median=sv.median().item(),
                         ref_sv_max=svr.max().item(), ref_sv_median=svr.median().item())
                if polar is not None:
                    r["ref_dist_to_polar"] = ((ref - polar).norm() / polar.norm()).item()
                    r["var_dist_to_polar"] = ((O - polar).norm() / polar.norm()).item()
                rows.append(r)
                print(f"  NS N={N:5d} {src:9s} {v:19s} rel_err={r['rel_err_vs_fp32']:.2e} "
                      f"cos={r['cosine_vs_fp32']:.6f} sv_max={r['sv_max']:.3f}")
        del m
    write_csv(os.path.join(out, "ns_accuracy.csv"), rows)


def schedule_check(N, layers, batch, k, out):
    """Validate the amortization formula: run the REAL precond_every=k schedule over 2 full periods,
    aligned so exactly 2 root steps fall in the window, and compare with (root + (k-1)*cheap)/k."""
    model = make_model(N, layers)
    opt = Shampoo(model.parameters(), precond_every=k)
    for _ in range(k):                      # t = 0..k-1 (root at t=0)
        fill_grads(model, N, batch); opt.step()
    ts = []
    for _ in range(2 * k):                  # t = k..3k-1 -> roots at t=k and t=2k
        fill_grads(model, N, batch)
        with GpuTimer() as t:
            opt.step()
        ts.append(t.ms)
    real = statistics.mean(ts)
    srt = sorted(ts)
    root, cheap = statistics.mean(srt[-2:]), statistics.median(srt[:-2])
    formula = (root + (k - 1) * cheap) / k
    row = dict(dim=N, k=k, real_schedule_mean_ms=real, formula_ms=formula,
               err_pct=100 * (formula - real) / real, median_of_all_steps_ms=statistics.median(ts))
    print(f"  schedule N={N} k={k}: real mean {real:.2f} ms, formula {formula:.2f} ms, "
          f"naive median {row['median_of_all_steps_ms']:.2f} ms  <- the trap")
    write_csv(os.path.join(out, "schedule_check.csv"), [row])


# ============================================================================
# Output helpers + plots
# ============================================================================
def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


# Validated categorical palette (fixed order, light surface).
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def make_plots(rows, phase_rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) step time vs DIM, log-log, with N^2 and N^3 guide slopes
    series = [("adam_fused", "Adam (fused)"), ("adam_foreach", "Adam (foreach)"),
              ("muon_fp32_ref", "Muon FP32"), ("muon_fp16_fused_batched", "Muon FP16 batched"),
              ("shampoo_k1", "Shampoo k=1"), ("shampoo_k10", "Shampoo k=10"), ("shampoo_k100", "Shampoo k=100")]
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    dims = sorted({r["dim"] for r in rows})
    for i, (cfg, lab) in enumerate(series):
        pts = sorted((r["dim"], r["ms"]) for r in rows if r["config"] == cfg)
        if pts:
            ax.plot(*zip(*pts), color=PAL[i], lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab)
    if len(dims) > 1:
        d0, d1 = dims[0], dims[-1]
        ys = [r["ms"] for r in rows]
        y0 = statistics.median(ys)
        for p, ls in ((2, ":"), (3, "--")):
            ax.plot([d0, d1], [y0, y0 * (d1 / d0) ** p], color="#9c9c9c", lw=1, ls=ls)
            ax.text(d1, y0 * (d1 / d0) ** p, f"  ∝N^{p}", color=INK2, fontsize=8, va="center")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(dims); ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("DIM (N), each layer N×N", color=INK2); ax.set_ylabel("optimizer.step() time (ms), log", color=INK2)
    ax.set_title("Per-step optimizer cost on T4 (4 layers)", color=INK, fontsize=11, loc="left")
    _style(ax); ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "step_time_vs_dim.png")); plt.close(fig)

    # 2) phase breakdown (share of step GPU time) at smallest and largest DIM
    pick = [("muon_fp32_ref", "Muon FP32"), ("muon_fp16_fused_batched", "Muon FP16 batched"),
            ("shampoo_root", "Shampoo root step"), ("shampoo_cheap", "Shampoo cheap step")]
    order = ["muon/momentum", "muon/ns", "muon/update", "shampoo/stats", "shampoo/eigh",
             "shampoo/recon", "shampoo/precond", "shampoo/other"]
    pdims = [d for d in (dims[0], dims[-1])] if dims else []
    pdims = sorted(set(pdims))
    fig, axes = plt.subplots(1, len(pdims), figsize=(5.2 * len(pdims), 3.6), dpi=150, squeeze=False)
    for ax, d in zip(axes[0], pdims):
        ylabels = []
        for yi, (cfg, lab) in enumerate(pick):
            pr = next((p for p in phase_rows if p["config"] == cfg and p["dim"] == d), None)
            if not pr:
                continue
            val = lambda k: pr.get(k, 0) if not _nan(pr.get(k, 0)) and pr.get(k, 0) != "" else 0
            tot = sum(val(k) for k in order)
            left = 0
            for ci, k in enumerate(order):
                v = val(k)
                if v <= 0:
                    continue
                w = 100 * v / tot
                ax.barh(yi, w, left=left, color=PAL[ci], height=0.6, edgecolor="white", linewidth=2,
                        label=k if d == pdims[0] and yi == 0 or False else None)
                if w > 9:
                    ax.text(left + w / 2, yi, k.split("/")[1], ha="center", va="center", fontsize=7,
                            color="#0b0b0b" if PAL[ci] == "#f2a600" else "white")
                left += w
            ylabels.append((yi, f"{lab}\n{tot:.1f} ms"))
        ax.set_yticks([y for y, _ in ylabels]); ax.set_yticklabels([l for _, l in ylabels], fontsize=8, color=INK)
        ax.set_xlim(0, 100); ax.set_xlabel("share of step GPU time (%)", color=INK2)
        ax.set_title(f"DIM = {d}", color=INK, fontsize=10, loc="left"); _style(ax); ax.grid(False, axis="y")
        ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(out, "phase_breakdown.png")); plt.close(fig)

    # 3) roofline (nominal 6.3 TF/s FP32 roof, sustained-clock FP32 roof dotted, FP16 TC roof dashed)
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    xs = [10 ** (i / 20) for i in range(-30, 81)]
    ax.plot(xs, [min(PEAK_FP32, x * PEAK_BW) / 1e12 for x in xs], color=INK, lw=1.5)
    ax.plot(xs, [min(PEAK_FP16_TC, x * PEAK_BW) / 1e12 for x in xs], color=INK2, lw=1, ls="--")
    sus = [r for r in rows if r["config"] == "muon_fp32_ref" and r.get("sm_mhz") == r.get("sm_mhz")]
    if sus:
        r0 = max(sus, key=lambda r: r["dim"]); f32 = 2560 * 2 * r0["sm_mhz"] * 1e6
        ax.plot(xs, [min(f32, x * PEAK_BW) / 1e12 for x in xs], color=PAL[0], lw=1, ls=":")
        ax.text(xs[-1], f32 / 1e12 / 1.5, f"FP32 at sustained {r0['sm_mhz']:.0f} MHz ({f32/1e12:.1f} TF/s)",
                ha="right", va="top", fontsize=8, color=INK2)
    ax.text(xs[-1], PEAK_FP32 / 1e12, "FP32 6.3 TF/s (cuda-gemm cuBLAS)", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.text(xs[-1], PEAK_FP16_TC / 1e12, "FP16 tensor core 65 TF/s (datasheet)", ha="right", va="bottom",
            fontsize=8, color=INK2)
    rl = [("adam_fused", "Adam fused"), ("muon_fp32_ref", "Muon FP32"), ("muon_fp16_fused_batched", "Muon FP16 batched"),
          ("shampoo_cheap", "Shampoo cheap step"), ("eigh", "eigh (full-rank)")]
    for i, (cfg, lab) in enumerate(rl):
        pts = [(r["ai"], r["tflops"], r["dim"]) for r in rows if r["config"] == cfg]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=PAL[i], lw=1, alpha=0.5)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=[max(12, 12 + 14 * math.log2(p[2] / 256)) for p in pts],
                   color=PAL[i], edgecolor="white", linewidth=1.5, zorder=3, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / compulsory DRAM byte), log", color=INK2)
    ax.set_ylabel("achieved TFLOP/s, log", color=INK2)
    ax.set_title("T4 roofline: optimizer steps (marker size grows with DIM)", color=INK, fontsize=11, loc="left")
    _style(ax); ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "roofline.png")); plt.close(fig)


# ============================================================================
# Re-analysis of saved results (no GPU): measured columns are never modified
# ============================================================================
DERIVED = ("pct_of_peak_flops", "pct_of_peak_bw", "clock_peak_tflops", "clock_ridge_ai", "pct_of_clock_roof", "bound")


def _load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k in ("config", "bound", "derived"):
                    continue
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    r[k] = float("nan")
            r["dim"] = int(r["dim"])
            rows.append(r)
    return rows


def reanalyze(d):
    path = os.path.join(d, "results.csv")
    rows = _load(path)
    before = {(r["config"], r["dim"]): r.get("bound") for r in rows}
    by = {(r["config"], r["dim"]): r for r in rows}
    for r in rows:                                    # plain rows first
        if not r["config"].startswith(("shampoo_k", "eigh")):
            derive(r)
    for r in rows:
        if r["config"] == "eigh":
            derive(r, ref=by[("shampoo_root", r["dim"])])
        elif r["config"].startswith("shampoo_k"):
            root, cheap = by[("shampoo_root", r["dim"])], by[("shampoo_cheap", r["dim"])]
            derive(r, ref=root)
            label_amortized(r, root, cheap)
    # Write back: every non-derived column is copied VERBATIM from the original file (strings untouched);
    # only DERIVED columns are replaced.
    with open(path) as f:
        raw = list(csv.DictReader(f))
    out = []
    for orig, r in zip(raw, rows):
        o = dict(orig)
        for k in DERIVED:
            v = r.get(k, "")
            o[k] = repr(v) if isinstance(v, float) else v
        out.append(o)
    write_csv(path, out)
    print(f"{'config':26s} {'dim':>5s} {'old bound':32s} -> new bound (pct of clock-adjusted roof)")
    for r in rows:
        print(f"{r['config']:26s} {r['dim']:5d} {str(before[(r['config'], r['dim'])]):32s} -> "
              f"{r['bound']} ({r['pct_of_clock_roof']:.0f}%)")
    pp = os.path.join(d, "phases.csv")
    make_plots(rows, _load(pp) if os.path.exists(pp) else [], d)
    print(f"\nrewrote derived columns in {path}; plots regenerated in {d}/")


# ============================================================================
# Main sweep
# ============================================================================
def main(argv=None):
    """Notebook: main(["--quick"]) or main([]). Script: python profile_optimizers.py [flags]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 10, 100])
    ap.add_argument("--quick", action="store_true", help="DIM 512,1024 only")
    ap.add_argument("--skip", nargs="*", default=[], help="any of: eigh ns schedule plots")
    ap.add_argument("--reanalyze", metavar="DIR", help="recompute derived columns + plots from DIR/results.csv "
                    "and DIR/phases.csv; no GPU, nothing is re-measured")
    a = ap.parse_args(argv)
    if a.reanalyze:
        return reanalyze(a.reanalyze)
    if a.quick:
        a.dims = [d for d in a.dims if d <= 1024] or a.dims[:2]
    os.makedirs(OUT, exist_ok=True)

    env = dict(device=torch.cuda.get_device_name(0) if CUDA else "cpu", torch=torch.__version__,
               cuda=torch.version.cuda, dims=a.dims, layers=a.layers, batch=a.batch,
               linalg_backend=str(torch.backends.cuda.preferred_linalg_library()) if CUDA else "n/a")
    print(json.dumps(env, indent=1))
    json.dump(env, open(os.path.join(OUT, "env.json"), "w"), indent=1)

    rows, phase_rows, kern_rows = [], [], []

    def run(cfg, N, model, opt, step_fn, cost_name=None, k=1):
        mem0 = torch.cuda.memory_allocated() if CUDA else 0
        r = dict(config=cfg, dim=N, k=k)
        r.update(measure(model, step_fn, N, a.batch))
        prof, top = kernel_profile(model, step_fn, N, a.batch, f"{cfg}@{N}")
        r.update(prof); kern_rows.extend(top)
        ph = phase_times(model, step_fn, N, a.batch)
        if ph:
            phase_rows.append(dict(config=cfg, dim=N, **ph))
        if CUDA:
            torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            fill_grads(model, N, a.batch); b2 = torch.cuda.memory_allocated()
            step_fn(); sync()
            r["peak_temp_mb"] = (torch.cuda.max_memory_allocated() - b2) / 2 ** 20
        r["state_mb"] = state_bytes(opt) / 2 ** 20
        r["finite"] = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        finish_row(r, N, a.layers, cost_name or cfg, k)
        rows.append(r)
        print(f"  {cfg:24s} N={N:5d} {r['ms']:10.3f} ms  ±{r['spread_pct']:4.1f}%  "
              f"{r['tflops']:6.2f} TF/s  {r['gbps']:6.1f} GB/s  AI={r['ai']:7.2f}  "
              f"kern={r['kernels']:5d}  busy={r['busy_frac']:.2f}  clk={r['sm_mhz']}  {r['bound']}"
              + ("" if r["finite"] else "  [NON-FINITE PARAMS!]"))
        return r

    for N in a.dims:
        print(f"\n===== DIM {N} =====")
        for fused in (False, True):
            m = make_model(N, a.layers)
            o = torch.optim.Adam(m.parameters(), lr=1e-3, fused=fused, foreach=not fused)
            run("adam_fused" if fused else "adam_foreach", N, m, o, o.step); del m, o
        for v in MUON_VARIANTS:
            m = make_model(N, a.layers); o = Muon(m.parameters(), variant=v)
            run(f"muon_{v}", N, m, o, o.step); del m, o
        m = make_model(N, a.layers); o = Shampoo(m.parameters())
        root = run("shampoo_root", N, m, o, lambda: o.step(refresh=True))
        cheap = run("shampoo_cheap", N, m, o, lambda: o.step(refresh=False))
        for k in a.ks:      # amortized: (root + (k-1) cheap) / k, validated by schedule_check
            r = dict(config=f"shampoo_k{k}", dim=N, k=k,
                     ms=(root["ms"] + (k - 1) * cheap["ms"]) / k, sm_mhz=root["sm_mhz"],
                     state_mb=root["state_mb"], kernels=(root["kernels"] + (k - 1) * cheap["kernels"]) / k,
                     kernel_ms=(root["kernel_ms"] + (k - 1) * cheap["kernel_ms"]) / k, derived="amortized")
            finish_row(r, N, a.layers, f"shampoo_k{k}", k)
            label_amortized(r, root, cheap)
            rows.append(r)
            print(f"  {r['config']:24s} N={N:5d} {r['ms']:10.3f} ms  (amortized)  {r['tflops']:6.2f} TF/s")
        # eigh as its own roofline point: phase time of eigh in the root step, full-rank stats
        ph = next(p for p in phase_rows if p["config"] == "shampoo_root" and p["dim"] == N)
        f, b = cost_model(N, a.layers)["shampoo/eigh"]
        e_ms = ph.get("shampoo/eigh", float("nan"))
        er = dict(config="eigh", dim=N, k=1, ms=e_ms, flops=f, bytes=b, ai=f / b,
                  tflops=f / (e_ms * 1e-3) / 1e12, gbps=b / (e_ms * 1e-3) / 1e9,
                  share_of_root_step=e_ms / sum(v for kk, v in ph.items() if kk not in ("config", "dim")),
                  derived="phase")
        rows.append(derive(er, ref=root))
        del m, o
        if CUDA:
            torch.cuda.empty_cache()
        write_csv(os.path.join(OUT, "results.csv"), rows)        # save as we go
        write_csv(os.path.join(OUT, "phases.csv"), phase_rows)
        write_csv(os.path.join(OUT, "kernels.csv"), kern_rows)
        time.sleep(2)                                            # let clocks recover between sizes

    if "schedule" not in a.skip:
        print("\n===== schedule check (real precond_every schedule vs formula) =====")
        schedule_check(1024 if 1024 in a.dims else a.dims[0], a.layers, a.batch, 10, OUT)
    if "eigh" not in a.skip:
        print("\n===== eigh: low-rank vs full-rank, cuSOLVER vs MAGMA =====")
        eigh_check(a.dims, a.batch, OUT)
    if "ns" not in a.skip:
        print("\n===== Newton-Schulz numerical accuracy =====")
        ns_accuracy(a.dims, a.batch, OUT)
    if "plots" not in a.skip:
        make_plots(rows, phase_rows, OUT)

    print("\n===== SUMMARY (paste this back) =====")
    cols = ["config", "dim", "ms", "tflops", "gbps", "ai", "pct_of_peak_flops", "pct_of_peak_bw",
            "kernels", "busy_frac", "gemm_kernel_share", "host_syncs", "state_mb", "peak_temp_mb", "sm_mhz", "bound"]
    print(",".join(cols))
    for r in rows:
        print(",".join(f"{r.get(c):.4g}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols))


if __name__ == "__main__" and "ipykernel" not in __import__("sys").modules:
    main()
