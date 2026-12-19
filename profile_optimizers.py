"""
profile_optimizers.py — per-step GPU cost of Adam vs. Shampoo vs. Muon.

Run in Colab with a GPU runtime:
    !python profile_optimizers.py

What it measures for each optimizer, on a stack of square Linear layers:
  * time of optimizer.step() alone (CUDA events), separate from forward/backward
  * extra GPU memory held as optimizer state
  * kernel breakdown from torch.profiler, including the share of step time
    spent in matmul (GEMM) kernels

Muon and Shampoo below are short reference versions written for clarity, not
speed. If your research code already has implementations you trust, swap them in.

YOUR PART (marked TODO): analytical FLOPs per step, and the write-up of which
hardware feature would help each optimizer most.
"""

import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

DIM, LAYERS, BATCH = 2048, 4, 256   # try DIM in {512, 1024, 2048, 4096}
WARMUP, ITERS = 5, 20


# --------------------------------------------------------------------------
# Muon: momentum, then orthogonalize each 2-D update with a Newton–Schulz
# iteration (quintic coefficients from Keller Jordan's reference version).
# --------------------------------------------------------------------------
def newton_schulz(G, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                if p.ndim == 2:
                    update = newton_schulz(buf, g["ns_steps"])
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(update, alpha=-g["lr"] * scale)
                else:                       # biases: plain momentum SGD
                    p.add_(buf, alpha=-g["lr"])


# --------------------------------------------------------------------------
# Shampoo: left/right preconditioners L += G G^T, R += G^T G;
# update = L^{-1/4} G R^{-1/4}, with inverse roots via eigendecomposition
# recomputed every `precond_every` steps (this is the expensive part).
# --------------------------------------------------------------------------
def inv_root(M, p, eps=1e-6):
    vals, vecs = torch.linalg.eigh(M + eps * torch.eye(M.size(0), device=M.device))
    return vecs @ torch.diag(vals.clamp_min(eps) ** (-1.0 / p)) @ vecs.T


class Shampoo(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, precond_every=1):
        super().__init__(params, dict(lr=lr, precond_every=precond_every))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                G, st = p.grad, self.state[p]
                if p.ndim != 2:
                    p.add_(G, alpha=-g["lr"])
                    continue
                if not st:
                    st["t"] = 0
                    st["L"] = torch.zeros(G.size(0), G.size(0), device=G.device)
                    st["R"] = torch.zeros(G.size(1), G.size(1), device=G.device)
                st["L"].add_(G @ G.T)
                st["R"].add_(G.T @ G)
                if st["t"] % g["precond_every"] == 0:
                    st["Linv"] = inv_root(st["L"], 4)
                    st["Rinv"] = inv_root(st["R"], 4)
                st["t"] += 1
                p.add_(st["Linv"] @ G @ st["Rinv"], alpha=-g["lr"])


# --------------------------------------------------------------------------
# Benchmark harness
# --------------------------------------------------------------------------
def make_model():
    return nn.Sequential(*[nn.Linear(DIM, DIM) for _ in range(LAYERS)]).to(device)


def one_backward(model, x):
    model.zero_grad(set_to_none=False)
    model(x).pow(2).mean().backward()


def time_steps(opt, model, x):
    """Average ms of opt.step() alone, gradients already computed."""
    for _ in range(WARMUP):
        one_backward(model, x)
        opt.step()
    if device != "cuda":
        return float("nan")
    total = 0.0
    for _ in range(ITERS):
        one_backward(model, x)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); opt.step(); e.record()
        torch.cuda.synchronize()
        total += s.elapsed_time(e)
    return total / ITERS


def matmul_share(opt, model, x):
    """Fraction of optimizer-step CUDA time spent in GEMM kernels, plus top kernels."""
    one_backward(model, x)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    with profile(activities=acts) as prof:
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
    events = prof.key_averages()
    attr = "device_time_total" if hasattr(events[0], "device_time_total") else "cuda_time_total"
    kernel_time = lambda ev: getattr(ev, attr, 0) or 0
    total = sum(kernel_time(ev) for ev in events if ev.device_type.name == "CUDA")
    gemm = sum(kernel_time(ev) for ev in events
               if ev.device_type.name == "CUDA" and any(k in ev.key.lower() for k in ("gemm", "sgemm", "cutlass", "ampere", "turing")))
    print(events.table(sort_by=attr, row_limit=8))
    return gemm / total if total else float("nan")


def flops_per_step(name):
    """TODO: analytical FLOPs for one optimizer step over all LAYERS weight matrices (DIM x DIM).
    Hints:
      * Adam: a handful of elementwise ops per parameter (~10-15 FLOPs/param).
      * Muon: per matrix, 5 Newton–Schulz iterations, each with three DIM x DIM matmuls
        (a matmul of (m x k) by (k x n) costs 2*m*k*n FLOPs).
      * Shampoo: two Gram matrices (G G^T, G^T G), two eigendecompositions (~O(DIM^3) each,
        constant around 9-10 for eigh), and the two-sided preconditioning matmuls.
    Then divide FLOPs by measured time to get achieved TFLOP/s, and compare with your GPU's peak.
    """
    return None


if __name__ == "__main__":
    print(f"device={device}  DIM={DIM}  LAYERS={LAYERS}  BATCH={BATCH}")
    x = torch.randn(BATCH, DIM, device=device)
    configs = {
        "Adam":    lambda ps: torch.optim.Adam(ps, lr=1e-3),
        "Muon":    lambda ps: Muon(ps),
        "Shampoo": lambda ps: Shampoo(ps, precond_every=1),
    }
    results = []
    for name, make_opt in configs.items():
        model = make_model()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        opt = make_opt(model.parameters())
        ms = time_steps(opt, model, x)
        state_mb = ((torch.cuda.memory_allocated() - base) / 2**20) if device == "cuda" else float("nan")
        print(f"\n===== {name} =====")
        share = matmul_share(opt, model, x)
        results.append((name, ms, state_mb, share, flops_per_step(name)))
        del model, opt
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{'optimizer':10s} {'step ms':>10s} {'state+grads MB':>15s} {'GEMM share':>11s} {'FLOPs':>10s}")
    for name, ms, mb, share, fl in results:
        print(f"{name:10s} {ms:10.2f} {mb:15.1f} {share:11.1%} {str(fl):>10s}")
