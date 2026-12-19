# optimizer-gpu-profiling

**Per-step GPU cost of Adam, Shampoo and Muon on an NVIDIA T4, analyzed as hardware workloads, with a measured hardware-feature experiment.**

Matrix-based optimizers (Shampoo, Muon) replace Adam's elementwise update with dense linear algebra on every weight matrix. This project measures what that costs on a GPU, explains *why* using a roofline model and kernel-level profiling, and tests which hardware features would help each optimizer most.

### Headline findings (T4, 4 layers of N×N, N = 512–4096)

1. **Muon is compute-bound and runs at ~94% of the clock-adjusted FP32 peak at N = 4096**, so FP32 has no software headroom left. Moving its Newton–Schulz matmuls onto **FP16 tensor cores made the step 5.6–6.4× faster for N ≥ 1024** (2604 ms → 430 ms at N = 4096). The FP16 update has cosine similarity ≥ 0.99994 to the FP32 update and the same maximum singular value. It does raise the floor in near-null directions; see *FP16 accuracy*.
2. **Shampoo's cost is dominated by `eigh`, which is latency-bound, not compute- or memory-bound.** The inverse-root eigendecompositions take 83–96% of a preconditioner-refresh step. They run at 0.19–0.96 TFLOP/s equivalent, 4.5–22× above their own DRAM-bandwidth floor, and launch ~145–770 kernels and 1–8 host syncs per call. Tensor cores, the T4's main accelerator, never touch this part.
3. **The crossover in time is far from the crossover in FLOPs.** By FLOP count, Shampoo (8N³ + 22N³/k per layer) matches Muon (30N³) at k = 1. In time it needs k ≥ 13 at N = 512 and k ≥ 3 at N = 4096, because `eigh`'s efficiency grows with N. Against FP16 Muon, Shampoo's *cheap* step alone is already slower for N ≥ 1024, so no refresh interval lets it catch up.
4. **The T4 is power-capped, which explains the 6× speedup.** Under sustained load the board sat at 64–67 W against its 70 W cap, NVML reported *SW power cap* as the throttle reason, the GPU ran at 80–82 °C, and the SM clock fell from 1590 MHz to ~555–700 MHz. Sustained FP32 throughput was ~3.0–3.5 TFLOP/s, about half the 6.28 TFLOP/s best cuBLAS median in [cuda-gemm](https://github.com/rusha-rashq/cuda-gemm). Both are correct: cuda-gemm's benchmark run was much shorter, with clocks mostly at 1155–1335 MHz, while this sweep ran for 25–35 minutes on a GPU that settled at 80–82 °C, where the same 70 W budget buys only ~555–700 MHz. At a fixed power budget, FLOP/s = watts ÷ energy per FLOP. FP32 Muon used **20.9 pJ/FLOP** (66.2 W ÷ 3.17 TFLOP/s) and FP16 tensor-core Muon **3.46 pJ/FLOP** (66.3 W ÷ 19.2 TFLOP/s), a **6.0× ratio, matching the measured 6.05× speedup** (board power, so these are system-level pJ/FLOP).

![step time vs DIM](results/step_time_vs_dim.png)

---

## Setup

| | |
|---|---|
| GPU | Tesla T4 (Turing sm_75, 40 SMs, 2560 FP32 cores, 320 tensor cores, 70 W cap, 4 MB L2, 320 GB/s GDDR6), Google Colab. Measured during the sweep: 64–67 W, 80–82 °C, throttle reason *SW power cap* |
| Software | PyTorch 2.14.1 + CUDA 13.0; `torch.linalg.eigh` default backend (cuSOLVER) |
| Workload | `nn.Sequential` of 4 `Linear(N, N)` layers, N ∈ {512, 1024, 2048, 4096}, batch 256 |
| Optimizers | `torch.optim.Adam` (`foreach` and `fused`); reference **Muon** (heavy-ball momentum + 5-step quintic Newton–Schulz, coefficients 3.4445/−4.7750/2.0315); reference **Shampoo** (L += GGᵀ, R += GᵀG, update L^{-1/4} G R^{-1/4}, inverse roots by `eigh`, refreshed every k ∈ {1, 10, 100} steps) |
| Ceilings used | **Clock-adjusted roofs at each row's measured median SM clock f_SM: FP32 2560 × 2 × f_SM, FP16 tensor cores 40 960 × f_SM** (65 TFLOP/s at 1590 MHz, datasheet). These drive all classifications. Bandwidth: 320 GB/s (datasheet). For reference only, a nominal FP32 roof of 6.3 TFLOP/s (cuda-gemm's best cuBLAS median, 6.28 TFLOP/s at N = 1024) |

Muon variants: `fp32_ref` (as written, separate elementwise kernels), `fp32_fused` (scale-and-add folded into `addmm` alpha/beta), `*_batched` (all 4 layers in one `baddbmm` per Newton–Schulz op), `fp16_*` (GEMMs in FP16 on tensor cores; the norm is taken in FP32 first).

## Method

**Timing.** Only `optimizer.step()` is timed, with CUDA events. Gradients come from a real backward pass on a fresh random batch before every step, outside the timer. After warm-up (which also absorbs lazy state allocation), each configuration runs 5 times (3 when a step takes over 1.5 s). Each run covers at least 250 ms of `step()` time, and the reported number is the **median of the run means** (run-to-run spread is in `results.csv`). A background NVML thread samples the SM clock and power every 50 ms.

**Shampoo's two kinds of step.** A refresh ("root") step and a cheap step are timed separately, then amortized as `(root + (k−1)·cheap)/k`. The formula was checked against the real `precond_every = 10` schedule at N = 1024 over two aligned periods: **27.36 ms predicted vs 27.98 ms measured (−2.2%)**. Taking the median of the real schedule's per-step times gives 10.39 ms, which **under-reports the cost by 63%** because it drops every `eigh` step. (The results table's amortized k = 10 value at N = 1024, 25.2 ms, comes from the main sweep's separately timed root and cheap steps (160.7 and 10.17 ms). The schedule check applies the same formula to the root and cheap steps from its own timing run, giving 27.36 ms. The ~8% gap is run-to-run variation between two timing sessions, not a formula difference.)

**Rank check.** A single gradient's GGᵀ has rank ≤ 256. `eigh` (divide-and-conquer) can deflate near-zero eigenvalues, so profiling it on low-rank statistics could flatter Shampoo. The statistics are therefore seeded with a full-rank SPD matrix to represent steady state. Measured effect: low-rank matrices were only 7–13% faster at N ≥ 1024 (16% *slower* at 512), so the effect is small but real.

**Attribution.** CUDA events around each phase (momentum / Newton–Schulz / update; stats / eigh / recon / precond) attribute time by phase, not by kernel name. Name matching misattributes the GEMMs that cuSOLVER launches internally. `torch.profiler` supplies kernel counts, host syncs and top kernels.

**Classification rule** (`classify()`, applied to every row against the *clock-adjusted* roof):
- The row is memory-side if AI < ridge (= roof ÷ 320 GB/s), else compute-side.
- frac = achieved FLOP/s ÷ min(roof, AI × 320 GB/s).
- frac ≥ 0.5 → **memory-bound** or **compute-bound**.
- Otherwise, ≥ 500 kernels or ≥ 8 host syncs per step → **latency-bound** (many small dependent kernels).
- Otherwise, GPU busy < 60% of the step → **launch-bound**.
- Otherwise → *under-utilized*.
- Amortized Shampoo rows take the label of whichever step type dominates their time.
- `python profile_optimizers.py --reanalyze results` recomputes all derived columns and plots from the saved CSVs without re-measuring anything.

**Cost model (per N×N layer; multiply-add = 2 FLOPs; bytes = compulsory DRAM traffic in FP32, so arithmetic intensity is an upper bound):**

| Optimizer | FLOPs per step | Compulsory bytes | AI (FLOP/B) |
|---|---|---|---|
| Adam fused | ~13 per element | 28 B/elem (read p, g, m, v; write p, m, v) | 0.46 |
| Adam foreach | ~13 per element | 72 B/elem (7 separate kernels, 18 tensor passes) | 0.18 |
| Muon | 5 iterations × 3 GEMMs × 2N³ = **30N³** (+ ~32N² elementwise) | 15 GEMMs × 12N² + elementwise passes | ≈ N/15 (33 → 265) |
| Shampoo, cheap step | stats 2 GEMMs + precondition 2 GEMMs = **8N³** | ≈ 56N² | ≈ N/8.5 |
| Shampoo, refresh | + 2 × (eigh ≈ 9N³ + rebuild 2N³) = **+22N³** | eigh dominated by tridiagonalization's BLAS-2 symv: ≈ (2/3)N³ B per call | ≈ 13 |

So Shampoo costs **8N³ + 22N³/k** FLOPs against Muon's **30N³**. The 9N³ for `eigh` is a convention (symmetric QR with eigenvectors, Golub & Van Loan). Divide-and-conquer can do less, so `eigh` throughput is reported as an *equivalent* TFLOP/s.

## Results

### Step time (ms), median of runs

| Config | N = 512 | 1024 | 2048 | 4096 | log₂ slope (2048→4096) |
|---|---|---|---|---|---|
| Adam foreach | 0.60 | 1.51 | 5.26 | 20.3 | 1.95 |
| Adam fused | 0.33 | 0.73 | 2.27 | 8.51 | **1.91** (≈ N²) |
| Muon FP32 (ref) | 4.95 | 40.8 | 326 | 2604 | **3.00** (≈ N³) |
| Muon FP32 fused | 4.41 | 39.2 | 321 | 2479 | 2.95 |
| Muon FP16 fused (tensor cores) | 4.13 | **6.36** | 57.8 | **431** | 2.90 |
| Muon FP16 fused + batched | **2.09** | 7.98 | **54.4** | 551 | 3.34 |
| Shampoo cheap step | 1.22 | 10.2 | 81.8 | 620 | 2.92 |
| Shampoo root step (k = 1) | 50.2 | 161 | 956 | 6049 | 2.66 |
| Shampoo k = 10 (amortized) | 6.12 | 25.2 | 169 | 1163 | |
| Shampoo k = 100 (amortized) | 1.71 | 11.7 | 90.6 | 674 | |
| one `eigh` call, full-rank | 6.21 | 19.6 | 106 | 647 | **2.61** |

### N = 4096 in detail

| Config | ms | TFLOP/s | GB/s* | AI* | SM MHz | kernels/step | state MB | Classification |
|---|---|---|---|---|---|---|---|---|
| Adam foreach | 20.3 | 0.04 | 238 | 0.18 | 750 | 7† | 512 | memory-bound (74% of 320 GB/s) |
| Adam fused | 8.51 | 0.10 | 221 | 0.46 | 675 | 2† | 512 | memory-bound (69%) |
| Muon FP32 ref | 2604 | 3.17 | 12 | 265 | 660 | 196 | 256 | compute-bound, **94% of clock-adjusted FP32 peak** |
| Muon FP16 fused | 431 | 19.2 | 58 | 329 | 555 | 104 | 256 | compute-bound on tensor cores, **84% of clock-adjusted TC peak** |
| Shampoo cheap | 620 | 3.55 | 7 | 482 | 690 | 24 | 1024 | compute-bound (≈ clock-adjusted peak‡) |
| Shampoo root | 6049 | 1.36 | 63 | 22 | 885 | 6200 | 1024 | **latency-bound** (eigh = 83% of step) |

\* Compulsory traffic, a lower bound on real traffic.
† The profiler returned 8 and 3 device rows, and their summed time was 1.97× the step time (40.1 ms vs 20.3 ms for foreach). That is exactly what one row spanning the whole step adds, namely PyTorch's `Optimizer.step#Adam.step` range annotation, so it is excluded (the script now filters it).
‡ The computed efficiency comes out at 100.4%. That isn't physical: it reflects the 50 ms clock sampling (whose median includes backward-pass time), so treat the per-clock figures as ±~5%.

![roofline](results/roofline.png)

## Roofline analysis

- **Adam: memory-bound at every size.** With AI 0.46 FLOP/B, far left of the ridge (~20 FLOP/B at 6.3 TF/s, ~10 at the sustained clock), the only roof that matters is bandwidth. The fused kernel reaches 221 GB/s (69% of nominal) at N = 4096. Small N is dominated by fixed latency: the log-log slope is 1.14 from 512 to 1024 and only approaches 2 by 2048→4096. Software fusion already gives **2.39×** over `foreach` at N = 4096, because it moves 28 instead of 72 B per element. Measured bytes ratio 2.57× vs time ratio 2.39×.
- **Muon: compute-bound, and power-capped.** AI is 33–265, right of the clock-adjusted FP32 ridge at every size. It reaches 73–94% of that roof for N ≥ 1024 (45% at N = 512). FP32 throughput stays flat at 3.16–3.26 TFLOP/s while the SM clock falls from 1410 to 660 MHz as N grows. Efficiency per clock rises from 45% to 94%, meaning bigger GEMMs use each cycle better while the board runs fewer cycles. This is the signature of a power-limited regime, confirmed by NVML (64–67 W, throttle reason *SW power cap*). In that regime FLOP/s is set by energy per FLOP, which is why a more efficient datapath (tensor cores) helps far more than a faster clock or more bandwidth would. A standalone 10 s cuBLAS GEMM on random data sustained 2.97 TFLOP/s FP32 and 15.9 TFLOP/s FP16, slightly *below* the in-optimizer rates (3.17 / 19.2). Plausible causes, not tested: the microbenchmark ran last on a hot GPU, it synced every iteration, and random full-range inputs toggle more bits, so they draw more power than normalized NS iterates.
- **FP16 Muon changes side with N.** Tensor cores raise the ridge (to ~132 FLOP/B at 1035 MHz), so at N = 1024 FP16 Muon (AI ≈ 82) falls *left* of it. It runs at 77% of the bandwidth roof there, so it is genuinely memory-bound. From N = 2048 on it is compute-bound (71–84% of the clock-adjusted tensor-core roof). Faster math moves the bottleneck to memory at mid sizes.
- **Shampoo cheap step: compute-bound GEMMs.** Same story as Muon FP32 (3.4–3.6 TF/s at ≥ 1024).
- **Shampoo refresh step: below both roofs.** `eigh` has AI ≈ 13 but reaches only 0.2–1.0 TF/s equivalent and 17–74 GB/s, far below both the compute roof and the bandwidth roof. The GPU is never idle (kernel time / wall time = 0.92–1.0), but the kernels it runs have little parallelism: tridiagonalization processes the matrix one column panel at a time, and each panel depends on the previous one. Kernels per call grow ≈ linearly with N (145 → 254 → 471 → 772) and host syncs double with N (1 → 2 → 4 → 8 per call), consistent with a sequential panel loop. Bandwidth is not the limiter: at N = 1024 the 2 MB triangle fits in the T4's 4 MB L2, yet `eigh` takes 19.6 ms, **8.8× its DRAM-bandwidth floor**. The ratio improves with size (22× at 512, 4.5× at 4096). That is why `eigh`'s scaling exponent (1.7 → 2.6) stays below 3: it isn't yet in its asymptotic, throughput-bound regime.

### Crossovers

- **Inside Muon, O(N²) vs O(N³):** folding the elementwise work into the GEMMs halves the kernel count (196 → 96) and saves 11% of step time at N = 512 but only 1.5–5% at N ≥ 1024 (4.1%, 1.5%, 4.8%). The elementwise share shrinks like N²/N³.
- **Shampoo vs Muon:** Shampoo is cheaper whenever `k > (root − cheap) / (Muon − cheap)`:

| N | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| k* vs Muon FP32 (time) | 13.1 | 4.9 | 3.6 | 2.7 |
| k* vs Muon FP32 (FLOPs) | 1 | 1 | 1 | 1 |
| k* vs best Muon FP16 (time) | 56 | never | never | never |

The time crossover shifts toward the FLOP crossover as N grows, because `eigh` gets more efficient with size while Muon's FP32 GEMMs are already at the ceiling.

## Hardware-feature proposals

| Optimizer | Bottleneck | Feature | Benefit | Evidence |
|---|---|---|---|---|
| **Muon** | power-capped FP32 GEMM throughput (94% of clock-adjusted peak, 20.9 pJ/FLOP) | **Tensor cores for the NS GEMMs (FP16)**, 3.46 pJ/FLOP | **6.05× at N = 4096; 5.6–6.4× for N ≥ 1024**; 1.2× (2.4× with batching) at 512 | **Measured** |
| Muon | 2 of 3 NS GEMMs per iteration produce symmetric matrices (XXᵀ, and bA + cA² from symmetric A) | Tensor-core **symmetric-output GEMM (SYRK)** that computes one triangle | 6N³ → 4N³ per iteration, ≤ **1.5×** on top of FP16 (431 → ~290 ms at 4096) | **Estimate** (assumes SYRK runs at GEMM efficiency) |
| **Shampoo** | `eigh`: sequential panel factorization, ~770 kernels and 8 host syncs per call, 4.5× above its bandwidth floor | Support for running the panel loop on-device (persistent kernel with grid-wide sync, no host round trips), so `eigh` approaches its bandwidth floor | ceiling: root step 6049 → 2183 ms (**2.77×**), k = 10 amortized 1163 → 776 ms (**1.50×**); Shampoo would beat FP32 Muon at every k | **Upper-bound estimate** (bandwidth floor, not demonstrated) |
| Shampoo | tensor cores unused by `eigh` | Co-design: replace `eigh` with a GEMM-only iterative inverse root (e.g. coupled Newton) so root computation moves onto tensor cores | not measured here | Proposed next step |
| **Adam** | DRAM bandwidth (69% of nominal) | More bandwidth / lower-precision state (8-bit m, v → 16 instead of 28 B/elem) | ≤ 1.45× at 100% of 320 GB/s; ~1.75× from 8-bit state at the same efficiency | **Estimate** |

**FP16 accuracy (measured, `ns_accuracy.csv`).** Relative to FP32 Newton–Schulz, the FP16 output differs by 1.1–1.4 × 10⁻³ (Frobenius) on Gaussian inputs and 0.6–1.1 × 10⁻² on real low-rank gradients. Cosine similarity is ≥ 0.99994, and the singular-value maximum is unchanged (1.202 / 1.134). For scale, quintic NS deliberately does not reach the exact polar factor UVᵀ: on Gaussian inputs the FP32 output is **0.19–0.22** (relative Frobenius) away from it (N = 512–2048). The FP16 error is therefore **140–200× smaller than an approximation Muon already accepts by design**, and FP16's own distance to UVᵀ matches FP32's to within 10⁻⁵. **FP16 does raise the noise floor in near-null directions (measured).** Real gradients have rank ≤ 256, so most of their singular values are ~0. FP32 NS maps them to a median singular value of 1.1e-5, 3.2e-6, 3.5e-6 and 4.2e-6 (N = 512, 1024, 2048, 4096). FP16 NS lifts that median to 1.0e-2, 5.1e-3, 3.3e-3 and 2.3e-3, a **~540–1600× higher floor** (950×, 1600×, 960×, 540×) in directions that carry no gradient signal. This is consistent with NS's slope at zero (a = 3.44 per iteration, ≈ 480× over five iterations) amplifying FP16 rounding noise. These components are 2–3 orders of magnitude below the ~1 singular values of the signal directions, and summed over the ~N−256 near-null directions they are of the same order as the measured 0.6–1.1% Frobenius error on real gradients. So the floor explains why real gradients show 10× the error of Gaussian inputs. Whether this small injected noise affects convergence is not measured here.

**Kernel batching (measured).** Batching all layers into one `baddbmm` per NS op cut kernels/step from 104 to 45. It helps only where launch latency matters: at N = 512 FP16 Muon is launch-bound (GPU busy only 26% of the step), and batching gives **1.97×**. At N ≥ 1024 it is neutral to harmful (0.78× at 4096). The stacking copies cost memory (peak temporaries 352 → 896 MB), and those runs also happened to see lower clocks (465 vs 555 MHz), so the large-N slowdown is partly thermal drift rather than batching itself. Fusion and batching are small-N optimizations; tensor cores are the large-N one.

## Limitations

- **One GPU, one power/thermal state.** Clocks varied 465–1590 MHz across configurations and fell during the sweep. Wall time is the headline, since it's what a user gets under the cap. Clock-normalized ratios differ: 7.2× in cycles for FP16 vs FP32 Muon at 4096, versus 6.05× in wall time. Colab doesn't allow locking clocks.
- **Bytes are compulsory-traffic lower bounds.** I didn't measure DRAM traffic with Nsight Compute (not available in Colab), so AI is an upper bound and GB/s an under-estimate.
- **`eigh` FLOPs use the 9N³ convention.** "Equivalent TFLOP/s" compares implementations; it doesn't count executed FLOPs.
- **Reference implementations.** Muon uses heavy-ball, not Nesterov, momentum. Shampoo has no grafting, no momentum and no blocking (production Shampoo partitions large matrices into blocks, which changes the N³ scaling), and inverse roots are in FP32. The MAGMA backend switch produced timings within ~1% of cuSOLVER for N ≥ 1024. At N = 512 MAGMA was faster (~5% on full-rank, ~23% on low-rank matrices), so the setting does take effect, but the effect is limited to small matrices. I make no broader backend claim.
- **`busy_frac` and the DRAM roof at small sizes.** For batched FP16 Muon, `busy_frac` (≤ 0.5 at N = 512 and 2048) implies kernel-active rates above the roof at 2048, so it is unreliable for those `baddbmm` rows. At N = 512 the whole FP16 working set (4 × 512² × 2 B = 2 MB) fits in the 4 MB L2, so the DRAM roof under-states the real ceiling there. That is why batched FP16 Muon at 512 classifies as "memory-bound (59%)" against DRAM. Adam's raw `kernels` / `busy_frac` columns include one step-spanning range annotation (see † above).
- **Per-step cost only.** No end-to-end training or convergence comparison. A faster step doesn't mean faster time-to-accuracy.
- **Shampoo amortization** is computed from separately timed root and cheap steps, validated once (N = 1024, k = 10, −2.2% error).

## Reproduce

```bash
pip install torch nvidia-ml-py matplotlib
python profile_optimizers.py --quick      # N = 512, 1024
python profile_optimizers.py              # full sweep, ~25–35 min on a T4
python profile_optimizers.py --reanalyze results   # recompute derived columns + plots from saved CSVs (no GPU)
```
In a notebook, paste the file into a cell and call `main([])` / `main(["--quick"])`. Outputs go to `results/`: `results.csv`, `phases.csv`, `kernels.csv`, `eigh_check.csv`, `ns_accuracy.csv`, `schedule_check.csv`, `env.json` and the plots.

![phase breakdown](results/phase_breakdown.png)
