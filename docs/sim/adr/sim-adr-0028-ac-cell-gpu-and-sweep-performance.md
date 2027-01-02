+++
type = "adr"
id = "sim-adr-0028"
domain = "sim"
status = "accepted"
title = "AC-Cell Sweep Acceleration And Optional Native CUDA Backend"
created = "2027-01-02"
design_refs = ["docs/design/unsafe-boundary.html"]
adr_refs = ["sim-adr-0016", "sim-adr-0024", "sim-adr-0027"]
+++

# AC-Cell Sweep Acceleration And Optional Native CUDA Backend

`ac-cell` sweeps spent over 90 % of wall time inside sparse complex-symmetric
`LDLᵀ` factorisations repeated per part set and per adaptive frequency point.
This decision records the algorithmic sweep optimisations, the narrow `unsafe`
FFI boundary for native CUDA acceleration, and the empirical outcomes of each
GPU and vendor-library backend evaluated.

## Decision

1. **Bare-first differential port-basis Schur complement (`src/ac-cell/src/woodbury.rs`)**
   - Factor the bare nodal matrix once per frequency and solve the sparse
     differential port basis `B̃` (which cancels each floating conductor's
     common-mode unknown from `Offsets::with_commons` on all non-base columns),
     preserving milliohm differential copper impedance beside 10⁸ Ω common-mode
     capacitance.
   - Attach each loaded part set (`main`, `bare`, variants) by rebasing `Z̃` onto
     the lowest-impedance active stamped port per floating group and solving the
     diagonally equilibrated Schur complement with one iterative refinement step.
   - Enforce an exact first-order perturbation bound `dZ_out = Uᵀ (dZ̃) U`
     (`U = O − A X`, preserving Kirchhoff cancellation on shared anchor ports)
     against `ERR_TOL = 1e-5`; any frequency tripping the guard falls back to
     direct stamping and refactorisation.

2. **Certified coarse-start rational interpolation (`src/ac-cell/src/resolve.rs`, `sweep.rs`)**
   - Start adaptive sweeps from a stride-2 seed preserving endpoints and every
     `short_key` transition boundary, solve unsettled intervals directly, verify
     every skipped requested frequency and densified shape point against two
     independent 7-point barycentric rational interpolants (`CERT_AGREE = 1e-4`,
     passivity `Re(Z_ii) > 0`, peak cap `6 dB`), and fall back to exact sparse
     solves whenever any curve fails certification.
   - Self-impedance certification normalises against local magnitude (catching
     sharp series-resonance dips), while transfer curves preserve `min_end`
     consistent with `resolve`'s peak-only transfer policy.

3. **Memory accounting, chunked refinement, and rare-case recovery**
   - Replace phantom dense RHS buffers in sweep worker sizing with
     `SymbolicAnalysis::point_solver_bytes`, bounding refinement scratch via
     16-column chunked iterative refinement (`refined_chunked`) for high port
     counts (`p > 16`), raising `REGION_BYTES_PER_VERTEX` (`160 → 320`) in
     `copper.rs`, and capping distant-coupling concurrency in `distant.rs`.
   - Enable `rslab`'s parallel supernodal kernels and broaden nested-dissection
     thresholds (`OrderingMethod::Auto` with ND ensemble) for large fronts, plus
     faster `check::verify` scaling (`fast_norm`).
   - Add rare-case `NumericallyBroken` recovery: retry `LdltSolver` with
     stronger symmetric equilibration (`ScalingStrategy::InfNorm` iterated
     Knight–Ruiz, then `ScalingStrategy::Mc64Symmetric`), and finally fall back
     to threshold-pivoting `LuSolver` (`pivot_threshold = 1.0`,
     `delayed_pivots = true`), always enforcing the exact same `check::verify`
     gate (never loosened). This recovers `pifinder/z-5vp` without loosening
     backward-error limits.

4. **Optional native CUDA `cuDSS` backend behind an isolated FFI crate (`src/gpu-cuda`)**
   - Isolate all `unsafe` FFI in leaf crate `src/gpu-cuda` (`unsafe_code = "deny"`,
     every block carrying `#[allow(unsafe_code, reason = "...")]` and a
     `// SAFETY:` invariant) per `docs/design/unsafe-boundary.html` and
     `dev-std.toml`. All physics, numerics, and worker crates retain
     `unsafe_code = "forbid"`.
   - Load `libcudart` and `libcudss.so.1` dynamically at run time via `dlopen` /
     `dlsym` on Linux (`CUDSS_LIB_PATH` supported, `PRISM_DISABLE_GPU=1` opt-out,
     pure-safe stub on macOS and non-Linux hosts). Zero NVIDIA headers or
     libraries are linked or redistributed with Prism AGPL-3.0 binaries.
   - Run a concurrent GPU uniform-batch work-stealing thread (`src/ac-cell/src/gpu_sweep.rs`)
     alongside CPU `rslab` workers on large boards (`n ≥ 250,000`, `≥ 12`
     frequencies, `≤ 64` differential RHS columns), stopping GPU batch claims
     before the sweep tail (`remaining < 2 × ub`) and falling back to CPU on any
     `check::verify` or accuracy-guard failure.
   - Estimate the GPU worker's memory footprint before allocation (from
     `point_solver_bytes`, caller device/host buffers, and `gpu_free_memory_bytes`)
     and re-check cuDSS's `CUDSS_DATA_MEMORY_ESTIMATES` (peak/permanent device and
     host bytes) immediately after `CUDSS_PHASE_ANALYSIS`, charging the full
     host + device footprint against the engine's memory budget on shared-memory
     devices (`cudaDevAttrIntegrated != 0`, e.g. Jetson) and falling back to CPU
     with a warning when it does not fit.
   - On Blackwell SM 11+ GPUs (1:64 native FP64), opt into `cuDSS 1.0`'s 53-bit
     IEEE-754 Tensor-Core FP64 emulation (`CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT = 53`);
     on SM ≤ 10 (A100/H100/B200), retain native FP64 with Bunch–Kaufman pivoting.

## Rejected Backends (Empirical)

- **Metal FP32 sparse factorisation + CPU FP64 iterative refinement (macOS arm64):**
  Apple Silicon Metal lacks native FP64. Real `ac-cell` matrices have equilibrated
  condition numbers `κ(DAD) ~ 10⁸–10¹⁰`, exceeding FP32 precision (`~1.2e-7`);
  FP32 factors failed to converge under CPU FP64 refinement and failed
  `check::verify`. Rejected.
- **Apple Accelerate `SparseFactor` (`blockSize = 2` real-symmetric complex encoding):**
  Accelerate `Sparse/Solve.h` exposes no native complex-double sparse solver. A
  2×2 real-symmetric block wrapper (`[[r, -i], [-i, -r]]`) passed unit residual
  checks (`5.9e-16`), but benchmarked **7.6× slower** on `bitaxe/z-3v3` (44.0 s vs
  5.78 s, 3.4× RAM) and **4.7× slower** on `haasoscopepro/z-5v` (11.1 s/freq vs
  2.38 s/freq) because `rslab` exploits sparse elimination-tree reach in
  `port_matrix` while Accelerate solves dense `2n × p` systems with 2× factor
  storage. Removed cleanly; macOS arm64 uses the pure-Rust `rslab` CPU path.
- **`cuDSS` `CUDSS_CONFIG_DOWNCAST_FACTORS` (FP32 off-diagonal factor storage):**
  Passed `check::verify` on `haasoscopepro/z-5v`, but ran ~9 % slower (12.48 s vs
  11.47 s per 4-matrix batch) because factorisation remains FP64 while solves
  require extra iterative refinement steps. Left disabled by default.

## Consequences

- Builds cleanly without any GPU SDK on macOS arm64, Linux arm64, and Linux x64.
- Accuracy matches `v0.5.1` within `0.01 dB` across 1 kHz–1 GHz on verified
  boards, with `0.000003–0.00013 dB` agreement between CUDA `cuDSS` and CPU
  `rslab`.
- On embedded/consumer 1:64 FP64 GPUs with shared memory bandwidth (Jetson Thor
  Blackwell 20 SMs, 273 GB/s shared LPDDR5X), `cuDSS` adds ~4–13 % on top of the
  optimised 14-core CPU on large rails (`haasoscopepro`, `amiga-2000-eatx`),
  while automatically scaling to claim most of the sweep on discrete high-FP64
  HBM GPUs (A100/H100/B200) or high-bandwidth Blackwell workstations.
