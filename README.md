# FSMGDOS / NVDI, GPU Analytic Vector Math, and Operational Metacognition

**Nuclide Research |||**

Freestanding ISO C99, SymPy, and live Intel Iris Xe OpenGL 4.6 / GLSL 4.60 reference suite uniting exact 1991-1998 Atari FSMGDOS/NVDI formulas, modern GPU analytic curve rasterization (Loop-Blinn, Slug, MSDF), and Operational Metacognition / Accessible Volume (`A_tau`, `K_phi`, `K_band`, `Phi_4`, Capped-Tsallis `p*`).

```text
  Atari FSMGDOS/NVDI (1991-1998)        Modern GPU Analytic Vector Math
  ==============================        ===============================
  Q14 (mod 16384), round(o)=floor(o+.5) Loop-Blinn: q=u^2-v, c=k^3-l*m
  Conic->Cubic: f = (4/3)*s/(s+1)       Chain-rule AA: sd = f/||grad f||
  v_bez depth 0..7, 8 KB buffer         Slug: a*t^2 - 2*b*t + c = 0
  16 ROP2 ops, MFDB, 5 NVDI caches      MSDF: median(r,g,b) + fwidth AA
                \                                  /
                 +----------------+---------------+
                                  v
              OPERATIONAL METACOGNITION & ACCESSIBLE VOLUME
              =============================================
              [1] 1-Bit Stencil = A_0.5(c); GPU Area = K_id(c) = int A_tau
              [2] Conservative Raster Edge Band = A_eps(c) - A_{1-eps}(c)
              [3] Adaptive Bezier 8 KB Guard = A_tau + Capped-Tsallis p*
              [4] Cache-1 Preemption & NVDI 5-Cache = Delta A_tau + p*
              [5] Zero-FPU C99 Q14/Q15 + GLSL subgroupBallot = 0-LSB ZoeCard
```

## 1. Symbolic Proofs (`proofs/verify_all_theorems.py`)

All 8 theorems pass symbolically in SymPy `1.14.0` (`evidence/sympy_proof_certificate.json`):

1. **FSMGDOS Conic-to-Cubic Exact Midpoint & Tangency:** `f(s) = 4*s / (3*(s+1))` gives `0` midpoint residual against the rational conic for all `s > 0`, exact endpoint tangency, exact all-`t` match at `s = 1` (`f = 2/3`), and exact quarter-circle constant `kappa = (4/3)*(sqrt(2) - 1) = 0.55228475` at `s = sqrt(2)/2`.
2. **Quarter-Circle Exact Radial Error Bound:** Extremum at `t* = 1/2 +/- sqrt(3)/6` yields max unit-circle radial error `0.00027253`, staying sub-half-pixel up to radius `1834.66 px`.
3. **Q14 Rounding, Word Packing & ROP2 Bijection:** `floor(o + 1/2)` matches `-1.5 -> -1` and `-1.6 -> -2`; `floor((n+1)/2) == ceil(n/2)` and `floor((w+15)/16) == ceil(w/16)` hold on `0..1024`; NVDI `vro_cpyfm` modes `0..15` form a bijection onto all 16 two-input boolean functions.
4. **Loop-Blinn Implicitization & Typo Fix:** Correcting `a3 = b2 . (b1 x b0)` yields `det(C', C'') + 6*I(u, 1) == 0`; `u^2 - v == 0`, `k^3 - l*m == 0` across Serpentine, Loop, Cusp-at-Infinity, and Quadratic classes; `O = diag(-1, -1, 1)` negates orientation; chain-rule partials are exact.
5. **Slug Quadratic Ray-Intersection & Linear Limit:** Shifted quadratic `a*t^2 - 2*b*t + c = 0` matches Bernstein form identically, with exact linear limit `c / (2*b)` as `a -> 0`.
6. **Stencil-Coverage-Lebesgue Identity & Aliasing Envelope Bound:** `int_0^1 A_tau(c) dtau == sum c_i == K_id(c)`, and `|A_0.5(c) - K_id(c)| <= (1/2)*(A_eps - A_{1-eps}) + eps*(N - (A_eps - A_{1-eps}))`.
7. **Bandpass Kernel Fubini Duality:** `int_{lo}^{hi} A_tau(c) dtau == (hi - lo)*A_hi(c) + sum_{lo < c_i <= hi} (c_i - lo)`.
8. **Q14/Q15 Sorted-Knot Fubini & Strict Markov Bound:** Exact `M_2` and `M_4` Fubini identities and strict `tau * A_tau < 1` across `200` quantized Q14 (`16384`) and Q15 (`32768`) simplices.

## 2. Live Intel Iris Xe GPU Hardware Results (`evidence/iris_xe_gpu_benchmark.json`)

Executed directly on physical integrated GPU silicon via headless DRM/GBM + EGL 1.5 (`Mesa Intel(R) Iris(R) Xe Graphics (TGL GT2)`, OpenGL `4.6 (Core Profile) Mesa 26.2.4-1ubuntu1~26.04.1`, GLSL `4.60`, `GL_KHR_shader_subgroup` width `32`, `N = 30` median after `5` warmup runs, zero software rasterizers, `final_gl_error = 0`):

| GPU Pipeline (`gpu/shaders/`) | Baseline | Bandpass / GPU Compute | Speedup | Cull / Parity |
| :--- | :--- | :--- | :--- | :--- |
| **Shader 3 Graphics Early-Z (`1024x1024`, 64 curves)** | `6.9963 ms` (`1,050,624` frag) | `0.3707 ms` (`12,712` frag) | **`18.87x`** | `98.79%` fragment cull, `0.0` px diff (`0 / 1,048,576`) |
| **Shader 3 Compute Indirect (`1024x1024`, 64 curves)** | `10.1989 ms` (`1,048,576` px) | `0.4670 ms` (`8,856` edge px) | **`21.84x`** | `99.16%` pixel cull, `0.0` px diff (`0 / 1,048,576`) |
| **Shader 4 GPU `A_tau`/`K_band`/`M_2` (`65,536` Q15)** | `0.6058 ms` C99 CPU | `0.2955 ms` (`221.8 Melem/s`) | **`2.05x`** | `0-LSB` exact match vs C99 |
| **Shader 4 GPU `A_tau`/`K_band`/`M_2` (`1,048,576` Q15)** | `18.7199 ms` C99 CPU | `0.4785 ms` (`2,191.3 Melem/s`) | **`39.12x`** | `0-LSB` exact match vs C99 |
| **Shader 4 `TinyZoe` Q15 Vector (`[22938, 6554, 2621, 655]`)** | `ZoeCard INS 0x03` | `subgroupBallot` + `bitCount` | Exact | `0-LSB` (`a_lo=3`, `a_hi=1`, `k_band_q15=12453`, `m2_per_term_q15=17588`) |

- **GPU Analytic Accuracy vs. FSMGDOS 1-Bit (`32x20` parabolic arch, exact area `261.3333 px^2`):** FSMGDOS 1-bit (`A_0.5`) area error `4.6667 px` (`1.786%`, RMSE `0.06567`); Slug analytic ray-intersection `0.2903 px` (`0.111%`, RMSE `0.02077`, GPU-vs-CPU max abs diff `1.36e-6`); Loop-Blinn quadratic + `dFdx`/`dFdy` AA `0.0985 px` (`0.038%`, RMSE `0.00657`, GPU-vs-CPU max abs diff `3.47e-6`).
- **512x512 GPU Analytic Accuracy & Loop-Blinn Cubic Quarter Circle:** At `512x512`, Loop-Blinn quadratic and Slug achieve `0.0019%` and `0.0015%` relative area error on the parabolic arch; Loop-Blinn cubic (`k^3 - l*m`) renders the FSMGDOS quarter circle (`kappa`) at `0.0287%` relative area error (`0.0765 ms`).
- **Theorem 6 GPU Audits:** All 4 rendered GPU coverage buffers (`32x20` arch, `512x512` arch, `14x14` `'m'` glyph, `1024x1024` arch) satisfy the exact Theorem 6 bound at `0-LSB` integer parity against C99.

![Live Intel Iris Xe GPU Glyph and Bandpass Comparison](evidence/iris_xe_glyph_comparison.png)

## 3. CPU Bridge & Sovereign GEM VDI 3.1 Integration

- **Adaptive Bezier 8 KB Buffer Guard (`evidence/verification_report.json`):** On a 16-segment contour where global depth `7` overflows the default `8,192 B` GDOS buffer (`8,196 B`), `A_0.025(p) = 10` plus Capped-Tsallis `p*` (`tail_leak_pct = 0.0%`, `kkt_max_residual = 1.11e-16`) packs into `3,620 B` (`11.71%` smaller than global depth `6` at `4,100 B`) with max chord error `0.0025 px` (beating global depth `5` at `0.00352 px` while keeping tight bowls at depth `7` error `0.00022 px`).
- **FSMGDOS Cache-1 Preemption & NVDI 5-Cache Allocation:** Tracking `A_0.05`, `Delta A_tau` (`+5` from Page 1 to Page 3), `Phi_4` (`0.3769 -> 0.1569`), and `84*(w+h)` preempts fatal `Error 11` on Page 4 (`158,760 B > 100,000 B` limit). Capped-Tsallis `p*` allocates all 3 NVDI `272,000 B` workloads while clearing every minimum floor (`8/16/32/8/8 KiB`).
- **Sovereign GEM VDI 3.1 Integration (`LLM-Research-Dashboard`):** All `31` freestanding C99 FSMGDOS, NVDI, and zero-FPU Operational Metacognition kernels are integrated into `native/c99/libgem_vdi.so` with strict freestanding invariants (`nm -u == 0`, `bss == 0`, zero libc/libm imports, UBSan/ASan clean) and `40/40` passing GEM VDI pytest checks (`tests/test_gem_vdi*.py`).

## 4. Scope & Honest Limits

- GPU timings were measured on a single integrated GPU (`Mesa Intel(R) Iris(R) Xe Graphics (TGL GT2)`) under headless EGL 1.5; speedup ratios on discrete GPUs depend on wavefront width, L2 bandwidth, and fragment/compute dispatch overhead.
- Bandpass edge pre-culling gains scale with the fraction of interior and exterior pixels outside the edge band `A_eps - A_{1-eps}`; very small sub-12 px glyphs have higher edge-band density (`13.27%` edge pixels at `14x14` vs. `0.84%` at `1024x1024`).
- Shader 4 compute parity uses fixed-point Q14 (`16384`) and Q15 (`32768`) integer quantization; quantization introduces bounded `<= 1 / scale` per-coordinate rounding error relative to exact real-valued probabilities.

## 5. Build & Verification Commands

```bash
# 1. SymPy 8-theorem symbolic verification
python3 proofs/verify_all_theorems.py

# 2. Freestanding C99 build + UBSan/ASan verification
cd c99
gcc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -fPIC -shared fsmgdos_nvdi_metacog.c -lm -o libfsmgdos_nvdi_metacog.so
gcc -std=c99 -Wall -Wextra -Werror -pedantic -O1 -g -fsanitize=undefined,address fsmgdos_nvdi_metacog.c test_c99_kernels.c -lm -o test_c99_kernels
./test_c99_kernels
cd ..

# 3. Live Intel Iris Xe OpenGL 4.6 / GLSL 4.60 benchmark build & test
make -C gpu
python3 tests/test_iris_xe_gpu.py

# 4. Bridge experiments, full test suite & SHA-384 seal verification
python3 python/metacog_graphics_bridge.py
python3 tests/test_suite.py
sha384sum -c SHA384SUMS.txt
```

## 6. Constitutional Invariants

This repository is computational graphics and operational-metacognition research software: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
