# trqroo-rs

Pure-`std` Rust engine (`#![forbid(unsafe_code)]`, zero external crate dependencies) for granular HS6/HS10 commercial-policy simulation, Tariff-Rate Quotas (TRQ), Rules of Origin (ROO), Armington + CET + CBAM partial equilibrium, and tariff/FX pass-through incidence econometrics.

Designed as a high-speed, self-contained alternative to World Bank `WITS-SMART`, USITC `COMPAS` / `GSIM`, and GTAP partial-equilibrium trade-policy suites.

## Implemented Capabilities

1. **3-Regime Tariff-Rate Quota (TRQ) MCP Solver (`trqroo_core::trq`)**
   - Exact Mixed Complementarity Problem (MCP) across Regime 1 (under-fill in-quota tariff), Regime 2 (binding quota with endogenous shadow quota rent), and Regime 3 (over-quota tariff).
   - Supports `IsoElastic`, `Linear`, and `SemiLog` import demand alongside perfectly elastic or upward-sloping `IsoElastic` export supply.
   - Rent allocation mechanisms: `LicenseOnDemand` (administrative cost & rent dissipation), `Auctioned` (fiscal capture net of fees), and `HistoricalShare` (exporter/importer rent split & hoarding loss).
   - Coupled multi-bilateral Armington TRQ solver (`solve_multi_trq_mcp`) using homotopy-smoothed Fischer-Burmeister Semismooth Newton for global + bilateral quotas.
   - Censored 3-regime Tobit MLE (`estimate_trq_fill_rate`) for endogenous fill-rate prediction and regime probabilities.

2. **Rules of Origin (ROO) Compliance & Preference Utilization (`trqroo_core::roo`)**
   - Regional Value Content (`BuildDown`, `BuildUp`, `NetCost`, `FocusedValue`), Change in Tariff Classification (`CC`, `CTH`, `CTSH`), `de_minimis_share` exemptions, and `Bilateral`/`Diagonal`/`Full` cumulation.
   - Conconi et al. (2018) minimum-cost input-sourcing distortion optimization (discrete/fractional switching plus optional CES variety substitution attenuation).
   - Endogenous MFN-vs-PTA break-even export thresholds and Preference Utilization Rates (`PUR`) across `Pareto`, `LogNormal`, and `Empirical` shipment distributions.

3. **Multi-Thousand-HS6 Armington + CET + CBAM Partial Equilibrium (`trqroo_core::armington`)**
   - Simultaneous bilateral Armington import demand + Constant Elasticity of Transformation (CET) export supply (with classic GSIM infinite-CET limit and optional domestic competing Armington nest) solved via analytical-Jacobian damped Newton-Raphson.
   - Full border wedge stack: ad-valorem tariffs, specific duties, AD/CVD ad-valorem + specific duties, **CBAM** (Carbon Border Adjustment Mechanism) net of origin carbon prices and free ETS benchmarks, and TRQ shadow-rent wedges.
   - Multi-threaded portfolio execution via `std::thread::scope` (`solve_portfolio_parallel`).
   - Exact WITS-SMART trade creation (`TC`) and trade diversion (`TD`), itemized tariff/AD-CVD/CBAM/TRQ fiscal receipts, and exact Equivalent Variation (`EV`), Compensating Variation (`CV`), and Producer Surplus (`PS`) welfare decomposition.

4. **Tariff & FX Pass-Through Incidence (`trqroo_core::passthrough`)**
   - Multi-way High-Dimensional Fixed Effects (HDFE) absorption via weighted symmetric alternating projections and Householder QR OLS / 2SLS estimation.
   - Joint estimation of border ex-tariff CIF price, landed duty-paid price, physical quantity, and CIF value responses alongside Amiti-Redding-Weinstein (2019) domestic producer price (`psi_own`, `psi_input`, `psi_fx`) regressions.
   - HC1, one-way cluster-robust, and two-way Cameron-Gelbach-Miller (CGM) variance-covariance matrices, plus structural incidence shares and Harberger DWL / terms-of-trade summaries.

## Workspace Layout

- `crates/trqroo-core`: Pure-`std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`).
- `crates/trqroo-cli`: JSON CLI binary `trqroo` (`trq`, `multi-trq`, `fill-rate`, `roo`, `armington`, `passthrough`).
- `benchmarks/`: Deterministic workload generator (`generate_data.py`), NumPy/SciPy parity + timing harness (`run_benchmarks.py`), and measured receipt (`results.json`).
- `scripts/verify.sh`: Local CI verification gate.

## CLI Usage

```bash
cargo build --release --workspace
./target/release/trqroo armington --input sectors.json --output out.json --threads 0
./target/release/trqroo trq --input trq.json
./target/release/trqroo roo --input roo.json
./target/release/trqroo passthrough --input panel.json
```

## Measured Parity & Benchmark Receipt (`Apple M5`, `benchmarks/results.json`)

Measured against independent Python/NumPy + SciPy (`1.18.1`) reference solvers on identical seeded workloads (`250` TRQ cases, coupled multi-bilateral TRQ MCP, `120`-obs 3-regime fill-rate Tobit MLE, `250` ROO products including Conconi CES `sigma = 4.0`, `2,000` HS6 Armington+CET+CBAM markets = `16,000` bilateral flows, `6,000`-row 2-way HDFE OLS + 2SLS IV + 2-way CGM SE + domestic price pass-through panel):

| Workload / Metric | Rust CLI (`trqroo`) | Python / NumPy+SciPy | Speedup / Parity |
|---|---:|---:|---:|
| 2,000-HS6 Armington + CET + CBAM | `80.593 ms` | `1168.458 ms` | **`14.50x` faster** |
| Peak RSS (all CLI workloads) | `95.77 MiB` | `144.22 MiB` | `1.51x` lower |
| TRQ Max KKT Complementarity Residual | `3.229e-11` | — | exact MCP |
| TRQ vs SciPy Max Abs Diff | `1.637e-11` | — | Class A parity |
| Multi-TRQ KKT Residual / vs SciPy Diff | `4.924e-13` | `3.756e-10` | Class A parity |
| Fill-Rate 3-Regime Tobit MLE vs SciPy Diff | — | `2.482e-08` | exact MLE |
| ROO (incl. Conconi CES) vs SciPy Max Abs Diff | `1.887e-15` | — | machine precision |
| Armington+CET Market-Clearing Residual | `1.489e-11` | — | machine precision |
| Armington+CET Total EV Rel Diff (`quad`) | `5.420e-14` | — | machine precision |
| Pass-Through (OLS+2SLS+CGM+Dom) vs NumPy | `1.732e-14` | — | machine precision |
| Pass-Through Landed-vs-CIF Identity Gap | `7.772e-15` | — | exact identity |

Run all local verification gates (idempotent check, preserves committed `benchmarks/results.json`):

```bash
./scripts/verify.sh
```
