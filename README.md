# trqroo-rs

Rust tools for tariff-rate quotas, origin compliance, bilateral trade simulation and tariff or exchange-rate incidence. The core uses only the standard library. The CLI uses `csv` for quoted, header-based tables and accepts JSON specifications.

## Reproduce a policy screen

```sh
cargo build --release --locked --workspace
./target/release/trqroo screen \
  --input data/oecd_icio_2020_sam_bilateral.csv \
  --quota-share 0.8 --over-duty 0.2 --output /tmp/trqroo-screen.json
```

Each row of the output is a separate experiment. A single foreign supplier faces a quota at 80% of its baseline quantity and a 20 percentage point surcharge above quota. Other suppliers keep their baseline prices. The market includes the destination's own supply. Adding these experiments together would double count responses.

For USA to CHN in AGR, baseline flow is 0.0150881813 trillion USD. With pre-duty unit price normalized to one, the simulated quantity falls to 0.01207054504. The price ratio is 1.11842146, below the over-quota factor of 1.2. The quota binds, gross rent is 0.00142941 trillion USD and customs revenue is unchanged. These are model outputs under the stated assumptions.

## Observed flows

The supplied [2020 OECD ICIO aggregates](data/MANIFEST.md) contain 216 origin–destination–sector records across 36 destination-sector markets. The 180 cross-region records sum to 13.792821981501620 trillion USD, or 8.285% of the recorded 166.488551956372972 trillion USD. Within-region flows account for 152.695729974871352 trillion USD. These are gross flows, so they include intermediate transactions. HMF has the largest cross-region total in this extract.

| Source sector | Cross-region flow, trillion USD |
|---|---:|
| AGR | 0.292649135899999 |
| ENE | 1.481802243200020 |
| HMF | 3.603109698800494 |
| LMF | 3.229434203500090 |
| SRV | 2.618044170100721 |
| TRN | 2.567782530000296 |

All baseline tariff factors equal one. The extract does not identify observed tariffs, quota fill rates, rules of origin or pass-through coefficients. The [manifest](data/MANIFEST.md) records file hashes and the limits of the vintage information.

## Same-host benchmark

[Measured receipt](benchmarks/results.json), 2026-12-31 UTC, Apple M5 Max, arm64, 18 logical CPUs, 36 GiB. Rust 1.98.1 used native code generation, optimization level 3, fat LTO and one codegen unit. Apple Clang 21.0.0 used `-O3 -mcpu=native`. Python 3.12.14 used NumPy 2.6.0 and SciPy 1.18.1. Rscript was absent from PATH.

| Engine | Workers | Median ms | Engine time / Rust time | Max abs vs Rust | Max checksum gap |
|---|---:|---:|---:|---:|---:|
| rust | 8 | 0.190750 | 1.000× | 0 | 0 |
| clang | 8 | 0.256000 | 1.342× | 2.22045e-16 | 0 |
| numpy | 1 | 3.800833 | 19.926× | 2.22045e-16 | 8.67362e-19 |

The workload crosses 180 observed foreign flows with 40 quota shares (32%–110% in two-point steps) and 40 over-quota surcharges (1%–40% in one-point steps). The resulting **288,000 counterfactual rows** comprise 36,000 underfilled, 107,490 binding and 144,510 over-quota cases. There are 1,600 scenarios per observed flow.

Each engine warms up once and executes nine timed calls in process. Input preparation, parsing, startup, serialization and comparison are outside timing. Thread creation and joining are inside. Rust and C use contiguous blocks and reuse binding outcomes on tariff ladders. NumPy evaluates the whole grid with array operations. The speed ratio includes parallelism. Every price ratio, quantity, other-supplier expenditure change, rent, customs revenue change and consumer surplus change is compared. Checksums are six column means. The absolute error limit is `1e-10`.

The timed kernel assumes fixed world prices, substitution elasticity 2 and composite demand elasticity −1. For baseline expenditure share `s` and landed price ratio `r`, relative demand is `1 / (r × (s + (1 − s) × r))`. The positive inverse-demand root is bounded by the two tariff prices. Only this special case is timed. The general partial-equilibrium solver, estimation and file ingestion have different costs.

## Other commands

All rates are fractions. Supply specific duties in currency per physical unit. JSON examples for the supported input structures are available in the [CLI integration coverage](crates/trqroo-cli/tests/cli_tests.rs) and [equation fixtures](benchmarks/generate_data.py).

| Command | Inputs and interpretation |
|---|---|
| `trq` | One specification or a `cases` array. Linear, isoelastic or semi-log demand, fixed or isoelastic supply, licensing costs, auctions or historical shares. Returns quota volumes, rent allocation, receipts and KKT residuals. |
| `multi-trq` | Exporters, bilateral caps and optional global cap. A smoothed Fischer–Burmeister system jointly clears demand, supply and quota rents. |
| `fill-rate` | Censored log fill rates, over-quota indicators, tariff rates and a log demand proxy. Returns fitted fill and regime probabilities. Zero rates are outside the log model. |
| `roo` | Product input costs, origin status, cumulation, CTC and de minimis rules, RVC thresholds, certification cost and shipment distribution. Returns fractional sourcing changes and shipment- and value-weighted use of preferences. |
| `smart` | Each object in `cases` supplies `imports`, `competitors`, `initial`, `preferential`, `demand` and `substitution`. Use world-price import values, a tariff cut and positive elasticity magnitudes. Returns creation and two alternative diversion estimates under [World Bank equations 7, 13 and 14](https://wits.worldbank.org/witsweb/download/docs/explaining_smart_and_gsim.pdf). |
| `armington` | `sectors` with a string `hs6` or `hs10`, exporters, importers and bilateral flows. Use `--threads 0` for available parallelism and `include_sector_details` for flow results. Compound tariffs, AD/CVD, CBAM and exogenous rent wedges enter landed prices. |
| `passthrough` | A JSON panel with optional domestic equations or a border CSV. Returns coefficients, covariance, standard errors, fit, landed-price and accounting identity diagnostics. |

### Pass-through input

```sh
./target/release/trqroo passthrough --input panel.csv --se crv2
./target/release/trqroo armington --input sectors.json --threads 0
```

Use one CSV row per observation with `d_ln_cif_price`, `d_ln_landed_price`, `d_ln_quantity`, `d_ln_value`, `d_ln_tariff` (change in log tariff factor) and `d_ln_fx`. Add `d_ln_tariff_iv` for 2SLS, positive `weights`, `fe_*` columns and `cluster_1` or both cluster columns. Group labels may be strings in CSV. Empty cells, NA, NaN, N/A, null and a single period trigger listwise deletion in selected fields. Use JSON null for missing cells. Dropped counts are reported. Invalid numerics fail. Equilibrated column-pivoted Householder QR reports unidentified designs instead of assigning arbitrary slopes.

`--se auto` selects HC1, one-way CRV1 or two-way CGM. The four border equations also accept `hc0` through `hc3`, one-way `crv1` through `crv3`, `hac:4` for four Bartlett lags in input order, or `wild:999` for 999 seeded Rademacher score draws. The bootstrap groups scores by the first cluster when supplied. Two-way clustering requires `auto`. The optional domestic equation retains its own covariance setting. HC2/3 and CRV2/3 leverage uses the within-transformed design, projected for IV. HAC treats rows as one ordered series. Fixed-effect degrees of freedom above two dimensions are approximate.

## Scope and verification

The general Armington model solves connected suppliers and destinations within each product independently. Its volume and sourcing decomposition uses baseline landed prices. EV and CV coincide under quasi-linear demand. Origin switching is divisible, and the origin-status data cannot distinguish all legal forms of full cumulation. The aggregate book cannot validate HS-level elasticities. No direct WITS, GSIM, COMPAS, R or Stata executable comparison was made.

```sh
./scripts/verify.sh
```

Local checks cover formatting, Clippy, release tests, data reconciliation, benchmark replication, receipt and README consistency, and repository hygiene. Set `TRQROO_PYTHON` to an interpreter with NumPy and SciPy. The verifier prefers the staged scientific environment when present. Use `python3 benchmarks/run_benchmarks.py` with those packages to refresh the receipt. The generated equation fixtures are used only for numerical checks, including the 2,000-sector portfolio, SciPy linear programming for sourcing and observation-space cluster covariance comparisons.
