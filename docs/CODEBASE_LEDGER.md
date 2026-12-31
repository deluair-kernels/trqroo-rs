# Codebase ledger

## 2026-12-30, baseline 20b75fb

Verified by source inspection. The workspace already uses release opt-level 3, fat LTO and one codegen unit. The core forbids unsafe code and has no dependencies. CLI JSON uses a separate parser. The previous timing included subprocesses and JSON, compared different repetition counts and only exercised generated data. Newton backtracking allocated scratch arrays repeatedly. The multi-TRQ Jacobian used central differences. QR lacked column pivoting. HDFE could exhaust its sweep budget silently. The README overstated discrete sourcing and equivalence to external policy suites.

## 2026-12-30 Eastern, v2 local verification

VERIFIED from the staged 2020 CSVs and [manifest](../data/MANIFEST.md). All 216 keys are unique. For all 36 origin-sector combinations the sum over destinations matches the gross-output column within 2e-15 trillion USD. The 180 foreign rows and 36 own-region rows have a normalized tariff factor of one. No observed quota, rate or pass-through history is inferred from this table.

- The CLI uses the csv crate for header matching and quoted labels. Border panels use aligned complete cases across outcomes, regressors, instruments and groups. A manual JSON null and CSV NaN comparison retained the same 299 rows and CIF regression. Duplicate regressors produced a rank 1/2 diagnostic. Column pivoting is undone for both coefficients and covariance bread.
- Multi-TRQ uses analytic demand and Fischer–Burmeister derivatives with reusable buffers. Linear demand at a prohibitive specific duty returned zero trade and zero residual. The censored fill estimator uses a log density and score refinement. Focused RVC and CTC can share a switch. An overlapping-constraint check gave a 0.02 distortion wedge, within 4e-18 of the independent SciPy LP.
- Armington uses row-scaled residuals and a shifted CET index. The CLI preserves HS10 leading zeros, checked with a detailed sector solve. Product markets clear independently. The full solver reports a volume and sourcing decomposition. The separate fixed-world-price SMART tariff-cut calculation follows [World Bank equations 7, 13 and 14](https://wits.worldbank.org/witsweb/download/docs/explaining_smart_and_gsim.pdf).
- The [receipt](../benchmarks/results.json) records nine in-process samples per engine on the same 288,000 scenario rows. Eight scoped Rust workers and eight C workers include scheduling in the timings. NumPy operates on full arrays. Verification compares all six outputs, reconciles fiscal and expenditure identities, and independently checks the general solvers. Generated fixtures remain untimed.
- Local release tests, formatting, Clippy, Ruff, parity, file-size and runner-artifact gates run through `./scripts/verify.sh`. No hosted workflows are used.

### Limits

COULD NOT CONFIRM the original ICIO release edition or aggregation crosswalk. The stress grid is conditional on 180 foreign baseline flows. No external suite binaries were used for validation. Rscript was unavailable. CRV2 and CRV3 use within-design leverage and a single clustering dimension. ROO sourcing is fractional. Full and diagonal cumulation share the same partner eligibility under the current status categories.
