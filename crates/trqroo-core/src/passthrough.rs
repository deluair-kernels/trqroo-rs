//! Tariff and FX pass-through incidence estimation via multi-way High-Dimensional Fixed Effects
//! (HDFE) panel regression, 2SLS instrumental variables, cluster-robust / two-way CGM variance
//! estimation, and structural incidence mapping (Amiti-Redding-Weinstein 2019; Fajgelbaum et al. 2020).

use crate::inference::{covariance, Inference};
use crate::linalg::solve_wls_qr;
use crate::TrqrooError;
use std::collections::HashMap;

/// Input import-trade panel for tariff and exchange-rate pass-through estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct PassthroughPanel {
    /// Log change in border (ex-tariff CIF) unit value `Delta ln p*_{ijt}`.
    pub d_ln_cif_price: Vec<f64>,
    /// Log change in landed (tariff-inclusive) unit value `Delta ln p_{ijt}`.
    pub d_ln_landed_price: Vec<f64>,
    /// Log change in import physical quantity `Delta ln q_{ijt}`.
    pub d_ln_quantity: Vec<f64>,
    /// Log change in import CIF value `Delta ln v_{ijt}`.
    pub d_ln_value: Vec<f64>,
    /// Log change in gross tariff factor `Delta ln(1 + tau_{ijt})`.
    pub d_ln_tariff: Vec<f64>,
    /// Log change in bilateral exchange rate `Delta ln e_{ijt}` (domestic currency per foreign unit).
    pub d_ln_fx: Vec<f64>,
    /// Optional instrumental variable for `d_ln_tariff` (enables 2SLS estimation when `Some`).
    pub d_ln_tariff_iv: Option<Vec<f64>>,
    /// Zero or more high-dimensional fixed-effect grouping vectors (each of length `N`).
    pub fe_groups: Vec<Vec<usize>>,
    /// Optional primary cluster IDs of length `N` (`None` uses HC1 heteroskedasticity-robust SEs).
    pub cluster_1: Option<Vec<usize>>,
    /// Optional secondary cluster IDs of length `N` (enables two-way Cameron-Gelbach-Miller VCV).
    pub cluster_2: Option<Vec<usize>>,
    /// Optional non-negative observation weights of length `N` (e.g. lagged import values).
    pub weights: Option<Vec<f64>>,
}

/// Optional domestic producer price panel for Amiti-Redding-Weinstein (2019) output-vs-input tariff channels.
#[derive(Debug, Clone, PartialEq)]
pub struct DomesticPricePanel {
    /// Log change in domestic producer price index `Delta ln p^{dom}_{gt}`.
    pub d_ln_domestic_price: Vec<f64>,
    /// Log change in final-goods output tariff `Delta ln(1 + tau^{final}_{gt})`.
    pub d_ln_final_tariff: Vec<f64>,
    /// Log change in intermediate-input tariff `Delta ln(1 + tau^{input}_{gt})`.
    pub d_ln_input_tariff: Vec<f64>,
    /// Log change in effective exchange rate `Delta ln e_{gt}`.
    pub d_ln_fx: Vec<f64>,
    /// Fixed-effect grouping vectors (each of length `M`).
    pub fe_groups: Vec<Vec<usize>>,
    /// Optional cluster IDs of length `M`.
    pub cluster_1: Option<Vec<usize>>,
    /// Optional observation weights of length `M`.
    pub weights: Option<Vec<f64>>,
}

/// Single HDFE/2SLS regression summary with coefficients and robust standard errors.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionResult {
    /// Estimated coefficients aligned with the regressor columns.
    pub coefficients: Vec<f64>,
    /// Robust / clustered standard errors aligned with `coefficients`.
    pub std_errors: Vec<f64>,
    /// Full `k x k` variance-covariance matrix (row-major).
    pub vcov: Vec<f64>,
    /// Number of observations `N`.
    pub n_obs: usize,
    /// Estimated absorbed fixed-effects degrees of freedom.
    pub df_fe: usize,
    /// Within R-squared after absorbing fixed effects.
    pub within_r2: f64,
    /// Root mean squared residual.
    pub rmse: f64,
}

/// Complete domestic producer price pass-through result (Amiti-Redding-Weinstein 2019).
#[derive(Debug, Clone, PartialEq)]
pub struct DomesticPassthroughResult {
    /// Underlying HDFE regression on `[d_ln_final_tariff, d_ln_input_tariff, d_ln_fx]`.
    pub regression: RegressionResult,
    /// Response to own/output tariff protection (`psi_own`).
    pub psi_own_tariff: f64,
    /// Response to intermediate-input tariff cost shock (`psi_input`).
    pub psi_input_tariff: f64,
    /// Domestic producer price response to exchange rate (`psi_fx`).
    pub psi_fx: f64,
}

/// Full tariff and FX pass-through econometric & structural incidence result.
#[derive(Debug, Clone, PartialEq)]
pub struct PassthroughAnalysis {
    /// Border (ex-tariff CIF) unit value pass-through regression.
    pub cif_price_reg: RegressionResult,
    /// Landed (tariff-inclusive) unit value pass-through regression.
    pub landed_price_reg: RegressionResult,
    /// Import physical quantity regression.
    pub quantity_reg: RegressionResult,
    /// Import CIF value regression.
    pub value_reg: RegressionResult,
    /// Optional domestic producer price pass-through regression.
    pub domestic_price_result: Option<DomesticPassthroughResult>,
    /// Exporter border price response to tariff `beta^*_tau` (`0` = complete pass-through, `< 0` = absorption).
    pub beta_cif_tariff: f64,
    /// Landed consumer/importer price response to tariff `beta_tau = 1 + beta^*_tau`.
    pub beta_landed_tariff: f64,
    /// Border price exchange-rate pass-through `beta^*_fx`.
    pub beta_cif_fx: f64,
    /// Landed price exchange-rate pass-through `beta_fx`.
    pub beta_landed_fx: f64,
    /// Import quantity elasticity with respect to tariff `eta_q`.
    pub eta_quantity_tariff: f64,
    /// Import CIF value elasticity with respect to tariff `eta_v`.
    pub eta_value_tariff: f64,
    /// Consistency check `|beta_landed_tariff - (1 + beta_cif_tariff)|`.
    pub identity_gap_landed_vs_cif: f64,
    /// Consistency check `|eta_value_tariff - (eta_quantity_tariff + beta_cif_tariff)|`.
    pub identity_gap_value_vs_qty: f64,
    /// Domestic importer/consumer tariff incidence share (`1 + beta^*_tau`).
    pub importer_incidence_share: f64,
    /// Foreign exporter tariff absorption share (`-beta^*_tau`).
    pub exporter_incidence_share: f64,
    /// Implied structural elasticity ratio `eta_supply / sigma_import` (`f64::INFINITY` if `beta^*_tau >= 0`).
    pub implied_supply_demand_ratio: f64,
    /// Mean Harberger deadweight loss ratio `0.5 * (-eta_q) * mean(d_tau^2)`.
    pub harberger_dwl_share: f64,
    /// Mean terms-of-trade gain share `(-beta^*_tau) * mean(d_tau)`.
    pub terms_of_trade_gain_share: f64,
    /// Whether 2SLS IV was used instead of OLS.
    pub used_iv: bool,
}

pub(crate) fn remap_groups(raw: &[usize]) -> (Vec<usize>, usize) {
    let mut map: HashMap<usize, usize> = HashMap::new();
    let mut dense = Vec::with_capacity(raw.len());
    for &g in raw {
        let next_id = map.len();
        let id = *map.entry(g).or_insert(next_id);
        dense.push(id);
    }
    (dense, map.len())
}

fn count_bipartite_components(g0: &[usize], n0: usize, g1: &[usize], n1: usize) -> usize {
    let total = n0 + n1;
    let mut parent: Vec<usize> = (0..total).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for (&a, &b) in g0.iter().zip(g1.iter()) {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, n0 + b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    let mut roots = vec![false; total];
    let mut comps = 0usize;
    for i in 0..total {
        let r = find(&mut parent, i);
        if !roots[r] {
            roots[r] = true;
            comps += 1;
        }
    }
    comps
}

/// Absorb multi-way fixed effects via weighted symmetric alternating projections.
///
/// Returns `(demeaned_columns, absorbed_df)`.
pub fn demean_hdfe(
    cols: &[Vec<f64>],
    fe_groups: &[Vec<usize>],
    weights: Option<&[f64]>,
) -> Result<(Vec<Vec<f64>>, usize), TrqrooError> {
    if cols.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let n = cols[0].len();
    for (idx, c) in cols.iter().enumerate() {
        if c.len() != n {
            return Err(TrqrooError::InvalidInput(format!(
                "column {idx} length {} != {n}",
                c.len()
            )));
        }
        for &v in c {
            if !v.is_finite() {
                return Err(TrqrooError::InvalidInput(format!(
                    "non-finite value in column {idx}"
                )));
            }
        }
    }
    for (d, g) in fe_groups.iter().enumerate() {
        if g.len() != n {
            return Err(TrqrooError::InvalidInput(format!(
                "FE dimension {d} length {} != {n}",
                g.len()
            )));
        }
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(TrqrooError::InvalidInput(format!(
                "weights length {} != {n}",
                w.len()
            )));
        }
        for &wi in w {
            if !wi.is_finite() || wi <= 0.0 {
                return Err(TrqrooError::InvalidInput(
                    "weights must be finite and positive".to_string(),
                ));
            }
        }
    }

    let mut out: Vec<Vec<f64>> = cols.to_vec();
    if fe_groups.is_empty() {
        return Ok((out, 0));
    }

    let mut dense_dims = Vec::with_capacity(fe_groups.len());
    let mut counts = Vec::with_capacity(fe_groups.len());
    for g in fe_groups {
        let (d, cnt) = remap_groups(g);
        dense_dims.push(d);
        counts.push(cnt);
    }

    // Absorbed degrees of freedom
    let df_fe = if dense_dims.len() == 1 {
        counts[0]
    } else {
        let comps =
            count_bipartite_components(&dense_dims[0], counts[0], &dense_dims[1], counts[1]);
        let mut df = counts[0] + counts[1] - comps;
        for &c in &counts[2..] {
            df += c.saturating_sub(1);
        }
        df
    };

    // Fast path for 1-way FE
    let max_g = counts.iter().copied().max().unwrap_or(0);
    let mut sum_w = vec![0.0; max_g];
    let mut sum_v = vec![0.0; max_g * out.len()];

    let k_cols = out.len();
    let max_sweeps = if dense_dims.len() == 1 { 1 } else { 800 };

    for _sweep in 0..max_sweeps {
        let mut max_delta = 0.0_f64;

        // Forward pass through dimensions 0..D, then backward if D > 1 (symmetric Halperin)
        let num_dims = dense_dims.len();
        let order_len = if num_dims == 1 { 1 } else { 2 * num_dims - 1 };
        for step in 0..order_len {
            let d = if step < num_dims {
                step
            } else {
                2 * num_dims - 2 - step
            };
            let g_cnt = counts[d];
            let g_ids = &dense_dims[d];

            sum_w[..g_cnt].fill(0.0);
            sum_v[..g_cnt * k_cols].fill(0.0);

            match weights {
                Some(w) => {
                    for i in 0..n {
                        let gid = g_ids[i];
                        let wi = w[i];
                        sum_w[gid] += wi;
                        let base = gid * k_cols;
                        for c in 0..k_cols {
                            sum_v[base + c] += wi * out[c][i];
                        }
                    }
                }
                None => {
                    for i in 0..n {
                        let gid = g_ids[i];
                        sum_w[gid] += 1.0;
                        let base = gid * k_cols;
                        for c in 0..k_cols {
                            sum_v[base + c] += out[c][i];
                        }
                    }
                }
            }

            for i in 0..n {
                let gid = g_ids[i];
                let sw = sum_w[gid];
                if sw > 0.0 {
                    let base = gid * k_cols;
                    for c in 0..k_cols {
                        let mean = sum_v[base + c] / sw;
                        out[c][i] -= mean;
                        max_delta = max_delta.max(mean.abs());
                    }
                }
            }
        }

        if max_delta < 1e-12 || max_sweeps == 1 {
            break;
        }
        if _sweep + 1 == max_sweeps {
            return Err(TrqrooError::ConvergenceFailure {
                solver: "weighted HDFE",
                iterations: max_sweeps,
                residual: max_delta,
            });
        }
    }

    Ok((out, df_fe))
}

fn compute_cluster_meat(
    x_cols: &[Vec<f64>],
    residuals: &[f64],
    weights: Option<&[f64]>,
    cluster_ids: &[usize],
) -> (Vec<f64>, usize) {
    let k = x_cols.len();
    let n = residuals.len();
    let (dense, g_cnt) = remap_groups(cluster_ids);
    let mut scores = vec![0.0; g_cnt * k];
    for i in 0..n {
        let g = dense[i];
        let wi = weights.map_or(1.0, |w| w[i]);
        let wu = wi * residuals[i];
        let base = g * k;
        for j in 0..k {
            scores[base + j] += x_cols[j][i] * wu;
        }
    }
    let mut meat = vec![0.0; k * k];
    for g in 0..g_cnt {
        let base = g * k;
        for a in 0..k {
            let sa = scores[base + a];
            for b in 0..k {
                meat[a * k + b] += sa * scores[base + b];
            }
        }
    }
    (meat, g_cnt)
}

fn compute_vcov(
    x_eval_cols: &[Vec<f64>], // X_hat for 2SLS, X for OLS
    residuals: &[f64],
    xtx_inv: &[f64],
    weights: Option<&[f64]>,
    cluster_1: Option<&[usize]>,
    cluster_2: Option<&[usize]>,
    df_fe: usize,
) -> Result<(Vec<f64>, Vec<f64>), TrqrooError> {
    let k = x_eval_cols.len();
    let n = residuals.len();
    if n <= k + df_fe || (cluster_2.is_some() && cluster_1.is_none()) {
        return Err(TrqrooError::InvalidInput(
            "no residual degrees of freedom or missing cluster_1".into(),
        ));
    }
    let dof = n - k - df_fe;

    let meat_scaled = match (cluster_1, cluster_2) {
        (Some(c1), Some(c2)) => {
            if c1.len() != n || c2.len() != n {
                return Err(TrqrooError::InvalidInput(
                    "cluster vector length mismatch".to_string(),
                ));
            }
            let (m1, g1) = compute_cluster_meat(x_eval_cols, residuals, weights, c1);
            let (m2, g2) = compute_cluster_meat(x_eval_cols, residuals, weights, c2);
            if g1 < 2 || g2 < 2 {
                return Err(TrqrooError::InvalidInput(
                    "need two groups per clustering dimension".into(),
                ));
            }
            // Intersection cluster IDs
            let mut inter_map: HashMap<(usize, usize), usize> = HashMap::new();
            let mut c12 = Vec::with_capacity(n);
            for i in 0..n {
                let next_id = inter_map.len();
                let id = *inter_map.entry((c1[i], c2[i])).or_insert(next_id);
                c12.push(id);
            }
            let (m12, g12) = compute_cluster_meat(x_eval_cols, residuals, weights, &c12);

            let dof_adj = ((n.saturating_sub(1)) as f64) / (dof as f64);
            let correction = |g: usize| g as f64 / (g - 1) as f64 * dof_adj;
            let (s1, s2, s12) = (correction(g1), correction(g2), correction(g12));
            let mut m = vec![0.0; k * k];
            for idx in 0..(k * k) {
                m[idx] = s1 * m1[idx] + s2 * m2[idx] - s12 * m12[idx];
            }
            m
        }
        (Some(c1), None) => {
            if c1.len() != n {
                return Err(TrqrooError::InvalidInput(
                    "cluster_1 vector length mismatch".to_string(),
                ));
            }
            let (mut m1, g1) = compute_cluster_meat(x_eval_cols, residuals, weights, c1);
            if g1 < 2 {
                return Err(TrqrooError::InvalidInput(
                    "need at least two clusters".into(),
                ));
            }
            let scale = (g1 as f64 / (g1 - 1) as f64) * ((n - 1) as f64 / dof as f64);
            for v in &mut m1 {
                *v *= scale;
            }
            m1
        }
        _ => {
            // HC1 heteroskedasticity-robust meat
            let mut m = vec![0.0; k * k];
            let scale = (n as f64) / (dof as f64);
            for i in 0..n {
                let wi = weights.map_or(1.0, |w| w[i]);
                let wu2 = (wi * residuals[i]) * (wi * residuals[i]) * scale;
                for a in 0..k {
                    for b in 0..k {
                        m[a * k + b] += x_eval_cols[a][i] * x_eval_cols[b][i] * wu2;
                    }
                }
            }
            m
        }
    };

    // Sandwich: V = Bread * Meat * Bread
    let mut temp = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0;
            for l in 0..k {
                s += xtx_inv[i * k + l] * meat_scaled[l * k + j];
            }
            temp[i * k + j] = s;
        }
    }
    let mut vcov = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0;
            for l in 0..k {
                s += temp[i * k + l] * xtx_inv[l * k + j];
            }
            vcov[i * k + j] = s;
        }
    }

    let mut se = Vec::with_capacity(k);
    for i in 0..k {
        se.push(vcov[i * k + i].max(0.0).sqrt());
    }
    Ok((vcov, se))
}

/// Run a single HDFE OLS or 2SLS regression on already-aligned vectors.
pub fn run_hdfe_regression(
    y: &[f64],
    x_cols: &[Vec<f64>],
    z_cols: Option<&[Vec<f64>]>,
    fe_groups: &[Vec<usize>],
    cluster_1: Option<&[usize]>,
    cluster_2: Option<&[usize]>,
    weights: Option<&[f64]>,
) -> Result<RegressionResult, TrqrooError> {
    let n = y.len();
    let k = x_cols.len();
    if n == 0 || k == 0 {
        return Err(TrqrooError::InvalidInput(
            "run_hdfe_regression requires non-empty y and x_cols".to_string(),
        ));
    }

    let mut all_cols = Vec::with_capacity(1 + k + z_cols.map_or(0, |z| z.len()));
    all_cols.push(y.to_vec());
    for xc in x_cols {
        all_cols.push(xc.clone());
    }
    if let Some(zc) = z_cols {
        if zc.len() < k {
            return Err(TrqrooError::InvalidInput(
                "2SLS requires at least as many instruments as regressors".to_string(),
            ));
        }
        for z in zc {
            all_cols.push(z.clone());
        }
    }

    let (demeaned, df_fe) = demean_hdfe(&all_cols, fe_groups, weights)?;
    let y_dm = &demeaned[0];
    let x_dm = &demeaned[1..(1 + k)];

    let (beta, residuals, x_eval, xtx_inv) = if let Some(zc) = z_cols {
        let z_dm = &demeaned[(1 + k)..(1 + k + zc.len())];
        // Stage 1: project each X column onto Z
        let mut x_hat = Vec::with_capacity(k);
        for x_col in x_dm {
            let (gamma, _, _) = solve_wls_qr(z_dm, x_col, weights)?;
            let mut xh = vec![0.0; n];
            for i in 0..n {
                let mut val = 0.0;
                for (m, zcol) in z_dm.iter().enumerate() {
                    val += zcol[i] * gamma[m];
                }
                xh[i] = val;
            }
            x_hat.push(xh);
        }
        let (beta, _, xhat_inv) = solve_wls_qr(&x_hat, y_dm, weights)?;
        // Structural residuals use original demeaned X (not X_hat)
        let mut res = Vec::with_capacity(n);
        for (i, &yi) in y_dm.iter().enumerate() {
            let mut yhat = 0.0;
            for j in 0..k {
                yhat += x_dm[j][i] * beta[j];
            }
            res.push(yi - yhat);
        }
        (beta, res, x_hat, xhat_inv)
    } else {
        let (beta, res, xtx_inv) = solve_wls_qr(x_dm, y_dm, weights)?;
        (beta, res, x_dm.to_vec(), xtx_inv)
    };

    let (vcov, std_errors) = compute_vcov(
        &x_eval, &residuals, &xtx_inv, weights, cluster_1, cluster_2, df_fe,
    )?;

    // Weighted within R^2 and RMSE
    let mut tss = 0.0;
    let mut rss = 0.0;
    let mut sum_w = 0.0;
    for i in 0..n {
        let wi = weights.map_or(1.0, |w| w[i]);
        sum_w += wi;
        tss += wi * y_dm[i] * y_dm[i];
        rss += wi * residuals[i] * residuals[i];
    }
    let within_r2 = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };
    let rmse = if sum_w > 0.0 {
        (rss / sum_w).sqrt()
    } else {
        0.0
    };

    Ok(RegressionResult {
        coefficients: beta,
        std_errors,
        vcov,
        n_obs: n,
        df_fe,
        within_r2,
        rmse,
    })
}

/// Estimate full Amiti-Redding-Weinstein (2019) / Fajgelbaum et al. (2020) tariff & FX
/// pass-through regressions and structural incidence decomposition.
pub fn estimate_passthrough(
    panel: &PassthroughPanel,
    domestic: Option<&DomesticPricePanel>,
) -> Result<PassthroughAnalysis, TrqrooError> {
    estimate_with_inference(panel, domestic, Inference::Auto)
}

/// Select inference for the four border equations. The optional domestic
/// equation retains its own clustering specification.
pub fn estimate_with_inference(
    panel: &PassthroughPanel,
    domestic: Option<&DomesticPricePanel>,
    method: Inference,
) -> Result<PassthroughAnalysis, TrqrooError> {
    let n = panel.d_ln_cif_price.len();
    if n < 4 {
        return Err(TrqrooError::InvalidInput(
            "PassthroughPanel requires at least 4 observations".to_string(),
        ));
    }
    if panel.d_ln_landed_price.len() != n
        || panel.d_ln_quantity.len() != n
        || panel.d_ln_value.len() != n
        || panel.d_ln_tariff.len() != n
        || panel.d_ln_fx.len() != n
    {
        return Err(TrqrooError::InvalidInput(
            "all PassthroughPanel vectors must have identical length".to_string(),
        ));
    }

    let c1 = panel.cluster_1.as_deref();
    let c2 = panel.cluster_2.as_deref();
    let w = panel.weights.as_deref();
    if c1.is_some_and(|x| x.len() != n)
        || c2.is_some_and(|x| x.len() != n)
        || (c2.is_some() && (c1.is_none() || method != Inference::Auto))
        || (c1.is_none() && method == Inference::Crv1)
    {
        return Err(TrqrooError::InvalidInput(
            "invalid cluster dimensions or inference method".into(),
        ));
    }
    let mut combined = vec![
        panel.d_ln_cif_price.clone(),
        panel.d_ln_landed_price.clone(),
        panel.d_ln_quantity.clone(),
        panel.d_ln_value.clone(),
        panel.d_ln_tariff.clone(),
        panel.d_ln_fx.clone(),
    ];
    if let Some(iv) = &panel.d_ln_tariff_iv {
        combined.push(iv.clone());
    }
    let (dm, df_fe) = demean_hdfe(&combined, &panel.fe_groups, w)?;
    if n <= df_fe + 2 {
        return Err(TrqrooError::InvalidInput(
            "no residual degrees of freedom".into(),
        ));
    }
    let x_dm = &dm[4..6];
    let mut fitted = Vec::new();
    let x_eval = if panel.d_ln_tariff_iv.is_some() {
        let z = [dm[6].clone(), dm[5].clone()];
        let (g, _, _) = solve_wls_qr(&z, &x_dm[0], w)?;
        fitted.push((0..n).map(|i| z[0][i] * g[0] + z[1][i] * g[1]).collect());
        fitted.push(dm[5].clone());
        fitted.as_slice()
    } else {
        x_dm
    };
    let solve_outcome = |y_dm: &[f64]| -> Result<RegressionResult, TrqrooError> {
        let (beta, mut residuals, xtx_inv) = solve_wls_qr(x_eval, y_dm, w)?;
        if panel.d_ln_tariff_iv.is_some() {
            for i in 0..n {
                residuals[i] = y_dm[i] - x_dm[0][i] * beta[0] - x_dm[1][i] * beta[1];
            }
        }
        let (vcov, std_errors) = match method {
            Inference::Auto | Inference::Crv1 => {
                compute_vcov(x_eval, &residuals, &xtx_inv, w, c1, c2, df_fe)?
            }
            Inference::Hc1 => compute_vcov(x_eval, &residuals, &xtx_inv, w, None, None, df_fe)?,
            other => covariance(other, x_eval, &residuals, &xtx_inv, w, c1)?,
        };
        let mut tss = 0.0;
        let mut rss = 0.0;
        let mut sum_w = 0.0;
        for i in 0..n {
            let wi = w.map_or(1.0, |wts| wts[i]);
            sum_w += wi;
            tss += wi * y_dm[i] * y_dm[i];
            rss += wi * residuals[i] * residuals[i];
        }
        let within_r2 = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };
        let rmse = if sum_w > 0.0 {
            (rss / sum_w).sqrt()
        } else {
            0.0
        };
        Ok(RegressionResult {
            coefficients: beta,
            std_errors,
            vcov,
            n_obs: n,
            df_fe,
            within_r2,
            rmse,
        })
    };

    let cif_price_reg = solve_outcome(&dm[0])?;
    let landed_price_reg = solve_outcome(&dm[1])?;
    let quantity_reg = solve_outcome(&dm[2])?;
    let value_reg = solve_outcome(&dm[3])?;

    let domestic_price_result = match domestic {
        Some(dp) => {
            let m = dp.d_ln_domestic_price.len();
            if dp.d_ln_final_tariff.len() != m
                || dp.d_ln_input_tariff.len() != m
                || dp.d_ln_fx.len() != m
            {
                return Err(TrqrooError::InvalidInput(
                    "DomesticPricePanel vector length mismatch".to_string(),
                ));
            }
            let d_x = vec![
                dp.d_ln_final_tariff.clone(),
                dp.d_ln_input_tariff.clone(),
                dp.d_ln_fx.clone(),
            ];
            let reg = run_hdfe_regression(
                &dp.d_ln_domestic_price,
                &d_x,
                None,
                &dp.fe_groups,
                dp.cluster_1.as_deref(),
                None,
                dp.weights.as_deref(),
            )?;
            let psi_own_tariff = reg.coefficients[0];
            let psi_input_tariff = reg.coefficients[1];
            let psi_fx = reg.coefficients[2];
            Some(DomesticPassthroughResult {
                regression: reg,
                psi_own_tariff,
                psi_input_tariff,
                psi_fx,
            })
        }
        None => None,
    };

    let beta_cif_tariff = cif_price_reg.coefficients[0];
    let beta_cif_fx = cif_price_reg.coefficients[1];
    let beta_landed_tariff = landed_price_reg.coefficients[0];
    let beta_landed_fx = landed_price_reg.coefficients[1];
    let eta_quantity_tariff = quantity_reg.coefficients[0];
    let eta_value_tariff = value_reg.coefficients[0];

    let identity_gap_landed_vs_cif = (beta_landed_tariff - (1.0 + beta_cif_tariff)).abs();
    let identity_gap_value_vs_qty =
        (eta_value_tariff - (eta_quantity_tariff + beta_cif_tariff)).abs();

    let importer_incidence_share = 1.0 + beta_cif_tariff;
    let exporter_incidence_share = -beta_cif_tariff;
    let implied_supply_demand_ratio = if beta_cif_tariff < -1e-6 {
        -(1.0 + beta_cif_tariff) / beta_cif_tariff
    } else {
        f64::INFINITY
    };

    let mut mean_dtau = 0.0;
    let mut mean_dtau2 = 0.0;
    let mut sum_w = 0.0;
    for i in 0..n {
        let wi = w.map_or(1.0, |wts| wts[i]);
        let dt = panel.d_ln_tariff[i];
        sum_w += wi;
        mean_dtau += wi * dt;
        mean_dtau2 += wi * dt * dt;
    }
    if sum_w > 0.0 {
        mean_dtau /= sum_w;
        mean_dtau2 /= sum_w;
    }
    let harberger_dwl_share = 0.5 * (-eta_quantity_tariff).max(0.0) * mean_dtau2;
    let terms_of_trade_gain_share = exporter_incidence_share * mean_dtau;

    Ok(PassthroughAnalysis {
        cif_price_reg,
        landed_price_reg,
        quantity_reg,
        value_reg,
        domestic_price_result,
        beta_cif_tariff,
        beta_landed_tariff,
        beta_cif_fx,
        beta_landed_fx,
        eta_quantity_tariff,
        eta_value_tariff,
        identity_gap_landed_vs_cif,
        identity_gap_value_vs_qty,
        importer_incidence_share,
        exporter_incidence_share,
        implied_supply_demand_ratio,
        harberger_dwl_share,
        terms_of_trade_gain_share,
        used_iv: panel.d_ln_tariff_iv.is_some(),
    })
}
