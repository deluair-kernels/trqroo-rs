//! Multi-thousand-HS6 simultaneous bilateral Armington import demand + CET
//! (Constant Elasticity of Transformation) export supply partial equilibrium engine
//! with compound/specific duties, AD/CVD duties, CBAM border carbon charges,
//! volume and sourcing decomposition, and quasi-linear welfare.

use crate::linalg::solve_in_place;
use crate::TrqrooError;

/// Carbon Border Adjustment Mechanism (CBAM) parameters on a bilateral trade flow.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CbamParams {
    /// Importing jurisdiction carbon price (currency per tCO2) `>= 0`.
    pub importer_carbon_price: f64,
    /// Origin carbon price effectively paid and credited (currency per tCO2) `>= 0`.
    pub exporter_carbon_price_paid: f64,
    /// Embedded emissions intensity (tCO2 per physical unit of product) `>= 0`.
    pub embedded_emissions_per_unit: f64,
    /// Free ETS/benchmark allocation deducted from embedded emissions (tCO2 per unit) `>= 0`.
    pub free_allocation_benchmark: f64,
}

impl CbamParams {
    /// Compute per-unit CBAM border charge (`>= 0`).
    #[inline]
    pub fn unit_charge(&self) -> f64 {
        let net_emissions =
            (self.embedded_emissions_per_unit - self.free_allocation_benchmark).max(0.0);
        let net_price = (self.importer_carbon_price - self.exporter_carbon_price_paid).max(0.0);
        net_emissions * net_price
    }

    fn validate(&self) -> Result<(), TrqrooError> {
        if !self.importer_carbon_price.is_finite()
            || self.importer_carbon_price < 0.0
            || !self.exporter_carbon_price_paid.is_finite()
            || self.exporter_carbon_price_paid < 0.0
            || !self.embedded_emissions_per_unit.is_finite()
            || self.embedded_emissions_per_unit < 0.0
            || !self.free_allocation_benchmark.is_finite()
            || self.free_allocation_benchmark < 0.0
        {
            return Err(TrqrooError::InvalidInput(
                "CBAM parameters must be finite and non-negative".to_string(),
            ));
        }
        Ok(())
    }
}

/// Bilateral trade flow and policy instrument specification (baseline and post-shock).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BilateralFlow {
    /// Exporter index in `0..num_exporters`.
    pub exporter_idx: usize,
    /// Importer index in `0..num_importers`.
    pub importer_idx: usize,
    /// Baseline bilateral trade value at CIF prices `V0 > 0`.
    pub base_value_cif: f64,
    /// Baseline FOB unit price `p_fob0 > 0`.
    pub base_fob_price: f64,
    /// Proportional international transport / CIF margin `tau_cif >= 0` (`p_cif = p_fob * (1 + tau_cif)`).
    pub cif_margin: f64,
    /// Baseline ad-valorem tariff rate `>= 0`.
    pub base_ad_valorem: f64,
    /// Counterfactual ad-valorem tariff rate `>= 0`.
    pub shock_ad_valorem: f64,
    /// Baseline specific duty per unit `>= 0`.
    pub base_specific: f64,
    /// Counterfactual specific duty per unit `>= 0`.
    pub shock_specific: f64,
    /// Baseline AD/CVD ad-valorem duty `>= 0`.
    pub base_ad_cvd_ad_valorem: f64,
    /// Counterfactual AD/CVD ad-valorem duty `>= 0`.
    pub shock_ad_cvd_ad_valorem: f64,
    /// Baseline AD/CVD specific duty `>= 0`.
    pub base_ad_cvd_specific: f64,
    /// Counterfactual AD/CVD specific duty `>= 0`.
    pub shock_ad_cvd_specific: f64,
    /// Baseline CBAM specification.
    pub cbam_base: CbamParams,
    /// Counterfactual CBAM specification.
    pub cbam_shock: CbamParams,
    /// Baseline per-unit TRQ shadow rent wedge `>= 0`.
    pub trq_wedge_base: f64,
    /// Counterfactual per-unit TRQ shadow rent wedge `>= 0`.
    pub trq_wedge_shock: f64,
}

/// Exporter supply and CET multi-destination transformation parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExporterSupplyParams {
    /// Total export supply elasticity `eta >= 0` (`f64::INFINITY` for perfectly elastic small exporter).
    pub supply_elasticity: f64,
    /// CET transformation elasticity across destinations `omega > 0` (`f64::INFINITY` for classic GSIM common FOB price).
    pub cet_elasticity: f64,
}

/// Importer Armington demand and optional domestic competing variety parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImporterDemandParams {
    /// Composite demand price elasticity `epsilon <= 0` (e.g. `-1.2`).
    pub composite_demand_elasticity: f64,
    /// Bilateral Armington substitution elasticity across foreign origins `sigma > 0`.
    pub armington_sigma: f64,
    /// Optional baseline domestic competing production value `D0 >= 0` (`0.0` disables domestic nest).
    pub domestic_supply_value: f64,
    /// Top-level Armington elasticity between domestic good and composite imports `sigma_dom > 0`.
    pub domestic_armington_sigma: f64,
    /// Domestic competing supply elasticity `eta_dom > 0` (`f64::INFINITY` for fixed domestic price).
    pub domestic_supply_elasticity: f64,
}

/// Single HS6/HS10 product-line bilateral trade market specification.
#[derive(Debug, Clone, PartialEq)]
pub struct Hs6Sector {
    /// HS6 or HS10 product identifier, preserving leading zeros.
    pub hs6: String,
    /// Export supply specifications for each exporter.
    pub exporters: Vec<ExporterSupplyParams>,
    /// Import demand specifications for each importer.
    pub importers: Vec<ImporterDemandParams>,
    /// Active bilateral flows (`base_value_cif > 0`).
    pub flows: Vec<BilateralFlow>,
}

/// Solved counterfactual outcomes for a single bilateral trade flow.
#[derive(Debug, Clone, PartialEq)]
pub struct BilateralFlowOutcome {
    /// Exporter index.
    pub exporter_idx: usize,
    /// Importer index.
    pub importer_idx: usize,
    /// Baseline physical quantity `q0`.
    pub base_quantity: f64,
    /// Post-shock physical quantity `q1`.
    pub new_quantity: f64,
    /// Baseline FOB price.
    pub base_fob_price: f64,
    /// Post-shock FOB price.
    pub new_fob_price: f64,
    /// Baseline landed duty-paid price.
    pub base_landed_price: f64,
    /// Post-shock landed duty-paid price.
    pub new_landed_price: f64,
    /// Baseline CIF import value.
    pub base_value_cif: f64,
    /// Post-shock CIF import value.
    pub new_value_cif: f64,
    /// Composite volume effect component (in physical units, `tc + td == new_quantity - base_quantity`).
    pub trade_creation_qty: f64,
    /// Sourcing effect / substitution component (in physical units).
    pub trade_diversion_qty: f64,
    /// Composite volume effect valued at baseline landed prices.
    pub trade_creation_value: f64,
    /// Sourcing effect valued at baseline landed prices.
    pub trade_diversion_value: f64,
    /// Post-shock ad-valorem + specific tariff revenue.
    pub new_tariff_revenue: f64,
    /// Change in tariff revenue.
    pub delta_tariff_revenue: f64,
    /// Post-shock AD/CVD duty revenue.
    pub new_ad_cvd_revenue: f64,
    /// Change in AD/CVD duty revenue.
    pub delta_ad_cvd_revenue: f64,
    /// Post-shock CBAM border charge revenue.
    pub new_cbam_revenue: f64,
    /// Change in CBAM border charge revenue.
    pub delta_cbam_revenue: f64,
    /// Post-shock TRQ rent wedge revenue/value.
    pub new_trq_rent: f64,
    /// Change in TRQ rent wedge value.
    pub delta_trq_rent: f64,
}

/// Importer-level welfare, trade, and fiscal decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct ImporterWelfare {
    /// Importer index.
    pub importer_idx: usize,
    /// Post-shock composite import price index relative to baseline (`P^{M,0} = 1.0`).
    pub import_price_index: f64,
    /// Post-shock top-level (domestic + import) price index (`1.0` if no domestic nest).
    pub top_price_index: f64,
    /// Post-shock domestic good price (`1.0` if no domestic nest).
    pub domestic_price: f64,
    /// Exact consumer surplus change on composite demand integral.
    pub consumer_surplus_change: f64,
    /// Exact Hicksian Equivalent Variation (`EV`).
    pub equivalent_variation: f64,
    /// Exact Hicksian Compensating Variation (`CV`).
    pub compensating_variation: f64,
    /// Change in domestic competing producer surplus (`0.0` if no domestic nest).
    pub domestic_producer_surplus_change: f64,
    /// Total trade creation at baseline landed prices.
    pub trade_creation_value: f64,
    /// Total trade diversion at baseline landed prices.
    pub trade_diversion_value: f64,
    /// Total change in customs tariff revenue.
    pub delta_tariff_revenue: f64,
    /// Total change in AD/CVD revenue.
    pub delta_ad_cvd_revenue: f64,
    /// Total change in CBAM revenue.
    pub delta_cbam_revenue: f64,
    /// Total change in TRQ shadow rent.
    pub delta_trq_rent: f64,
    /// Net importer welfare change (`EV + delta_tariff + delta_ad_cvd + delta_cbam + delta_PS_dom`).
    pub net_welfare_change: f64,
}

/// Exporter-level supply and producer surplus outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct ExporterWelfare {
    /// Exporter index.
    pub exporter_idx: usize,
    /// Post-shock CET composite export price index (`P^{S,0} = 1.0`).
    pub export_price_index: f64,
    /// Exact change in exporter producer surplus.
    pub producer_surplus_change: f64,
    /// Baseline total FOB export value.
    pub base_fob_value: f64,
    /// Post-shock total FOB export value.
    pub new_fob_value: f64,
}

/// Full equilibrium solution for a single HS6 sector.
#[derive(Debug, Clone, PartialEq)]
pub struct Hs6Solution {
    /// HS6 product code.
    pub hs6: String,
    /// Bilateral flow outcomes.
    pub flows: Vec<BilateralFlowOutcome>,
    /// Importer welfare summaries.
    pub importer_welfare: Vec<ImporterWelfare>,
    /// Exporter welfare summaries.
    pub exporter_welfare: Vec<ExporterWelfare>,
    /// Net global welfare change across all importers and exporters (including TRQ rent).
    pub net_global_welfare_change: f64,
    /// Maximum absolute market-clearing residual across all flows/exporters/domestic markets.
    pub max_market_clearing_residual: f64,
    /// Newton-Raphson iterations taken.
    pub iterations: usize,
}

/// Aggregated summary across a multi-thousand-HS6 portfolio simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioSolution {
    /// Per-HS6 sector solutions.
    pub sectors: Vec<Hs6Solution>,
    /// Total baseline CIF trade value across all HS6 lines.
    pub total_base_value_cif: f64,
    /// Total post-shock CIF trade value across all HS6 lines.
    pub total_new_value_cif: f64,
    /// Total trade creation at baseline landed prices.
    pub total_trade_creation_value: f64,
    /// Total trade diversion at baseline landed prices.
    pub total_trade_diversion_value: f64,
    /// Total Equivalent Variation summed across importers and sectors.
    pub total_equivalent_variation: f64,
    /// Total Compensating Variation summed across importers and sectors.
    pub total_compensating_variation: f64,
    /// Total change in customs tariff revenue.
    pub total_delta_tariff_revenue: f64,
    /// Total change in AD/CVD revenue.
    pub total_delta_ad_cvd_revenue: f64,
    /// Total change in CBAM border carbon revenue.
    pub total_delta_cbam_revenue: f64,
    /// Total change in quota rent collected across flows.
    pub total_delta_trq_rent: f64,
    /// Total change in exporter producer surplus.
    pub total_exporter_ps_change: f64,
    /// Total change in domestic producer surplus.
    pub total_domestic_ps_change: f64,
    /// Total global welfare change.
    pub total_global_welfare_change: f64,
    /// Worst market-clearing residual across all HS6 lines.
    pub max_market_clearing_residual: f64,
}

#[inline]
fn landed_from_fob_base(f: &BilateralFlow, p_fob: f64) -> f64 {
    let p_cif = p_fob * (1.0 + f.cif_margin);
    p_cif * (1.0 + f.base_ad_valorem + f.base_ad_cvd_ad_valorem)
        + f.base_specific
        + f.base_ad_cvd_specific
        + f.cbam_base.unit_charge()
        + f.trq_wedge_base
}

#[inline]
fn landed_from_fob_shock(f: &BilateralFlow, p_fob: f64) -> (f64, f64) {
    let p_cif = p_fob * (1.0 + f.cif_margin);
    let slope = (1.0 + f.cif_margin) * (1.0 + f.shock_ad_valorem + f.shock_ad_cvd_ad_valorem);
    let p_landed = p_cif * (1.0 + f.shock_ad_valorem + f.shock_ad_cvd_ad_valorem)
        + f.shock_specific
        + f.shock_ad_cvd_specific
        + f.cbam_shock.unit_charge()
        + f.trq_wedge_shock;
    (p_landed, p_fob * slope)
}

#[inline]
fn ces_power_integral(base_exp: f64, p0: f64, p1: f64, elas: f64) -> f64 {
    let one_plus_e = 1.0 + elas;
    if one_plus_e.abs() < 1e-8 {
        let mid = 0.5 * (p0.ln() + p1.ln());
        base_exp * (p0 / p1).ln() * (1.0 + one_plus_e * mid)
    } else {
        -base_exp * p0.powf(one_plus_e) * (one_plus_e * (p1 / p0).ln()).exp_m1() / one_plus_e
    }
}

/// Solve a single HS6 Armington + CET + CBAM + Domestic-Nest partial equilibrium model.
pub fn solve_hs6_sector(sector: &Hs6Sector) -> Result<Hs6Solution, TrqrooError> {
    let n_exp = sector.exporters.len();
    let n_imp = sector.importers.len();
    let n_flows = sector.flows.len();
    if n_exp == 0 || n_imp == 0 || n_flows == 0 {
        return Err(TrqrooError::InvalidInput(format!(
            "sector '{}' requires non-empty exporters, importers, and flows",
            sector.hs6
        )));
    }

    for (i, ex) in sector.exporters.iter().enumerate() {
        if (ex.supply_elasticity.is_nan() || ex.supply_elasticity < 0.0)
            || (ex.cet_elasticity.is_nan() || ex.cet_elasticity <= 0.0)
        {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid exporter {i} parameters in sector '{}'",
                sector.hs6
            )));
        }
    }
    for (j, im) in sector.importers.iter().enumerate() {
        if !im.composite_demand_elasticity.is_finite()
            || im.composite_demand_elasticity > 0.0
            || !im.armington_sigma.is_finite()
            || im.armington_sigma <= 0.0
            || !im.domestic_supply_value.is_finite()
            || im.domestic_supply_value < 0.0
            || !im.domestic_armington_sigma.is_finite()
            || im.domestic_armington_sigma <= 0.0
            || (im.domestic_supply_elasticity.is_nan() || im.domestic_supply_elasticity <= 0.0)
        {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid importer {j} parameters in sector '{}'",
                sector.hs6
            )));
        }
    }

    let mut q0 = Vec::with_capacity(n_flows);
    let mut p_landed0 = Vec::with_capacity(n_flows);
    let mut imp_e0 = vec![0.0; n_imp];
    let mut exp_r0 = vec![0.0; n_exp];
    let mut imp_flows: Vec<Vec<usize>> = vec![Vec::new(); n_imp];
    let mut exp_flows: Vec<Vec<usize>> = vec![Vec::new(); n_exp];

    for (k, f) in sector.flows.iter().enumerate() {
        if f.exporter_idx >= n_exp || f.importer_idx >= n_imp {
            return Err(TrqrooError::InvalidInput(format!(
                "flow {k} index out of bounds in sector '{}'",
                sector.hs6
            )));
        }
        if !f.base_value_cif.is_finite()
            || f.base_value_cif <= 0.0
            || !f.base_fob_price.is_finite()
            || f.base_fob_price <= 0.0
            || !f.cif_margin.is_finite()
            || f.cif_margin < 0.0
            || [
                f.base_ad_valorem,
                f.shock_ad_valorem,
                f.base_specific,
                f.shock_specific,
                f.base_ad_cvd_ad_valorem,
                f.shock_ad_cvd_ad_valorem,
                f.base_ad_cvd_specific,
                f.shock_ad_cvd_specific,
                f.trq_wedge_base,
                f.trq_wedge_shock,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid flow {k} values in sector '{}'",
                sector.hs6
            )));
        }
        f.cbam_base.validate()?;
        f.cbam_shock.validate()?;

        let p_cif0 = f.base_fob_price * (1.0 + f.cif_margin);
        let qty0 = f.base_value_cif / p_cif0;
        let p_l0 = landed_from_fob_base(f, f.base_fob_price);
        if !p_l0.is_finite() || p_l0 <= 0.0 {
            return Err(TrqrooError::InvalidInput(format!(
                "non-positive baseline landed price at flow {k}"
            )));
        }
        q0.push(qty0);
        p_landed0.push(p_l0);
        imp_e0[f.importer_idx] += p_l0 * qty0;
        exp_r0[f.exporter_idx] += f.base_fob_price * qty0;
        imp_flows[f.importer_idx].push(k);
        exp_flows[f.exporter_idx].push(k);
    }

    for (j, &e0) in imp_e0.iter().enumerate() {
        if !e0.is_finite() || e0 <= 0.0 {
            return Err(TrqrooError::InvalidInput(format!(
                "importer {j} has zero active flows in sector '{}'",
                sector.hs6
            )));
        }
    }
    for (i, &r0) in exp_r0.iter().enumerate() {
        if !r0.is_finite() || r0 <= 0.0 {
            return Err(TrqrooError::InvalidInput(format!(
                "exporter {i} has zero active flows in sector '{}'",
                sector.hs6
            )));
        }
    }

    let mut alpha0 = vec![0.0; n_flows];
    let mut gamma0 = vec![0.0; n_flows];
    for (k, f) in sector.flows.iter().enumerate() {
        alpha0[k] = (p_landed0[k] * q0[k]) / imp_e0[f.importer_idx];
        gamma0[k] = (f.base_fob_price * q0[k]) / exp_r0[f.exporter_idx];
    }

    // Map exporters: if cet_elasticity is infinite (or >= 1e6), all flows share one FOB variable x_exp.
    // Otherwise each flow has its own log-FOB variable.
    let mut flow_var_idx = vec![0usize; n_flows];
    let mut exp_is_common = vec![false; n_exp];
    let mut var_count = 0usize;
    for i in 0..n_exp {
        let ex = &sector.exporters[i];
        if !ex.cet_elasticity.is_finite() || ex.cet_elasticity >= 1e6 {
            exp_is_common[i] = true;
            for &k in &exp_flows[i] {
                flow_var_idx[k] = var_count;
            }
            var_count += 1;
        } else {
            for &k in &exp_flows[i] {
                flow_var_idx[k] = var_count;
                var_count += 1;
            }
        }
    }

    // Map importers with domestic competing nest (domestic log-price variable)
    let mut dom_var_idx: Vec<Option<usize>> = vec![None; n_imp];
    for (j, im) in sector.importers.iter().enumerate() {
        if im.domestic_supply_value > 0.0 {
            dom_var_idx[j] = Some(var_count);
            var_count += 1;
        }
    }

    // Map exporters with infinite aggregate supply elasticity and finite CET transformation
    // (endogenous aggregate capacity scale u_i = ln(Y_i / Y_i^0) enforcing P^S_i = 1.0).
    let mut inf_cet_var_idx: Vec<Option<usize>> = vec![None; n_exp];
    for (i, ex) in sector.exporters.iter().enumerate() {
        if !exp_is_common[i] && !ex.supply_elasticity.is_finite() {
            inf_cet_var_idx[i] = Some(var_count);
            var_count += 1;
        }
    }

    // State vector x = log price ratios (initialized at 0.0 = baseline prices)
    let mut x = vec![0.0_f64; var_count];

    let mut p_fob = vec![0.0; n_flows];
    let mut p_l = vec![0.0; n_flows];
    let mut psi = vec![0.0; n_flows]; // d ln(p_landed) / d x_flow
    let mut pm = vec![1.0; n_imp];
    let mut p_top = vec![1.0; n_imp];
    let mut p_dom = vec![1.0; n_imp];
    let mut sm = vec![0.0; n_flows];
    let mut theta_m_curr = vec![1.0; n_imp];
    let mut theta_d_curr = vec![0.0; n_imp];
    let mut qd = vec![0.0; n_flows];
    let mut ps = vec![1.0; n_exp];
    let mut ss = vec![0.0; n_flows];
    let mut qs = vec![0.0; n_flows];
    let mut res = vec![0.0; var_count];

    let mut jac = vec![0.0; var_count * var_count];
    let mut step = vec![0.0; var_count];
    let mut cand = vec![0.0; var_count];
    let mut scale = vec![1.0; var_count];
    for (i, ex) in sector.exporters.iter().enumerate() {
        if exp_is_common[i] && ex.supply_elasticity.is_finite() {
            scale[flow_var_idx[exp_flows[i][0]]] = exp_flows[i].iter().map(|&k| q0[k]).sum();
        } else if !exp_is_common[i] {
            for &k in &exp_flows[i] {
                scale[flow_var_idx[k]] = q0[k];
            }
            if let Some(v) = inf_cet_var_idx[i] {
                scale[v] = exp_r0[i];
            }
        }
    }
    for (j, im) in sector.importers.iter().enumerate() {
        if let Some(v) = dom_var_idx[j] {
            if im.domestic_supply_elasticity.is_finite() {
                scale[v] = im.domestic_supply_value;
            }
        }
    }
    let mut eval_system = |state: &[f64],
                           res: &mut [f64],
                           mut derivative: Option<&mut [f64]>|
     -> Result<(), TrqrooError> {
        for (k, f) in sector.flows.iter().enumerate() {
            let xk = state[flow_var_idx[k]].clamp(-15.0, 15.0);
            let pf = f.base_fob_price * xk.exp();
            let (pl, dp_dx) = landed_from_fob_shock(f, pf);
            if !pl.is_finite() || pl <= 0.0 {
                return Err(TrqrooError::InvalidInput(format!(
                    "non-positive landed price at flow {k}"
                )));
            }
            p_fob[k] = pf;
            p_l[k] = pl;
            psi[k] = dp_dx / pl;
        }

        // Importer price indices P^M_j and P^top_j

        for (j, im) in sector.importers.iter().enumerate() {
            let sig = im.armington_sigma;
            if (sig - 1.0).abs() < 1e-8 {
                let mut lsum = 0.0;
                for &k in &imp_flows[j] {
                    lsum += alpha0[k] * (p_l[k] / p_landed0[k]).ln();
                    sm[k] = alpha0[k];
                }
                pm[j] = lsum.exp();
            } else {
                let mut w_sum = 0.0;
                for &k in &imp_flows[j] {
                    let w = alpha0[k] * (p_l[k] / p_landed0[k]).powf(1.0 - sig);
                    w_sum += w;
                    sm[k] = w;
                }
                for &k in &imp_flows[j] {
                    sm[k] /= w_sum;
                }
                pm[j] = w_sum.powf(1.0 / (1.0 - sig));
            }

            if let Some(dv) = dom_var_idx[j] {
                let pd = state[dv].clamp(-15.0, 15.0).exp();
                p_dom[j] = pd;
                let e_m0 = imp_e0[j];
                let d0 = im.domestic_supply_value;
                let tot0 = e_m0 + d0;
                let w_d0 = d0 / tot0;
                let w_m0 = e_m0 / tot0;
                let sig_top = im.domestic_armington_sigma;
                if (sig_top - 1.0).abs() < 1e-8 {
                    p_top[j] = (w_d0 * pd.ln() + w_m0 * pm[j].ln()).exp();
                    theta_d_curr[j] = w_d0;
                    theta_m_curr[j] = w_m0;
                } else {
                    let cd = w_d0 * pd.powf(1.0 - sig_top);
                    let cm = w_m0 * pm[j].powf(1.0 - sig_top);
                    let tot = cd + cm;
                    theta_d_curr[j] = cd / tot;
                    theta_m_curr[j] = cm / tot;
                    p_top[j] = tot.powf(1.0 / (1.0 - sig_top));
                }
            } else {
                p_top[j] = pm[j];
                theta_m_curr[j] = 1.0;
            }
        }

        // Bilateral demand quantities qD_k
        for (k, f) in sector.flows.iter().enumerate() {
            let j = f.importer_idx;
            let im = &sector.importers[j];
            let sig = im.armington_sigma;
            let eps = im.composite_demand_elasticity;
            let sig_top = if dom_var_idx[j].is_some() {
                im.domestic_armington_sigma
            } else {
                sig
            };
            let rel_l = p_l[k] / p_landed0[k];
            qd[k] =
                q0[k] * rel_l.powf(-sig) * pm[j].powf(sig - sig_top) * p_top[j].powf(sig_top + eps);
        }

        // Exporter CET price indices P^S_i and supplies qS_k
        for (i, ex) in sector.exporters.iter().enumerate() {
            if exp_is_common[i] {
                let xi = state[flow_var_idx[exp_flows[i][0]]].clamp(-15.0, 15.0);
                ps[i] = xi.exp();
                for &k in &exp_flows[i] {
                    ss[k] = gamma0[k];
                    if ex.supply_elasticity.is_finite() {
                        qs[k] = q0[k] * ps[i].powf(ex.supply_elasticity);
                    } else {
                        qs[k] = q0[k];
                    }
                }
            } else {
                let omega = ex.cet_elasticity;
                let shift = exp_flows[i]
                    .iter()
                    .map(|&k| state[flow_var_idx[k]])
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut denom = 0.0;
                for &k in &exp_flows[i] {
                    let xk = state[flow_var_idx[k]].clamp(-15.0, 15.0);
                    let w = gamma0[k] * ((1.0 + omega) * (xk - shift)).exp();
                    ss[k] = w;
                    denom += w;
                }
                for &k in &exp_flows[i] {
                    ss[k] /= denom;
                }
                let log_ps = shift + denom.ln() / (1.0 + omega);
                ps[i] = log_ps.exp();
                for &k in &exp_flows[i] {
                    let xk = state[flow_var_idx[k]].clamp(-15.0, 15.0);
                    if let Some(sv) = inf_cet_var_idx[i] {
                        let ui = state[sv].clamp(-15.0, 15.0);
                        qs[k] = q0[k] * (omega * xk + ui).exp();
                    } else {
                        qs[k] =
                            q0[k] * (omega * (xk - log_ps) + ex.supply_elasticity * log_ps).exp();
                    }
                }
            }
        }

        // Residual vector
        for (i, ex) in sector.exporters.iter().enumerate() {
            if exp_is_common[i] {
                let col = flow_var_idx[exp_flows[i][0]];
                if ex.supply_elasticity.is_finite() {
                    let sum_qd: f64 = exp_flows[i].iter().map(|&k| qd[k]).sum();
                    let sum_qs: f64 = exp_flows[i].iter().map(|&k| qs[k]).sum();
                    res[col] = sum_qd - sum_qs;
                } else {
                    res[col] = state[col];
                }
            } else {
                for &k in &exp_flows[i] {
                    let col = flow_var_idx[k];
                    res[col] = qd[k] - qs[k];
                }
                if let Some(sv) = inf_cet_var_idx[i] {
                    res[sv] = exp_r0[i] * ps[i].ln();
                }
            }
        }
        for (j, im) in sector.importers.iter().enumerate() {
            if let Some(dv) = dom_var_idx[j] {
                if im.domestic_supply_elasticity.is_finite() {
                    let d_dem = im.domestic_supply_value
                        * p_dom[j].powf(-im.domestic_armington_sigma)
                        * p_top[j]
                            .powf(im.domestic_armington_sigma + im.composite_demand_elasticity);
                    let d_sup =
                        im.domestic_supply_value * p_dom[j].powf(im.domestic_supply_elasticity);
                    res[dv] = d_dem - d_sup;
                } else {
                    res[dv] = state[dv];
                }
            }
        }

        if let Some(jac) = derivative.as_deref_mut() {
            jac.fill(0.0);
            // Demand derivatives: for each flow k in importer j
            for (k, f) in sector.flows.iter().enumerate() {
                let j = f.importer_idx;
                let i = f.exporter_idx;
                let im = &sector.importers[j];
                let sig = im.armington_sigma;
                let eps = im.composite_demand_elasticity;
                let sig_top = if dom_var_idx[j].is_some() {
                    im.domestic_armington_sigma
                } else {
                    sig
                };
                let row_target = flow_var_idx[k];
                let skip_demand_deriv =
                    exp_is_common[i] && !sector.exporters[i].supply_elasticity.is_finite();

                if !skip_demand_deriv {
                    // Own and cross importer flow effects
                    for &m in &imp_flows[j] {
                        let col = flow_var_idx[m];
                        let d_ln_pm = sm[m] * psi[m];
                        let d_ln_ptop = theta_m_curr[j] * d_ln_pm;
                        let own = if m == k { -sig * psi[k] } else { 0.0 };
                        let d_ln_qd = own + (sig - sig_top) * d_ln_pm + (sig_top + eps) * d_ln_ptop;
                        jac[row_target * var_count + col] += qd[k] * d_ln_qd;
                    }
                    // Domestic price effect on flow k demand
                    if let Some(dv) = dom_var_idx[j] {
                        let d_ln_qd_dom = (sig_top + eps) * theta_d_curr[j];
                        jac[row_target * var_count + dv] += qd[k] * d_ln_qd_dom;
                    }
                }
            }

            // Supply derivatives
            for (i, ex) in sector.exporters.iter().enumerate() {
                if exp_is_common[i] {
                    let row = flow_var_idx[exp_flows[i][0]];
                    if ex.supply_elasticity.is_finite() {
                        let sum_qs: f64 = exp_flows[i].iter().map(|&k| qs[k]).sum();
                        jac[row * var_count + row] -= sum_qs * ex.supply_elasticity;
                    } else {
                        jac[row * var_count + row] = 1.0;
                    }
                } else {
                    let omega = ex.cet_elasticity;
                    if let Some(sv) = inf_cet_var_idx[i] {
                        for &k in &exp_flows[i] {
                            let row = flow_var_idx[k];
                            jac[row * var_count + row] -= qs[k] * omega;
                            jac[row * var_count + sv] -= qs[k];
                            jac[sv * var_count + row] += exp_r0[i] * ss[k];
                        }
                    } else {
                        for &k in &exp_flows[i] {
                            let row = flow_var_idx[k];
                            for &m in &exp_flows[i] {
                                let col = flow_var_idx[m];
                                let own = if m == k { omega } else { 0.0 };
                                let d_ln_qs = own + (ex.supply_elasticity - omega) * ss[m];
                                jac[row * var_count + col] -= qs[k] * d_ln_qs;
                            }
                        }
                    }
                }
            }

            // Domestic nest row derivatives
            for (j, im) in sector.importers.iter().enumerate() {
                if let Some(dv) = dom_var_idx[j] {
                    if im.domestic_supply_elasticity.is_finite() {
                        let sig_top = im.domestic_armington_sigma;
                        let eps = im.composite_demand_elasticity;
                        let d_dem = im.domestic_supply_value
                            * p_dom[j].powf(-sig_top)
                            * p_top[j].powf(sig_top + eps);
                        let d_sup =
                            im.domestic_supply_value * p_dom[j].powf(im.domestic_supply_elasticity);

                        for &m in &imp_flows[j] {
                            let col = flow_var_idx[m];
                            let d_ln_ptop = theta_m_curr[j] * sm[m] * psi[m];
                            jac[dv * var_count + col] += d_dem * (sig_top + eps) * d_ln_ptop;
                        }
                        jac[dv * var_count + dv] += d_dem
                            * (-sig_top + (sig_top + eps) * theta_d_curr[j])
                            - d_sup * im.domestic_supply_elasticity;
                    } else {
                        jac[dv * var_count + dv] = 1.0;
                    }
                }
            }
        }

        if qd
            .iter()
            .chain(ps.iter())
            .chain(res.iter())
            .any(|v| !v.is_finite())
        {
            return Err(TrqrooError::InvalidInput(
                "nonfinite Armington evaluation".into(),
            ));
        }
        if let Some(jac) = derivative {
            for (row, &unit) in jac.chunks_exact_mut(var_count).zip(&scale) {
                for v in row {
                    *v /= unit;
                }
            }
        }
        Ok(())
    };

    let norm = |r: &[f64]| {
        r.iter()
            .zip(&scale)
            .map(|(v, u)| (v / u).abs())
            .fold(0.0_f64, f64::max)
    };
    let mut iterations = 0;
    for iter in 0..80 {
        eval_system(&x, &mut res, Some(&mut jac))?;
        let err = norm(&res);
        if err <= 4e-15 {
            break;
        }
        for d in 0..var_count {
            step[d] = -res[d] / scale[d];
        }
        if solve_in_place(&mut jac, &mut step, var_count).is_err() {
            eval_system(&x, &mut res, Some(&mut jac))?;
            for d in 0..var_count {
                jac[d * var_count + d] += 1e-6;
                step[d] = -res[d] / scale[d];
            }
            solve_in_place(&mut jac, &mut step, var_count)?;
        }
        let step_max = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let mut alpha = (2.0 / step_max).min(1.0);
        let mut accepted = false;
        for _ in 0..25 {
            for d in 0..var_count {
                cand[d] = (x[d] + alpha * step[d]).clamp(-12.0, 12.0);
            }
            if eval_system(&cand, &mut res, None).is_ok() && norm(&res) < (1.0 - 1e-4 * alpha) * err
            {
                x.copy_from_slice(&cand);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        iterations = iter + 1;
        if !accepted {
            break;
        }
    }
    eval_system(&x, &mut res, None)?;
    let max_res = res.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if norm(&res) > 1e-10 {
        return Err(TrqrooError::ConvergenceFailure {
            solver: "armington_cet_newton",
            iterations,
            residual: norm(&res),
        });
    }
    let (q1, p_fob1, p_l1, pm1, p_top1, ps1) = (qd, p_fob, p_l, pm, p_top, ps);
    // Build flow outcomes & fiscal/trade decomposition
    let mut flow_outcomes = Vec::with_capacity(n_flows);
    let mut imp_tc_val = vec![0.0; n_imp];
    let mut imp_td_val = vec![0.0; n_imp];
    let mut imp_dtariff = vec![0.0; n_imp];
    let mut imp_dadcvd = vec![0.0; n_imp];
    let mut imp_dcbam = vec![0.0; n_imp];
    let mut imp_dtrq = vec![0.0; n_imp];
    let mut exp_base_fob = vec![0.0; n_exp];
    let mut exp_new_fob = vec![0.0; n_exp];

    for (k, f) in sector.flows.iter().enumerate() {
        let j = f.importer_idx;
        let i = f.exporter_idx;
        let im = &sector.importers[j];
        let eps = im.composite_demand_elasticity;
        let sig_top = if dom_var_idx[j].is_some() {
            im.domestic_armington_sigma
        } else {
            eps // canceled below
        };

        // Composite import aggregate ratio M1 / M0
        let m_ratio = if dom_var_idx[j].is_some() {
            pm1[j].powf(-sig_top) * p_top1[j].powf(sig_top + eps)
        } else {
            pm1[j].powf(eps)
        };

        // Composite volume and sourcing decomposition: TC + TD == q1 - q0 identically
        let dq = q1[k] - q0[k];
        let tc_qty = q0[k] * (m_ratio - 1.0);
        let td_qty = dq - tc_qty;
        let tc_val = tc_qty * p_landed0[k];
        let td_val = td_qty * p_landed0[k];

        let p_cif0 = f.base_fob_price * (1.0 + f.cif_margin);
        let p_cif1 = p_fob1[k] * (1.0 + f.cif_margin);

        let tar0 = q0[k] * (p_cif0 * f.base_ad_valorem + f.base_specific);
        let tar1 = q1[k] * (p_cif1 * f.shock_ad_valorem + f.shock_specific);
        let ad0 = q0[k] * (p_cif0 * f.base_ad_cvd_ad_valorem + f.base_ad_cvd_specific);
        let ad1 = q1[k] * (p_cif1 * f.shock_ad_cvd_ad_valorem + f.shock_ad_cvd_specific);
        let cbam0 = q0[k] * f.cbam_base.unit_charge();
        let cbam1 = q1[k] * f.cbam_shock.unit_charge();
        let trq0 = q0[k] * f.trq_wedge_base;
        let trq1 = q1[k] * f.trq_wedge_shock;

        imp_tc_val[j] += tc_val;
        imp_td_val[j] += td_val;
        imp_dtariff[j] += tar1 - tar0;
        imp_dadcvd[j] += ad1 - ad0;
        imp_dcbam[j] += cbam1 - cbam0;
        imp_dtrq[j] += trq1 - trq0;

        exp_base_fob[i] += f.base_fob_price * q0[k];
        exp_new_fob[i] += p_fob1[k] * q1[k];

        flow_outcomes.push(BilateralFlowOutcome {
            exporter_idx: i,
            importer_idx: j,
            base_quantity: q0[k],
            new_quantity: q1[k],
            base_fob_price: f.base_fob_price,
            new_fob_price: p_fob1[k],
            base_landed_price: p_landed0[k],
            new_landed_price: p_l1[k],
            base_value_cif: q0[k] * p_cif0,
            new_value_cif: q1[k] * p_cif1,
            trade_creation_qty: tc_qty,
            trade_diversion_qty: td_qty,
            trade_creation_value: tc_val,
            trade_diversion_value: td_val,
            new_tariff_revenue: tar1,
            delta_tariff_revenue: tar1 - tar0,
            new_ad_cvd_revenue: ad1,
            delta_ad_cvd_revenue: ad1 - ad0,
            new_cbam_revenue: cbam1,
            delta_cbam_revenue: cbam1 - cbam0,
            new_trq_rent: trq1,
            delta_trq_rent: trq1 - trq0,
        });
    }

    let mut importer_welfare = Vec::with_capacity(n_imp);
    let mut net_global_welfare = 0.0;

    for (j, im) in sector.importers.iter().enumerate() {
        let (p_dom_j, d_ps_dom, cs_change, ev, cv) = if let Some(dv) = dom_var_idx[j] {
            let pd = x[dv].exp();
            let y0 = imp_e0[j] + im.domestic_supply_value;
            let cs = ces_power_integral(y0, 1.0, p_top1[j], im.composite_demand_elasticity);
            let ps_dom = if im.domestic_supply_elasticity.is_finite() {
                let one_plus_eta = 1.0 + im.domestic_supply_elasticity;
                im.domestic_supply_value * (pd.powf(one_plus_eta) - 1.0) / one_plus_eta
            } else {
                0.0
            };
            (pd, ps_dom, cs, cs, cs)
        } else {
            let cs = ces_power_integral(imp_e0[j], 1.0, pm1[j], im.composite_demand_elasticity);
            (1.0, 0.0, cs, cs, cs)
        };

        let net_imp_w = ev + imp_dtariff[j] + imp_dadcvd[j] + imp_dcbam[j] + imp_dtrq[j] + d_ps_dom;
        net_global_welfare += net_imp_w;

        importer_welfare.push(ImporterWelfare {
            importer_idx: j,
            import_price_index: pm1[j],
            top_price_index: p_top1[j],
            domestic_price: p_dom_j,
            consumer_surplus_change: cs_change,
            equivalent_variation: ev,
            compensating_variation: cv,
            domestic_producer_surplus_change: d_ps_dom,
            trade_creation_value: imp_tc_val[j],
            trade_diversion_value: imp_td_val[j],
            delta_tariff_revenue: imp_dtariff[j],
            delta_ad_cvd_revenue: imp_dadcvd[j],
            delta_cbam_revenue: imp_dcbam[j],
            delta_trq_rent: imp_dtrq[j],
            net_welfare_change: net_imp_w,
        });
    }

    let mut exporter_welfare = Vec::with_capacity(n_exp);
    for (i, ex) in sector.exporters.iter().enumerate() {
        let d_ps = if ex.supply_elasticity.is_finite() {
            let one_plus_eta = 1.0 + ex.supply_elasticity;
            exp_r0[i] * (ps1[i].powf(one_plus_eta) - 1.0) / one_plus_eta
        } else {
            0.0
        };
        net_global_welfare += d_ps;
        exporter_welfare.push(ExporterWelfare {
            exporter_idx: i,
            export_price_index: ps1[i],
            producer_surplus_change: d_ps,
            base_fob_value: exp_base_fob[i],
            new_fob_value: exp_new_fob[i],
        });
    }

    Ok(Hs6Solution {
        hs6: sector.hs6.clone(),
        flows: flow_outcomes,
        importer_welfare,
        exporter_welfare,
        net_global_welfare_change: net_global_welfare,
        max_market_clearing_residual: max_res,
        iterations,
    })
}

/// Solve a multi-thousand-HS6 portfolio in parallel using `std::thread::scope`.
pub fn solve_portfolio_parallel(
    sectors: &[Hs6Sector],
    num_threads: usize,
) -> Result<PortfolioSolution, TrqrooError> {
    if sectors.is_empty() {
        return Err(TrqrooError::InvalidInput(
            "solve_portfolio_parallel requires at least one HS6 sector".to_string(),
        ));
    }
    let workers = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .min(sectors.len());

    let mut solved: Vec<Option<Hs6Solution>> = vec![None; sectors.len()];

    if workers <= 1 {
        for (idx, sec) in sectors.iter().enumerate() {
            solved[idx] = Some(solve_hs6_sector(sec)?);
        }
    } else {
        let chunk_size = sectors.len().div_ceil(workers);
        let mut results_per_chunk: Vec<Result<Vec<Hs6Solution>, TrqrooError>> =
            Vec::with_capacity(workers);
        for _ in 0..workers {
            results_per_chunk.push(Ok(Vec::new()));
        }

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in sectors.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for sec in chunk {
                        out.push(solve_hs6_sector(sec)?);
                    }
                    Ok::<Vec<Hs6Solution>, TrqrooError>(out)
                }));
            }
            for (slot, handle) in results_per_chunk.iter_mut().zip(handles) {
                *slot = match handle.join() {
                    Ok(res) => res,
                    Err(_) => Err(TrqrooError::ConvergenceFailure {
                        solver: "portfolio_worker_thread",
                        iterations: 0,
                        residual: f64::NAN,
                    }),
                };
            }
        });

        let mut pos = 0usize;
        for chunk_res in results_per_chunk {
            let chunk_vec = chunk_res?;
            for item in chunk_vec {
                solved[pos] = Some(item);
                pos += 1;
            }
        }
    }

    let mut final_sectors = Vec::with_capacity(sectors.len());
    for item in solved {
        if let Some(s) = item {
            final_sectors.push(s);
        } else {
            return Err(TrqrooError::ConvergenceFailure {
                solver: "solve_portfolio_parallel",
                iterations: 0,
                residual: f64::NAN,
            });
        }
    }

    let mut total_base_value_cif = 0.0;
    let mut total_new_value_cif = 0.0;
    let mut total_trade_creation_value = 0.0;
    let mut total_trade_diversion_value = 0.0;
    let mut total_equivalent_variation = 0.0;
    let mut total_compensating_variation = 0.0;
    let mut total_delta_tariff_revenue = 0.0;
    let mut total_delta_ad_cvd_revenue = 0.0;
    let mut total_delta_cbam_revenue = 0.0;
    let mut total_delta_trq_rent = 0.0;
    let mut total_exporter_ps_change = 0.0;
    let mut total_domestic_ps_change = 0.0;
    let mut total_global_welfare_change = 0.0;
    let mut max_market_clearing_residual = 0.0_f64;

    for sec in &final_sectors {
        max_market_clearing_residual =
            max_market_clearing_residual.max(sec.max_market_clearing_residual);
        total_global_welfare_change += sec.net_global_welfare_change;
        for f in &sec.flows {
            total_base_value_cif += f.base_value_cif;
            total_new_value_cif += f.new_value_cif;
        }
        for iw in &sec.importer_welfare {
            total_trade_creation_value += iw.trade_creation_value;
            total_trade_diversion_value += iw.trade_diversion_value;
            total_equivalent_variation += iw.equivalent_variation;
            total_compensating_variation += iw.compensating_variation;
            total_delta_tariff_revenue += iw.delta_tariff_revenue;
            total_delta_ad_cvd_revenue += iw.delta_ad_cvd_revenue;
            total_delta_cbam_revenue += iw.delta_cbam_revenue;
            total_delta_trq_rent += iw.delta_trq_rent;
            total_domestic_ps_change += iw.domestic_producer_surplus_change;
        }
        for ew in &sec.exporter_welfare {
            total_exporter_ps_change += ew.producer_surplus_change;
        }
    }

    Ok(PortfolioSolution {
        sectors: final_sectors,
        total_base_value_cif,
        total_new_value_cif,
        total_trade_creation_value,
        total_trade_diversion_value,
        total_equivalent_variation,
        total_compensating_variation,
        total_delta_tariff_revenue,
        total_delta_ad_cvd_revenue,
        total_delta_cbam_revenue,
        total_delta_trq_rent,
        total_exporter_ps_change,
        total_domestic_ps_change,
        total_global_welfare_change,
        max_market_clearing_residual,
    })
}

/// Single-beneficiary SMART tariff cut at fixed world prices. Imports
/// and effects use world-price values. Elasticities are positive magnitudes.
#[derive(Clone, Copy, Debug)]
pub struct SmartCut {
    /// Baseline imports from the beneficiary.
    pub imports: f64,
    /// Baseline imports from all competing foreign suppliers.
    pub competitors: f64,
    /// Initial ad valorem rate as a fraction.
    pub initial: f64,
    /// Preferential rate as a fraction.
    pub preferential: f64,
    /// Absolute own-price elasticity.
    pub demand: f64,
    /// Absolute substitution elasticity.
    pub substitution: f64,
}

/// Direct and offsetting sourcing effects of a preferential tariff cut.
#[derive(Clone, Copy, Debug)]
pub struct SmartEffects {
    /// World Bank Explaining SMART, equation 7.
    pub creation: f64,
    /// Diversion capped by competitors' imports, equation 13.
    pub diversion_capped: f64,
    /// Smoothly constrained diversion, equation 14.
    pub diversion_smooth: f64,
}

impl SmartCut {
    /// Calculate both alternative diversion conventions without double counting.
    pub fn solve(self) -> Result<SmartEffects, TrqrooError> {
        let Self {
            imports,
            competitors,
            initial,
            preferential,
            demand,
            substitution,
        } = self;
        if [
            imports,
            competitors,
            initial,
            preferential,
            demand,
            substitution,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
            || preferential > initial
            || imports + competitors == 0.0
        {
            return Err(TrqrooError::InvalidInput(
                "expected nonnegative SMART values, positive market and a tariff cut".into(),
            ));
        }
        let cut = (initial - preferential) / (1.0 + initial);
        let pressure = imports * cut * substitution;
        let total = imports + competitors;
        let creation = imports * cut * demand;
        if !creation.is_finite() || !(pressure + total).is_finite() {
            return Err(TrqrooError::InvalidInput(
                "SMART values exceed numeric range".into(),
            ));
        }
        Ok(SmartEffects {
            creation,
            diversion_capped: competitors * (pressure / total).min(1.0),
            diversion_smooth: competitors * (pressure / (total + pressure)),
        })
    }
}
