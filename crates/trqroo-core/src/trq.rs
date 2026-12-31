//! 3-Regime Tariff-Rate Quota (TRQ) Mixed Complementarity Problem (MCP) solver,
//! multi-bilateral Fischer-Burmeister MCP solver, rent allocation models, and
//! endogenous fill-rate MLE estimation.

use crate::linalg::{norm_cdf, norm_pdf, solve_in_place};
use crate::TrqrooError;

/// Import demand functional form for single-market TRQ equilibrium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DemandSpec {
    /// Constant-elasticity demand `D(p) = scale * p^(-elasticity)` with `elasticity > 0`.
    IsoElastic {
        /// Demand scale parameter `A > 0`.
        scale: f64,
        /// Positive price elasticity magnitude `sigma > 0` (`d ln D / d ln p = -sigma`).
        elasticity: f64,
    },
    /// Linear demand `D(p) = max(0, intercept - slope * p)` with `slope > 0`.
    Linear {
        /// Choke quantity `a > 0`.
        intercept: f64,
        /// Slope `b > 0`.
        slope: f64,
    },
    /// Semi-log demand `D(p) = scale * exp(-slope * p)` with `slope > 0`.
    SemiLog {
        /// Intercept scale `A > 0`.
        scale: f64,
        /// Decay slope `b > 0`.
        slope: f64,
    },
}

impl DemandSpec {
    /// Evaluate quantity demanded at price `p > 0`.
    pub fn quantity(&self, p: f64) -> Result<f64, TrqrooError> {
        if !p.is_finite() || p <= 0.0 {
            return Err(TrqrooError::InvalidInput(format!(
                "price must be finite and > 0, got {p}"
            )));
        }
        match *self {
            Self::IsoElastic { scale, elasticity } => Ok(scale * p.powf(-elasticity)),
            Self::Linear { intercept, slope } => Ok((intercept - slope * p).max(0.0)),
            Self::SemiLog { scale, slope } => Ok(scale * (-slope * p).exp()),
        }
    }

    /// Evaluate inverse demand `p = D^{-1}(q)` for `q > 0`.
    pub fn inverse_price(&self, q: f64) -> Result<f64, TrqrooError> {
        if !q.is_finite() || q <= 0.0 {
            return Err(TrqrooError::InvalidInput(format!(
                "quantity must be finite and > 0, got {q}"
            )));
        }
        match *self {
            Self::IsoElastic { scale, elasticity } => {
                if scale <= 0.0 || elasticity <= 0.0 {
                    return Err(TrqrooError::InvalidInput(
                        "IsoElastic demand requires scale > 0 and elasticity > 0".to_string(),
                    ));
                }
                Ok((q / scale).powf(-1.0 / elasticity))
            }
            Self::Linear { intercept, slope } => {
                if slope <= 0.0 || q >= intercept {
                    return Err(TrqrooError::InvalidInput(
                        "linear inverse demand infeasible for q >= intercept".to_string(),
                    ));
                }
                Ok((intercept - q) / slope)
            }
            Self::SemiLog { scale, slope } => {
                if slope <= 0.0 || q >= scale {
                    return Err(TrqrooError::InvalidInput(
                        "semi-log inverse demand infeasible for q >= scale".to_string(),
                    ));
                }
                Ok(-(q / scale).ln() / slope)
            }
        }
    }

    /// Integrate `D(p)` between `p_low` and `p_high` (`p_high >= p_low > 0`).
    pub fn integral_between(&self, p_low: f64, p_high: f64) -> Result<f64, TrqrooError> {
        if p_low <= 0.0 || p_high < p_low || !p_low.is_finite() || !p_high.is_finite() {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid integration bounds [{p_low}, {p_high}]"
            )));
        }
        match *self {
            Self::IsoElastic { scale, elasticity } => {
                let one_minus_s = 1.0 - elasticity;
                if one_minus_s.abs() < 1e-8 {
                    let ln_ratio = (p_high / p_low).ln();
                    let mid = 0.5 * (p_high.ln() + p_low.ln());
                    let corr = 1.0 + one_minus_s * mid;
                    Ok(scale * ln_ratio * corr)
                } else {
                    Ok(scale * (p_high.powf(one_minus_s) - p_low.powf(one_minus_s)) / one_minus_s)
                }
            }
            Self::Linear { intercept, slope } => {
                let choke = intercept / slope;
                let hi = p_high.min(choke);
                let lo = p_low.min(choke);
                if hi <= lo {
                    Ok(0.0)
                } else {
                    Ok(intercept * (hi - lo) - 0.5 * slope * (hi * hi - lo * lo))
                }
            }
            Self::SemiLog { scale, slope } => {
                Ok((scale / slope) * ((-slope * p_low).exp() - (-slope * p_high).exp()))
            }
        }
    }

    fn validate(&self) -> Result<(), TrqrooError> {
        match *self {
            Self::IsoElastic { scale, elasticity } => {
                if !scale.is_finite()
                    || scale <= 0.0
                    || !elasticity.is_finite()
                    || elasticity <= 0.0
                {
                    return Err(TrqrooError::InvalidInput(
                        "IsoElastic demand requires finite scale > 0 and elasticity > 0"
                            .to_string(),
                    ));
                }
            }
            Self::Linear { intercept, slope } => {
                if !intercept.is_finite() || intercept <= 0.0 || !slope.is_finite() || slope <= 0.0
                {
                    return Err(TrqrooError::InvalidInput(
                        "Linear demand requires finite intercept > 0 and slope > 0".to_string(),
                    ));
                }
            }
            Self::SemiLog { scale, slope } => {
                if !scale.is_finite() || scale <= 0.0 || !slope.is_finite() || slope <= 0.0 {
                    return Err(TrqrooError::InvalidInput(
                        "SemiLog demand requires finite scale > 0 and slope > 0".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Export supply specification for single-market TRQ equilibrium.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SupplySpec {
    /// Small open economy facing fixed world price `p^w`.
    PerfectlyElastic {
        /// Exogenous border CIF/world price `p^w > 0`.
        world_price: f64,
    },
    /// Finite upward-sloping export supply `S(p^w) = scale * (p^w)^elasticity`.
    IsoElastic {
        /// Supply scale `B > 0`.
        scale: f64,
        /// Supply elasticity `eta > 0`.
        elasticity: f64,
    },
}

impl SupplySpec {
    fn validate(&self) -> Result<(), TrqrooError> {
        match *self {
            Self::PerfectlyElastic { world_price } => {
                if !world_price.is_finite() || world_price <= 0.0 {
                    return Err(TrqrooError::InvalidInput(
                        "world_price must be finite and > 0".to_string(),
                    ));
                }
            }
            Self::IsoElastic { scale, elasticity } => {
                if !scale.is_finite()
                    || scale <= 0.0
                    || !elasticity.is_finite()
                    || elasticity <= 0.0
                {
                    return Err(TrqrooError::InvalidInput(
                        "IsoElastic supply requires finite scale > 0 and elasticity > 0"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn quantity(&self, pw: f64) -> Option<f64> {
        match *self {
            Self::PerfectlyElastic { .. } => None,
            Self::IsoElastic { scale, elasticity } => Some(scale * pw.powf(elasticity)),
        }
    }

    fn inverse_price(&self, q: f64) -> Result<f64, TrqrooError> {
        match *self {
            Self::PerfectlyElastic { world_price } => Ok(world_price),
            Self::IsoElastic { scale, elasticity } => {
                if q <= 0.0 {
                    return Err(TrqrooError::InvalidInput(
                        "supply inverse_price requires q > 0".to_string(),
                    ));
                }
                Ok((q / scale).powf(1.0 / elasticity))
            }
        }
    }
}

/// Quota rent allocation mechanism and administrative friction parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RentAllocation {
    /// License-on-demand (first-come or pro-rata) with per-unit application cost and dissipation share.
    LicenseOnDemand {
        /// Per-unit administrative / queuing cost incurred on in-quota imports `>= 0`.
        admin_cost_per_unit: f64,
        /// Fraction of shadow quota rent dissipated via rent-seeking `[0, 1]`.
        dissipation_share: f64,
    },
    /// Competitive quota auction where government captures rent net of auction fees.
    Auctioned {
        /// Fraction of auctioned rent absorbed by auction administration `[0, 1]`.
        auction_fee_rate: f64,
    },
    /// Historical-share grandfathering where incumbent quota holders capture rent and may hoard quota.
    HistoricalShare {
        /// Share of quota rent captured by exporters `[0, 1]` (remainder goes to importers).
        exporter_rent_share: f64,
        /// Fraction of nominal quota unutilized due to non-transferable historical licenses `[0, 1)`.
        hoarding_loss_rate: f64,
    },
}

impl RentAllocation {
    fn validate(&self) -> Result<(), TrqrooError> {
        match *self {
            Self::LicenseOnDemand {
                admin_cost_per_unit,
                dissipation_share,
            } => {
                if !admin_cost_per_unit.is_finite()
                    || admin_cost_per_unit < 0.0
                    || !dissipation_share.is_finite()
                    || !(0.0..=1.0).contains(&dissipation_share)
                {
                    return Err(TrqrooError::InvalidInput(
                        "LicenseOnDemand requires admin_cost >= 0 and dissipation_share in [0, 1]"
                            .to_string(),
                    ));
                }
            }
            Self::Auctioned { auction_fee_rate } => {
                if !auction_fee_rate.is_finite() || !(0.0..=1.0).contains(&auction_fee_rate) {
                    return Err(TrqrooError::InvalidInput(
                        "Auctioned requires auction_fee_rate in [0, 1]".to_string(),
                    ));
                }
            }
            Self::HistoricalShare {
                exporter_rent_share,
                hoarding_loss_rate,
            } => {
                if !exporter_rent_share.is_finite()
                    || !(0.0..=1.0).contains(&exporter_rent_share)
                    || !hoarding_loss_rate.is_finite()
                    || !(0.0..1.0).contains(&hoarding_loss_rate)
                {
                    return Err(TrqrooError::InvalidInput(
                        "HistoricalShare requires exporter_rent_share in [0, 1] and hoarding_loss_rate in [0, 1)"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Complete specification of a 3-regime Tariff-Rate Quota (TRQ) problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrqSpec {
    /// Statutory quota volume `Q > 0`.
    pub quota_volume: f64,
    /// In-quota ad-valorem tariff `t1 >= 0`.
    pub in_quota_ad_valorem: f64,
    /// In-quota specific tariff `s1 >= 0`.
    pub in_quota_specific: f64,
    /// Over-quota ad-valorem tariff `t2 >= t1`.
    pub over_quota_ad_valorem: f64,
    /// Over-quota specific tariff `s2 >= s1`.
    pub over_quota_specific: f64,
    /// Import demand specification.
    pub demand: DemandSpec,
    /// Export supply specification.
    pub supply: SupplySpec,
    /// Quota rent allocation mechanism.
    pub rent_allocation: RentAllocation,
}

/// Active TRQ equilibrium regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrqRegime {
    /// Regime 1: Imports strictly below effective quota (`M1 < Q_eff`, `M2 = 0`, `mu = 0`).
    UnderFill = 1,
    /// Regime 2: Quota binds exactly (`M1 = Q_eff`, `M2 = 0`, `0 <= mu <= p2 - p1`).
    BindingQuota = 2,
    /// Regime 3: Over-quota imports active (`M1 = Q_eff`, `M2 > 0`, `mu = p2 - p1`).
    OverQuota = 3,
}

/// Solution and welfare/rent decomposition for a single-market TRQ MCP.
#[derive(Debug, Clone, PartialEq)]
pub struct TrqSolution {
    /// Active equilibrium regime (1 = UnderFill, 2 = BindingQuota, 3 = OverQuota).
    pub regime: TrqRegime,
    /// Effective quota cap after any historical-share hoarding loss.
    pub effective_quota: f64,
    /// Equilibrium in-quota import volume `M1`.
    pub in_quota_volume: f64,
    /// Equilibrium over-quota import volume `M2`.
    pub over_quota_volume: f64,
    /// Total equilibrium imports `M1 + M2`.
    pub total_imports: f64,
    /// Statutory fill rate `M1 / quota_volume`.
    pub fill_rate: f64,
    /// Equilibrium world/CIF border price `p^w`.
    pub world_price: f64,
    /// Effective in-quota landed cost (before quota rent).
    pub in_quota_landed_price: f64,
    /// Over-quota landed cost.
    pub over_quota_landed_price: f64,
    /// Equilibrium domestic landed price `p^d`.
    pub domestic_price: f64,
    /// Per-unit shadow quota rent `mu >= 0`.
    pub shadow_quota_rent: f64,
    /// Ad-valorem equivalent of shadow quota rent `mu / p^w`.
    pub rent_ad_valorem_equiv: f64,
    /// Total gross quota rent `mu * M1`.
    pub total_quota_rent: f64,
    /// Government customs tariff revenue `M1*(pw*t1 + s1) + M2*(pw*t2 + s2)`.
    pub government_tariff_revenue: f64,
    /// Government quota auction revenue.
    pub auction_revenue: f64,
    /// Quota rent captured by foreign exporters.
    pub exporter_rent_captured: f64,
    /// Quota rent captured by domestic importers.
    pub importer_rent_captured: f64,
    /// Rent dissipated via administration or auction fees (plus LOD admin cost).
    pub dissipated_rent: f64,
    /// Consumer surplus gain relative to a uniform over-quota tariff (`\int_{p_d}^{p_2} D(p) dp`).
    pub consumer_surplus_vs_overquota: f64,
    /// Exporter producer surplus (`\int_0^{pw} S(u) du`, 0 if perfectly elastic).
    pub producer_surplus: f64,
    /// Maximum KKT complementarity / market-clearing residual across all MCP equations.
    pub kkt_residual: f64,
}

fn solve_1d_market_clearing(
    demand: &DemandSpec,
    supply: &SupplySpec,
    t: f64,
    s_eff: f64,
) -> Result<(f64, f64, f64), TrqrooError> {
    match *supply {
        SupplySpec::PerfectlyElastic { world_price } => {
            let p_d = world_price * (1.0 + t) + s_eff;
            let q = demand.quantity(p_d)?;
            Ok((world_price, p_d, q))
        }
        SupplySpec::IsoElastic { scale, elasticity } => {
            if let DemandSpec::Linear { intercept, slope } = *demand {
                if slope * s_eff >= intercept {
                    return Ok((0.0, s_eff, 0.0));
                }
            }
            if let DemandSpec::IsoElastic {
                scale: a,
                elasticity: sigma,
            } = *demand
            {
                if s_eff == 0.0 {
                    let pw =
                        ((a.ln() - scale.ln() - sigma * t.ln_1p()) / (sigma + elasticity)).exp();
                    let pd = pw * (1.0 + t);
                    return Ok((pw, pd, demand.quantity(pd)?));
                }
            }
            // Solve f(pw) = D(pw*(1+t) + s_eff) - scale * pw^elasticity = 0 on (0, inf)
            let eval_excess = |pw: f64| -> Result<f64, TrqrooError> {
                let p_d = pw * (1.0 + t) + s_eff;
                let d = demand.quantity(p_d)?;
                let sup = scale * pw.powf(elasticity);
                Ok(d - sup)
            };

            let mut lo = 1e-8_f64;
            while eval_excess(lo)? < 0.0 && lo > 1e-18 {
                lo *= 0.1;
            }
            let mut hi = 1.0_f64;
            for _ in 0..80 {
                if eval_excess(hi)? <= 0.0 {
                    break;
                }
                hi *= 2.0;
            }
            if eval_excess(lo)? < 0.0 || eval_excess(hi)? > 0.0 {
                return Err(TrqrooError::ConvergenceFailure {
                    solver: "trq_1d_bracket",
                    iterations: 80,
                    residual: eval_excess(hi)?.abs(),
                });
            }

            // Safeguarded Newton-bisection in log-price space
            let mut x = 0.5 * (lo.ln() + hi.ln());
            for _ in 0..100 {
                let pw = x.exp();
                let f = eval_excess(pw)?;
                if f.abs() < 1e-13 * (1.0 + scale * pw.powf(elasticity)) {
                    let p_d = pw * (1.0 + t) + s_eff;
                    let q = demand.quantity(p_d)?;
                    return Ok((pw, p_d, q));
                }
                if f > 0.0 {
                    lo = pw;
                } else {
                    hi = pw;
                }
                let pd = pw * (1.0 + t) + s_eff;
                let q = demand.quantity(pd)?;
                let slope = match *demand {
                    DemandSpec::IsoElastic {
                        elasticity: sigma, ..
                    } => -sigma * q / pd,
                    DemandSpec::Linear { slope, .. } => {
                        if q > 0.0 {
                            -slope
                        } else {
                            0.0
                        }
                    }
                    DemandSpec::SemiLog { slope, .. } => -slope * q,
                };
                let df_dx = slope * pw * (1.0 + t) - elasticity * scale * pw.powf(elasticity);
                let mut x_next = if df_dx.abs() > 1e-15 {
                    x - f / df_dx
                } else {
                    0.5 * (lo.ln() + hi.ln())
                };
                if x_next <= lo.ln() || x_next >= hi.ln() || !x_next.is_finite() {
                    x_next = 0.5 * (lo.ln() + hi.ln());
                }
                x = x_next;
            }
            let pw = 0.5 * (lo + hi);
            let p_d = pw * (1.0 + t) + s_eff;
            let q = demand.quantity(p_d)?;
            Ok((pw, p_d, q))
        }
    }
}

/// Solve a single-market 3-regime TRQ Mixed Complementarity Problem (MCP) to machine precision.
pub fn solve_trq_mcp(spec: &TrqSpec) -> Result<TrqSolution, TrqrooError> {
    if !spec.quota_volume.is_finite() || spec.quota_volume <= 0.0 {
        return Err(TrqrooError::InvalidInput(
            "quota_volume must be finite and > 0".to_string(),
        ));
    }
    if !spec.in_quota_ad_valorem.is_finite()
        || spec.in_quota_ad_valorem < 0.0
        || !spec.in_quota_specific.is_finite()
        || spec.in_quota_specific < 0.0
        || !spec.over_quota_ad_valorem.is_finite()
        || spec.over_quota_ad_valorem < 0.0
        || !spec.over_quota_specific.is_finite()
        || spec.over_quota_specific < 0.0
    {
        return Err(TrqrooError::InvalidInput(
            "tariffs must be finite and non-negative".to_string(),
        ));
    }
    spec.demand.validate()?;
    spec.supply.validate()?;
    spec.rent_allocation.validate()?;

    let q_eff = match spec.rent_allocation {
        RentAllocation::HistoricalShare {
            hoarding_loss_rate, ..
        } => spec.quota_volume * (1.0 - hoarding_loss_rate),
        _ => spec.quota_volume,
    };

    let admin_cost = match spec.rent_allocation {
        RentAllocation::LicenseOnDemand {
            admin_cost_per_unit,
            ..
        } => admin_cost_per_unit,
        _ => 0.0,
    };
    let s1_eff = spec.in_quota_specific + admin_cost;

    // Candidate Regime 1: under-fill using in-quota tariff
    let (pw1, pd1, d1) =
        solve_1d_market_clearing(&spec.demand, &spec.supply, spec.in_quota_ad_valorem, s1_eff)?;

    // Check if effective in-quota price actually exceeds over-quota price (degenerate inverted TRQ)
    let p2_at_pw1 = pw1 * (1.0 + spec.over_quota_ad_valorem) + spec.over_quota_specific;
    let (regime, pw, p1_eff, p2, pd, m1, m2, mu) = if pd1 > p2_at_pw1 + 1e-12 {
        // Admin cost makes in-quota costlier than over-quota; all imports flow over-quota
        let (pw3, pd3, d3) = solve_1d_market_clearing(
            &spec.demand,
            &spec.supply,
            spec.over_quota_ad_valorem,
            spec.over_quota_specific,
        )?;
        let p1_e = pw3 * (1.0 + spec.in_quota_ad_valorem) + s1_eff;
        (TrqRegime::OverQuota, pw3, p1_e, pd3, pd3, 0.0, d3, 0.0)
    } else if d1 < q_eff - 1e-12 {
        // Regime 1: Under-fill
        (TrqRegime::UnderFill, pw1, pd1, p2_at_pw1, pd1, d1, 0.0, 0.0)
    } else {
        // Check Regime 3: over-quota imports active
        let (pw3, pd3, d3) = solve_1d_market_clearing(
            &spec.demand,
            &spec.supply,
            spec.over_quota_ad_valorem,
            spec.over_quota_specific,
        )?;
        let p1_at_pw3 = pw3 * (1.0 + spec.in_quota_ad_valorem) + s1_eff;
        if d3 > q_eff + 1e-12 && pd3 >= p1_at_pw3 - 1e-12 {
            // Regime 3: Over-quota
            let mu3 = (pd3 - p1_at_pw3).max(0.0);
            (
                TrqRegime::OverQuota,
                pw3,
                p1_at_pw3,
                pd3,
                pd3,
                q_eff,
                d3 - q_eff,
                mu3,
            )
        } else {
            // Regime 2: Binding quota M1 = q_eff, M2 = 0
            let pw2 = match spec.supply {
                SupplySpec::PerfectlyElastic { world_price } => world_price,
                SupplySpec::IsoElastic { .. } => spec.supply.inverse_price(q_eff)?,
            };
            let pd2 = spec.demand.inverse_price(q_eff)?;
            let p1_at_pw2 = pw2 * (1.0 + spec.in_quota_ad_valorem) + s1_eff;
            let p2_at_pw2 = pw2 * (1.0 + spec.over_quota_ad_valorem) + spec.over_quota_specific;
            let mu2 = (pd2 - p1_at_pw2).max(0.0);
            (
                TrqRegime::BindingQuota,
                pw2,
                p1_at_pw2,
                p2_at_pw2,
                pd2,
                q_eff,
                0.0,
                mu2,
            )
        }
    };

    let total_imports = m1 + m2;
    let fill_rate = (m1 / spec.quota_volume).clamp(0.0, 1.0);
    let total_quota_rent = mu * m1;

    let (auction_revenue, exporter_rent_captured, importer_rent_captured, dissipated_rent) =
        match spec.rent_allocation {
            RentAllocation::LicenseOnDemand {
                admin_cost_per_unit,
                dissipation_share,
            } => {
                let diss = total_quota_rent * dissipation_share + admin_cost_per_unit * m1;
                let imp = total_quota_rent * (1.0 - dissipation_share);
                (0.0, 0.0, imp, diss)
            }
            RentAllocation::Auctioned { auction_fee_rate } => (
                total_quota_rent * (1.0 - auction_fee_rate),
                0.0,
                0.0,
                total_quota_rent * auction_fee_rate,
            ),
            RentAllocation::HistoricalShare {
                exporter_rent_share,
                ..
            } => (
                0.0,
                total_quota_rent * exporter_rent_share,
                total_quota_rent * (1.0 - exporter_rent_share),
                0.0,
            ),
        };

    let government_tariff_revenue = m1 * (pw * spec.in_quota_ad_valorem + spec.in_quota_specific)
        + m2 * (pw * spec.over_quota_ad_valorem + spec.over_quota_specific);

    let cs_vs_overquota = if p2 > pd {
        spec.demand.integral_between(pd, p2)?
    } else {
        0.0
    };

    let producer_surplus = match spec.supply {
        SupplySpec::PerfectlyElastic { .. } => 0.0,
        SupplySpec::IsoElastic { scale, elasticity } => {
            scale * pw.powf(elasticity + 1.0) / (elasticity + 1.0)
        }
    };

    // Exact KKT complementarity residuals
    let r1 = (mu.min(q_eff - m1)).abs();
    let r2 = (m1.min((p1_eff + mu) - pd)).abs();
    let r3 = (m2.min(p2 - pd)).abs();
    let r4 = (total_imports - spec.demand.quantity(pd)?).abs();
    let r5 = match spec.supply.quantity(pw) {
        Some(s_qty) => (total_imports - s_qty).abs(),
        None => 0.0,
    };
    let kkt_residual = r1.max(r2).max(r3).max(r4).max(r5);

    Ok(TrqSolution {
        regime,
        effective_quota: q_eff,
        in_quota_volume: m1,
        over_quota_volume: m2,
        total_imports,
        fill_rate,
        world_price: pw,
        in_quota_landed_price: p1_eff,
        over_quota_landed_price: p2,
        domestic_price: pd,
        shadow_quota_rent: mu,
        rent_ad_valorem_equiv: if pw > 0.0 { mu / pw } else { 0.0 },
        total_quota_rent,
        government_tariff_revenue,
        auction_revenue,
        exporter_rent_captured,
        importer_rent_captured,
        dissipated_rent,
        consumer_surplus_vs_overquota: cs_vs_overquota,
        producer_surplus,
        kkt_residual,
    })
}

/// Exporter specification for multi-bilateral coupled TRQ MCP equilibrium.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTrqExporter {
    /// Baseline CIF/landed reference quantity `q0_i > 0`.
    pub base_quantity: f64,
    /// Baseline world/border price `pw0_i > 0`.
    pub base_world_price: f64,
    /// Export supply elasticity `eta_i > 0` (`f64::INFINITY` for perfectly elastic).
    pub supply_elasticity: f64,
    /// In-quota ad-valorem tariff `t1_i >= 0`.
    pub in_quota_ad_valorem: f64,
    /// In-quota specific tariff `s1_i >= 0`.
    pub in_quota_specific: f64,
    /// Over-quota ad-valorem tariff `t2_i >= t1_i`.
    pub over_quota_ad_valorem: f64,
    /// Over-quota specific tariff `s2_i >= s1_i`.
    pub over_quota_specific: f64,
    /// Optional bilateral quota `Q_i > 0`.
    pub bilateral_quota: Option<f64>,
    /// Whether this exporter draws against the global/shared TRQ.
    pub shares_global_quota: bool,
}

/// Multi-bilateral Armington-coupled TRQ specification.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTrqSpec {
    /// Armington substitution elasticity across exporters `sigma > 0`.
    pub armington_sigma: f64,
    /// Aggregate composite import demand elasticity `epsilon <= 0`.
    pub composite_demand_elasticity: f64,
    /// Optional global TRQ volume shared across exporters with `shares_global_quota == true`.
    pub global_quota: Option<f64>,
    /// Exporters participating in the import market.
    pub exporters: Vec<MultiTrqExporter>,
}

/// Per-exporter output from multi-bilateral TRQ MCP solver.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTrqExporterSolution {
    /// Equilibrium world/FOB price `p^w_i`.
    pub world_price: f64,
    /// Equilibrium domestic landed price `p^d_i`.
    pub domestic_price: f64,
    /// Equilibrium in-quota volume `m1_i`.
    pub in_quota_volume: f64,
    /// Equilibrium over-quota volume `m2_i`.
    pub over_quota_volume: f64,
    /// Bilateral shadow quota rent `mu_i`.
    pub bilateral_shadow_rent: f64,
    /// Active regime for exporter `i`.
    pub regime: TrqRegime,
}

/// Solution to a coupled multi-bilateral TRQ Mixed Complementarity Problem.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiTrqSolution {
    /// Per-exporter equilibrium results.
    pub exporters: Vec<MultiTrqExporterSolution>,
    /// Global shared TRQ shadow rent `mu_global` (`0.0` if no global quota or non-binding).
    pub global_shadow_rent: f64,
    /// Armington composite import price index `P^M`.
    pub composite_price_index: f64,
    /// Maximum KKT / Fischer-Burmeister MCP residual.
    pub max_kkt_residual: f64,
}

#[inline]
fn fb_smoothed(a: f64, b: f64, eps: f64) -> f64 {
    a.hypot(b).hypot(eps) - a - b
}

/// Solve a coupled multi-bilateral Armington TRQ MCP using homotopy Fischer-Burmeister Semismooth Newton.
pub fn solve_multi_trq_mcp(spec: &MultiTrqSpec) -> Result<MultiTrqSolution, TrqrooError> {
    let n = spec.exporters.len();
    if n == 0 {
        return Err(TrqrooError::InvalidInput(
            "MultiTrqSpec requires at least one exporter".to_string(),
        ));
    }
    if !spec.armington_sigma.is_finite() || spec.armington_sigma <= 0.0 {
        return Err(TrqrooError::InvalidInput(
            "armington_sigma must be finite and > 0".to_string(),
        ));
    }
    if !spec.composite_demand_elasticity.is_finite() || spec.composite_demand_elasticity > 0.0 {
        return Err(TrqrooError::InvalidInput(
            "composite_demand_elasticity must be finite and <= 0".to_string(),
        ));
    }
    if let Some(gq) = spec.global_quota {
        if !gq.is_finite() || gq <= 0.0 {
            return Err(TrqrooError::InvalidInput(
                "global_quota must be finite and > 0".to_string(),
            ));
        }
    }

    // Calibrate Armington baseline at in-quota reference prices
    let mut pd0 = Vec::with_capacity(n);
    let mut shares = Vec::with_capacity(n);
    let mut e0 = 0.0;
    for (idx, ex) in spec.exporters.iter().enumerate() {
        if !ex.base_quantity.is_finite()
            || ex.base_quantity <= 0.0
            || !ex.base_world_price.is_finite()
            || ex.base_world_price <= 0.0
            || ex.supply_elasticity.is_nan()
            || ex
                .bilateral_quota
                .is_some_and(|q| !q.is_finite() || q < 0.0)
            || [
                ex.in_quota_ad_valorem,
                ex.over_quota_ad_valorem,
                ex.in_quota_specific,
                ex.over_quota_specific,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || ex.supply_elasticity <= 0.0
        {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid exporter parameters at index {idx}"
            )));
        }
        let p0 = ex.base_world_price * (1.0 + ex.in_quota_ad_valorem) + ex.in_quota_specific;
        pd0.push(p0);
        let val = p0 * ex.base_quantity;
        shares.push(val);
        e0 += val;
    }
    for s in &mut shares {
        *s /= e0;
    }

    let has_global = spec.global_quota.is_some();
    let global_cap = spec.global_quota.unwrap_or(0.0);

    // State vector layout per exporter i (stride 5):
    // 0: pw_i, 1: pd_i, 2: m1_i, 3: m2_i, 4: mu_i
    // plus optional last element: mu_global
    let dim = 5 * n + usize::from(has_global);
    let mut x = vec![0.0; dim];
    for (i, ex) in spec.exporters.iter().enumerate() {
        x[5 * i] = ex.base_world_price;
        x[5 * i + 1] = pd0[i];
        let q_guess = ex
            .bilateral_quota
            .unwrap_or(ex.base_quantity)
            .min(ex.base_quantity);
        x[5 * i + 2] = q_guess;
        x[5 * i + 3] = (ex.base_quantity - q_guess).max(0.0);
        x[5 * i + 4] = 0.0;
    }
    if has_global {
        x[5 * n] = 0.0;
    }

    let eval_residual = |state: &[f64],
                         eps: f64,
                         f: &mut [f64],
                         mut jac: Option<&mut [f64]>|
     -> Result<f64, TrqrooError> {
        let gradient = |a: f64, b: f64| {
            let r = a.hypot(b).hypot(eps);
            if r == 0.0 {
                (-1.0, -1.0)
            } else {
                (a / r - 1.0, b / r - 1.0)
            }
        };
        if let Some(j) = jac.as_deref_mut() {
            j.fill(0.0);
        }
        let mu_g = if has_global { state[5 * n] } else { 0.0 };
        let sigma = spec.armington_sigma;
        let eps_agg = spec.composite_demand_elasticity;

        // Compute Armington composite index P^M
        let pm = if (sigma - 1.0).abs() < 1e-8 {
            let mut log_sum = 0.0;
            for i in 0..n {
                let p_i = state[5 * i + 1].max(1e-12);
                log_sum += shares[i] * (p_i / pd0[i]).ln();
            }
            log_sum.exp()
        } else {
            let mut agg = 0.0;
            for i in 0..n {
                let p_i = state[5 * i + 1].max(1e-12);
                agg += shares[i] * (p_i / pd0[i]).powf(1.0 - sigma);
            }
            agg.powf(1.0 / (1.0 - sigma))
        };

        let mut global_m1_sum = 0.0;

        for (i, ex) in spec.exporters.iter().enumerate() {
            let pw = state[5 * i].max(1e-12);
            let pd = state[5 * i + 1].max(1e-12);
            let m1 = state[5 * i + 2];
            let m2 = state[5 * i + 3];
            let mu = state[5 * i + 4];

            let d_i = ex.base_quantity * (pd / pd0[i]).powf(-sigma) * pm.powf(sigma + eps_agg);
            let p1 = pw * (1.0 + ex.in_quota_ad_valorem) + ex.in_quota_specific;
            let p2 = pw * (1.0 + ex.over_quota_ad_valorem) + ex.over_quota_specific;

            // Eq 0: Supply clearing
            f[5 * i] = if ex.supply_elasticity.is_finite() {
                let s_i = ex.base_quantity * (pw / ex.base_world_price).powf(ex.supply_elasticity);
                (m1 + m2) - s_i
            } else {
                pw - ex.base_world_price
            };

            // Eq 1: Demand clearing
            f[5 * i + 1] = (m1 + m2) - d_i;

            // Eq 2: In-quota arbitrage complementarity
            let g_in = p1 + mu + if ex.shares_global_quota { mu_g } else { 0.0 } - pd;
            f[5 * i + 2] = fb_smoothed(m1, g_in, eps);

            // Eq 3: Over-quota arbitrage complementarity
            let g_over = p2 - pd;
            f[5 * i + 3] = fb_smoothed(m2, g_over, eps);

            // Eq 4: Bilateral quota complementarity
            if let Some(q_bi) = ex.bilateral_quota {
                f[5 * i + 4] = fb_smoothed(mu, q_bi - m1, eps);
            } else {
                f[5 * i + 4] = mu;
            }

            if let Some(j) = jac.as_deref_mut() {
                let k = 5 * i;
                let at = |r: usize, c: usize| (k + r) * dim + k + c;
                if ex.supply_elasticity.is_finite() {
                    j[at(0, 0)] = -ex.supply_elasticity * (m1 + m2 - f[k]) / pw;
                    j[at(0, 2)] = 1.0;
                    j[at(0, 3)] = 1.0;
                } else {
                    j[at(0, 0)] = 1.0;
                }
                j[at(1, 2)] = 1.0;
                j[at(1, 3)] = 1.0;
                for h in 0..n {
                    let ph = state[5 * h + 1];
                    let share = if (sigma - 1.0).abs() < 1e-8 {
                        shares[h]
                    } else {
                        shares[h] * (ph / pd0[h] / pm).powf(1.0 - sigma)
                    };
                    j[(k + 1) * dim + 5 * h + 1] = -d_i * (sigma + eps_agg) * share / ph;
                }
                j[at(1, 1)] += d_i * sigma / pd;
                let (a, b) = gradient(m1, g_in);
                j[at(2, 0)] = b * (1.0 + ex.in_quota_ad_valorem);
                j[at(2, 1)] = -b;
                j[at(2, 2)] = a;
                j[at(2, 4)] = b;
                if has_global && ex.shares_global_quota {
                    j[(k + 2) * dim + 5 * n] = b;
                }
                let (a, b) = gradient(m2, g_over);
                j[at(3, 0)] = b * (1.0 + ex.over_quota_ad_valorem);
                j[at(3, 1)] = -b;
                j[at(3, 3)] = a;
                if let Some(q) = ex.bilateral_quota {
                    let (a, b) = gradient(mu, q - m1);
                    j[at(4, 4)] = a;
                    j[at(4, 2)] = -b;
                } else {
                    j[at(4, 4)] = 1.0;
                }
            }
            if ex.shares_global_quota {
                global_m1_sum += m1;
            }
        }

        if has_global {
            f[5 * n] = fb_smoothed(mu_g, global_cap - global_m1_sum, eps);
            if let Some(j) = jac {
                let (a, b) = gradient(mu_g, global_cap - global_m1_sum);
                j[dim * dim - 1] = a;
                for (i, ex) in spec.exporters.iter().enumerate() {
                    if ex.shares_global_quota {
                        j[5 * n * dim + 5 * i + 2] = -b;
                    }
                }
            }
        }
        if !pm.is_finite() || f.iter().any(|x| !x.is_finite()) {
            return Err(TrqrooError::InvalidInput(
                "nonfinite multi-TRQ residual".into(),
            ));
        }
        Ok(pm)
    };

    // Homotopy continuation on Fischer-Burmeister smoothing epsilon
    let eps_schedule = [1e-3, 1e-5, 1e-8, 0.0];

    let mut jac = vec![0.0; dim * dim];
    let mut f = vec![0.0; dim];
    let mut fc = f.clone();
    let mut step = f.clone();
    let mut cand = f.clone();
    for &eps in &eps_schedule {
        for _iter in 0..80 {
            eval_residual(&x, eps, &mut f, Some(&mut jac))?;
            let norm = f.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm < 1e-12 {
                break;
            }
            for i in 0..dim {
                step[i] = -f[i];
            }
            if solve_in_place(&mut jac, &mut step, dim).is_err() {
                eval_residual(&x, eps, &mut f, Some(&mut jac))?;
                for i in 0..dim {
                    jac[i * dim + i] += (1e-6 * norm).max(1e-8);
                    step[i] = -f[i];
                }
                solve_in_place(&mut jac, &mut step, dim)?;
            }

            // Backtracking line search enforcing positive prices
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..25 {
                cand.copy_from_slice(&x);
                let mut valid = true;
                for j in 0..dim {
                    cand[j] += alpha * step[j];
                    if !cand[j].is_finite() {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    for i in 0..n {
                        if cand[5 * i] <= 1e-9 || cand[5 * i + 1] <= 1e-9 {
                            valid = false;
                            break;
                        }
                    }
                }
                if valid {
                    eval_residual(&cand, eps, &mut fc, None)?;
                    let c_norm: f64 = fc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if c_norm < (1.0 - 1e-4 * alpha) * norm || c_norm < 1e-11 {
                        x.copy_from_slice(&cand);
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                // Accept small damped step to escape flat region
                for j in 0..dim {
                    x[j] += 0.05 * step[j];
                }
                for i in 0..n {
                    x[5 * i] = x[5 * i].max(1e-6);
                    x[5 * i + 1] = x[5 * i + 1].max(1e-6);
                    x[5 * i + 2] = x[5 * i + 2].max(0.0);
                    x[5 * i + 3] = x[5 * i + 3].max(0.0);
                    x[5 * i + 4] = x[5 * i + 4].max(0.0);
                }
                if has_global {
                    x[5 * n] = x[5 * n].max(0.0);
                }
            }
        }
    }

    let final_pm = eval_residual(&x, 0.0, &mut f, None)?;
    let max_res = f.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if max_res > 1e-10 {
        return Err(TrqrooError::ConvergenceFailure {
            solver: "multi_trq_mcp",
            iterations: 320,
            residual: max_res,
        });
    }

    let mu_g = if has_global { x[5 * n].max(0.0) } else { 0.0 };
    let mut exporter_solutions = Vec::with_capacity(n);
    for (i, ex) in spec.exporters.iter().enumerate() {
        let pw = x[5 * i];
        let pd = x[5 * i + 1];
        let m1 = x[5 * i + 2].max(0.0);
        let m2 = x[5 * i + 3].max(0.0);
        let mu = x[5 * i + 4].max(0.0);
        let regime = if m2 > 1e-7 {
            TrqRegime::OverQuota
        } else if mu > 1e-7
            || (ex.shares_global_quota && mu_g > 1e-7)
            || ex.bilateral_quota.is_some_and(|q| (q - m1).abs() < 1e-6)
        {
            TrqRegime::BindingQuota
        } else {
            TrqRegime::UnderFill
        };
        exporter_solutions.push(MultiTrqExporterSolution {
            world_price: pw,
            domestic_price: pd,
            in_quota_volume: m1,
            over_quota_volume: m2,
            bilateral_shadow_rent: mu,
            regime,
        });
    }

    Ok(MultiTrqSolution {
        exporters: exporter_solutions,
        global_shadow_rent: mu_g,
        composite_price_index: final_pm,
        max_kkt_residual: max_res,
    })
}

/// Historical or cross-sectional TRQ observation for endogenous fill-rate estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrqObservation {
    /// Observed statutory fill rate in `(0, 1]`.
    pub observed_fill_rate: f64,
    /// In-quota ad-valorem tariff `t1 >= 0`.
    pub in_quota_tariff: f64,
    /// Over-quota ad-valorem tariff `t2 >= t1`.
    pub over_quota_tariff: f64,
    /// Demand shifter / market-size log proxy `ln(D_proxy / Q)`.
    pub log_demand_to_quota_proxy: f64,
    /// Optional indicator whether over-quota imports were observed (`M2 > 0`).
    pub over_quota_active: bool,
}

/// Estimated censored 3-regime Tobit fill-rate model and predictions.
#[derive(Debug, Clone, PartialEq)]
pub struct FillRateEstimate {
    /// Estimated intercept `alpha`.
    pub intercept: f64,
    /// Estimated coefficient on `ln(1 + t1)`.
    pub tariff_semi_elasticity: f64,
    /// Estimated coefficient on `log_demand_to_quota_proxy`.
    pub proxy_elasticity: f64,
    /// Estimated latent shock standard deviation `sigma > 0`.
    pub shock_std: f64,
    /// Maximized censored log-likelihood.
    pub log_likelihood: f64,
    /// Predicted fill rate `E[min(D1/Q, 1)]` evaluated at mean/last covariates or per-observation.
    pub predicted_fill_rates: Vec<f64>,
    /// Regime probabilities `[P(UnderFill), P(BindingQuota), P(OverQuota)]` per observation.
    pub regime_probabilities: Vec<[f64; 3]>,
}

/// Estimate endogenous TRQ fill rates and 3-regime probabilities via censored MLE.
pub fn estimate_trq_fill_rate(obs: &[TrqObservation]) -> Result<FillRateEstimate, TrqrooError> {
    if obs.len() < 6 {
        return Err(TrqrooError::InvalidInput(
            "estimate_trq_fill_rate requires at least 6 observations".to_string(),
        ));
    }
    for (i, o) in obs.iter().enumerate() {
        if !o.observed_fill_rate.is_finite()
            || (o.over_quota_active && o.observed_fill_rate < 1.0 - 1e-6)
            || o.observed_fill_rate <= 0.0
            || o.observed_fill_rate > 1.0 + 1e-12
            || !o.in_quota_tariff.is_finite()
            || o.in_quota_tariff < 0.0
            || !o.over_quota_tariff.is_finite()
            || o.over_quota_tariff < o.in_quota_tariff
            || !o.log_demand_to_quota_proxy.is_finite()
        {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid TrqObservation at index {i}"
            )));
        }
    }

    let interval = |hi: f64, lo: f64| {
        if lo > 0.0 {
            norm_cdf(-lo) - norm_cdf(-hi)
        } else {
            norm_cdf(hi) - norm_cdf(lo)
        }
    };
    // The derivative of a censored probability is a difference of normal
    // densities at the two price thresholds, including the tax regressor.
    let score = |b: &[f64; 4]| {
        let sigma = b[3].exp();
        let mut grad = [0.0; 4];
        for o in obs {
            let x = o.in_quota_tariff.ln_1p();
            let y = o.over_quota_tariff.ln_1p();
            let z = o.log_demand_to_quota_proxy;
            let hi = (b[0] + b[1] * x + b[2] * z) / sigma;
            let lo = (b[0] + b[1] * y + b[2] * z) / sigma;
            let (a, d, s) = if o.observed_fill_rate < 1.0 - 1e-6 {
                let e = o.observed_fill_rate.ln() / sigma - hi;
                (e, 0.0, e * e - 1.0)
            } else if o.over_quota_active {
                let a = norm_pdf(lo) / norm_cdf(lo);
                (0.0, a, -lo * a)
            } else if y - x > 1e-12 {
                let p = interval(hi, lo);
                let (a, d) = (norm_pdf(hi) / p, -norm_pdf(lo) / p);
                (a, d, -hi * a - lo * d)
            } else {
                let a = norm_pdf(hi) / norm_cdf(hi);
                (a, 0.0, -hi * a)
            };
            grad[0] += (a + d) / sigma;
            grad[1] += (a * x + d * y) / sigma;
            grad[2] += (a + d) * z / sigma;
            grad[3] += s;
        }
        grad
    };
    // Negative censored log-likelihood for params = [alpha, beta_t, beta_proxy, log_sigma]
    let neg_ll = |theta: &[f64; 4]| -> f64 {
        let sigma = theta[3].exp().clamp(1e-4, 20.0);
        let inv_sig = 1.0 / sigma;
        let mut ll = 0.0;
        for o in obs {
            let x_t = (1.0 + o.in_quota_tariff).ln();
            let mu = theta[0] + theta[1] * x_t + theta[2] * o.log_demand_to_quota_proxy;
            if o.observed_fill_rate < 1.0 - 1e-6 {
                let y = o.observed_fill_rate.ln();
                let z = (y - mu) * inv_sig;
                ll += -0.5 * z * z - sigma.ln() - 0.5 * std::f64::consts::TAU.ln();
            } else {
                // Quota filled: partition strictly into Regime 2 (binding) vs Regime 3 (over-quota)
                let gap = ((1.0 + o.over_quota_tariff) / (1.0 + o.in_quota_tariff)).ln();
                let mu2 = mu + theta[1] * gap;
                let p_filled = norm_cdf(mu * inv_sig);
                let p_over = norm_cdf(mu2 * inv_sig).min(p_filled);
                if o.over_quota_active {
                    ll += p_over.max(1e-300).ln();
                } else if gap > 1e-12 {
                    ll += interval(mu * inv_sig, mu2 * inv_sig).max(1e-300).ln();
                } else {
                    ll += p_filled.max(1e-300).ln();
                }
            }
        }
        -ll
    };

    // Multi-start Nelder-Mead simplex optimization (derivative-free & exact)
    let run_nm = |start: [f64; 4]| -> ([f64; 4], f64) {
        let mut simplex = [[0.0_f64; 4]; 5];
        simplex[0] = start;
        for k in 0..4 {
            simplex[k + 1] = simplex[0];
            simplex[k + 1][k] += 0.3;
        }
        let mut vals: [f64; 5] = [
            neg_ll(&simplex[0]),
            neg_ll(&simplex[1]),
            neg_ll(&simplex[2]),
            neg_ll(&simplex[3]),
            neg_ll(&simplex[4]),
        ];

        for _ in 0..1200 {
            let mut order = [0usize, 1, 2, 3, 4];
            order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
            let sorted_s = [
                simplex[order[0]],
                simplex[order[1]],
                simplex[order[2]],
                simplex[order[3]],
                simplex[order[4]],
            ];
            let sorted_v = [
                vals[order[0]],
                vals[order[1]],
                vals[order[2]],
                vals[order[3]],
                vals[order[4]],
            ];
            simplex = sorted_s;
            vals = sorted_v;

            let span = (vals[4] - vals[0]).abs();
            if span < 1e-12 {
                break;
            }

            let mut centroid = [0.0; 4];
            for v in &simplex[..4] {
                for j in 0..4 {
                    centroid[j] += 0.25 * v[j];
                }
            }
            let mut xr = [0.0; 4];
            for j in 0..4 {
                xr[j] = centroid[j] + (centroid[j] - simplex[4][j]);
            }
            let fr = neg_ll(&xr);
            if fr >= vals[0] && fr < vals[3] {
                simplex[4] = xr;
                vals[4] = fr;
            } else if fr < vals[0] {
                let mut xe = [0.0; 4];
                for j in 0..4 {
                    xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
                }
                let fe = neg_ll(&xe);
                if fe < fr {
                    simplex[4] = xe;
                    vals[4] = fe;
                } else {
                    simplex[4] = xr;
                    vals[4] = fr;
                }
            } else {
                let mut xc = [0.0; 4];
                for j in 0..4 {
                    xc[j] = centroid[j] + 0.5 * (simplex[4][j] - centroid[j]);
                }
                let fc = neg_ll(&xc);
                if fc < vals[4] {
                    simplex[4] = xc;
                    vals[4] = fc;
                } else {
                    let s0 = simplex[0];
                    for (i, row) in simplex.iter_mut().enumerate().skip(1) {
                        for (j, cell) in row.iter_mut().enumerate() {
                            *cell = s0[j] + 0.5 * (*cell - s0[j]);
                        }
                        vals[i] = neg_ll(row);
                    }
                }
            }
        }
        (simplex[0], vals[0])
    };

    let (best1, val1) = run_nm([0.0, -1.5, 1.0, (0.5_f64).ln()]);
    let (best2, val2) = run_nm([0.1, -3.0, 0.8, (0.3_f64).ln()]);
    let (mut best, mut best_val) = if val2 < val1 {
        (best2, val2)
    } else {
        (best1, val1)
    };
    // A flat likelihood cannot resolve the last digits of the maximizer
    // from objective values alone. Polish the interior solution by its score.
    for _ in 0..6 {
        let mut step = score(&best);
        if step.iter().any(|x| !x.is_finite()) || step.iter().all(|x| x.abs() < 1e-12) {
            break;
        }
        let mut jac = [0.0; 16];
        for j in 0..4 {
            let h = 1e-5 * best[j].abs().max(1.0);
            let mut b = best;
            b[j] += h;
            let plus = score(&b);
            b[j] -= 2.0 * h;
            let minus = score(&b);
            for i in 0..4 {
                jac[4 * i + j] = (plus[i] - minus[i]) / (2.0 * h);
            }
        }
        solve_in_place(&mut jac, &mut step, 4)?;
        let next = std::array::from_fn(|j| best[j] - step[j]);
        let val = neg_ll(&next);
        if !val.is_finite() || val > best_val + 1e-11 || !(1e-4..20.0).contains(&next[3].exp()) {
            break;
        }
        best = next;
        best_val = val;
    }
    if !best_val.is_finite()
        || score(&best)
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 1e-6 * obs.len() as f64)
    {
        return Err(TrqrooError::ConvergenceFailure {
            solver: "fill_rate_score",
            iterations: 6,
            residual: score(&best).into_iter().map(f64::abs).fold(0.0, f64::max),
        });
    }
    let sigma = best[3].exp().clamp(1e-4, 20.0);
    let mut predicted_fill_rates = Vec::with_capacity(obs.len());
    let mut regime_probabilities = Vec::with_capacity(obs.len());

    for o in obs {
        let x_t = (1.0 + o.in_quota_tariff).ln();
        let mu = best[0] + best[1] * x_t + best[2] * o.log_demand_to_quota_proxy;
        let p_filled = norm_cdf(mu / sigma);
        let p_under = norm_cdf(-mu / sigma);
        let gap = ((1.0 + o.over_quota_tariff) / (1.0 + o.in_quota_tariff)).ln();
        let mu2 = mu + best[1] * gap;
        let p_over = norm_cdf(mu2 / sigma).min(p_filled);
        let p_bind = interval(mu / sigma, mu2 / sigma).max(0.0);

        // Exact truncated log-normal expectation E[min(exp(mu + sigma Z), 1)]
        let trunc_exp = (mu + 0.5 * sigma * sigma).exp() * norm_cdf((-mu - sigma * sigma) / sigma);
        let e_fill = (trunc_exp + p_filled).clamp(0.0, 1.0);
        predicted_fill_rates.push(e_fill);
        regime_probabilities.push([p_under, p_bind, p_over]);
    }

    Ok(FillRateEstimate {
        intercept: best[0],
        tariff_semi_elasticity: best[1],
        proxy_elasticity: best[2],
        shock_std: sigma,
        log_likelihood: -best_val,
        predicted_fill_rates,
        regime_probabilities,
    })
}
