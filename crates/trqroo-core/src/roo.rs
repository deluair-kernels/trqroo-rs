//! Rules of Origin (ROO) compliance verification, Conconi et al. (2018) input-sourcing
//! distortion optimization, and endogenous MFN-vs-PTA preference utilization estimation.

use crate::linalg::norm_cdf;
use crate::TrqrooError;

/// Regional Value Content (RVC) calculation methodology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RvcMethod {
    /// `RVC = (AV - VNM) / AV`.
    BuildDown,
    /// `RVC = VOM / AV`.
    BuildUp,
    /// `RVC = (NC - VNM) / NC`.
    NetCost,
    /// `RVC = (AV - VNM_focused) / AV` over designated sensitive inputs.
    FocusedValue,
}

/// Change in Tariff Classification (CTC) rule level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtcRule {
    /// No CTC requirement.
    None,
    /// Change of Chapter (first 2 HS digits must differ from output).
    Cc,
    /// Change of Heading (first 4 HS digits must differ from output).
    Cth,
    /// Change of Subheading (first 6 HS digits must differ from output).
    Ctsh,
}

/// Cumulation regime governing whether partner-country inputs qualify as originating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CumulationMode {
    /// Only direct PTA partner inputs count as originating.
    Bilateral,
    /// Inputs from diagonal cumulation partners also qualify as originating.
    Diagonal,
    /// Full cumulation across processing stages within the PTA zone.
    Full,
}

/// Origin eligibility status of an intermediate input source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginStatus {
    /// Strictly originating inside the direct bilateral PTA zone.
    Originating,
    /// Originating in a third partner eligible under diagonal/full cumulation.
    DiagonalPartner,
    /// Non-originating (rest-of-world) source.
    NonOriginatingRow,
}

/// Intermediate input component in a firm's bill of materials.
#[derive(Debug, Clone, PartialEq)]
pub struct InputComponent {
    /// Human-readable component identifier.
    pub name: String,
    /// HS classification code (at least 6 digits).
    pub hs_code: String,
    /// Default origin status if sourced at `value_pta` vs `value_row`.
    pub origin_status: OriginStatus,
    /// Cost of procuring this input from an originating/PTA supplier (`>= 0`).
    pub value_pta: f64,
    /// Cost of procuring this input from a non-originating ROW supplier (`>= 0`).
    pub value_row: f64,
    /// Whether the firm can switch sourcing of this input between ROW and PTA.
    pub switchable: bool,
    /// Whether this input is included in focused-value non-originating checks.
    pub focused_material: bool,
    /// Optional Conconi et al. (2018) CES substitution elasticity across input varieties.
    pub substitution_sigma: Option<f64>,
}

/// Firm/shipment export value distribution for endogenous preference utilization.
#[derive(Debug, Clone, PartialEq)]
pub enum FirmSizeDist {
    /// Pareto distribution `P(X >= x) = (x_min / x)^shape` with `shape > 1`.
    Pareto {
        /// Minimum export shipment value `x_min > 0`.
        x_min: f64,
        /// Tail shape parameter `k > 1` (needed for finite aggregate trade value).
        shape: f64,
    },
    /// Log-normal distribution `ln(V) ~ N(mu, sigma^2)`.
    LogNormal {
        /// Location parameter `mu`.
        mu: f64,
        /// Scale parameter `sigma > 0`.
        sigma: f64,
    },
    /// Empirical distribution of shipment/firm export values (`> 0`).
    Empirical {
        /// Observed export values.
        values: Vec<f64>,
    },
}

/// Complete product-level Rules of Origin & preference utilization specification.
#[derive(Debug, Clone, PartialEq)]
pub struct RooProductSpec {
    /// Output product HS code (6–10 digits).
    pub output_hs: String,
    /// Adjusted value (FOB transaction value) of one unit/batch `AV > 0`.
    pub adjusted_value: f64,
    /// Net cost of one unit/batch `NC > 0` (used for `NetCost` RVC).
    pub net_cost: f64,
    /// RVC calculation methodology.
    pub rvc_method: RvcMethod,
    /// Required RVC threshold in `[0, 1]`.
    pub rvc_threshold: f64,
    /// CTC requirement.
    pub ctc_rule: CtcRule,
    /// De minimis tolerance share of `adjusted_value` in `[0, 1]` for non-originating CTC exceptions.
    pub de_minimis_share: f64,
    /// Cumulation regime.
    pub cumulation: CumulationMode,
    /// Applied MFN ad-valorem tariff `t_MFN >= 0`.
    pub mfn_tariff: f64,
    /// Applied preferential PTA ad-valorem tariff `t_PTA >= 0`.
    pub pta_tariff: f64,
    /// Fixed per-shipment/per-firm ROO certification & documentation cost `F >= 0`.
    pub fixed_cert_cost: f64,
    /// Distribution of export shipment values.
    pub firm_distribution: FirmSizeDist,
    /// Intermediate inputs in the production bill of materials.
    pub inputs: Vec<InputComponent>,
}

/// Per-input sourcing decision under optimal ROO compliance.
#[derive(Debug, Clone, PartialEq)]
pub struct InputSourcingDecision {
    /// Input component name.
    pub name: String,
    /// Fraction `[0, 1]` shifted from ROW to PTA-originating sourcing to satisfy ROO.
    pub pta_switch_share: f64,
    /// Unconstrained baseline procurement cost.
    pub unconstrained_cost: f64,
    /// Optimal ROO-compliant procurement cost.
    pub compliant_cost: f64,
}

/// Result of ROO compliance evaluation, Conconi distortion optimization, and PUR estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct RooEvaluation {
    /// Whether unconstrained cost-minimizing sourcing already satisfies CTC + RVC.
    pub compliant_unconstrained: bool,
    /// Whether optimal switching achieves full CTC + RVC compliance.
    pub compliance_feasible: bool,
    /// Whether CTC (including de minimis) passes in the unconstrained bundle.
    pub ctc_passed_unconstrained: bool,
    /// Whether CTC passes after optimal switching.
    pub ctc_passed_compliant: bool,
    /// RVC ratio in the unconstrained cost-minimizing bundle.
    pub rvc_unconstrained: f64,
    /// RVC ratio after optimal Conconi et al. (2018) input switching.
    pub rvc_compliant: f64,
    /// Total unconstrained intermediate input cost.
    pub unconstrained_input_cost: f64,
    /// Total ROO-compliant intermediate input cost.
    pub compliant_input_cost: f64,
    /// Ad-valorem sourcing distortion wedge `(compliant_cost - unconstrained_cost) / AV`.
    pub sourcing_distortion_wedge: f64,
    /// Net preference margin `(1 + t_MFN) - (1 + t_PTA) * (1 + sourcing_distortion_wedge)`.
    pub net_preference_margin: f64,
    /// Break-even shipment value `F_ROO / net_preference_margin` (`f64::INFINITY` if margin `<= 0`).
    pub breakeven_export_value: f64,
    /// Fraction of shipments/firms utilizing the PTA preference (`[0, 1]`).
    pub pur_shipment_share: f64,
    /// Value-weighted Preference Utilization Rate (`PUR`, `[0, 1]`).
    pub pur_value_share: f64,
    /// Effective trade-weighted applied tariff `PUR * t_PTA + (1 - PUR) * t_MFN`.
    pub effective_tariff: f64,
    /// Foregone preference margin on non-utilizing trade `(1 - PUR) * (t_MFN - t_PTA)`.
    pub foregone_margin_rate: f64,
    /// Per-dollar deadweight compliance cost on utilizing trade `PUR * sourcing_distortion_wedge`.
    pub compliance_distortion_rate: f64,
    /// Per-input sourcing decisions.
    pub input_decisions: Vec<InputSourcingDecision>,
}

fn ctc_passes(input_hs: &str, output_hs: &str, rule: CtcRule) -> Result<bool, TrqrooError> {
    let in_digits: String = input_hs.chars().filter(|c| c.is_ascii_digit()).collect();
    let out_digits: String = output_hs.chars().filter(|c| c.is_ascii_digit()).collect();
    let prefix_len = match rule {
        CtcRule::None => return Ok(true),
        CtcRule::Cc => 2,
        CtcRule::Cth => 4,
        CtcRule::Ctsh => 6,
    };
    if in_digits.len() < prefix_len || out_digits.len() < prefix_len {
        return Err(TrqrooError::InvalidInput(format!(
            "HS codes '{input_hs}' / '{output_hs}' too short for CTC rule ({prefix_len} digits required)"
        )));
    }
    Ok(in_digits[..prefix_len] != out_digits[..prefix_len])
}

fn is_naturally_originating(status: OriginStatus, cumulation: CumulationMode) -> bool {
    match status {
        OriginStatus::Originating => true,
        OriginStatus::DiagonalPartner => {
            matches!(cumulation, CumulationMode::Diagonal | CumulationMode::Full)
        }
        OriginStatus::NonOriginatingRow => false,
    }
}

fn compute_rvc(method: RvcMethod, av: f64, nc: f64, vnm: f64, vom: f64, vnm_focused: f64) -> f64 {
    match method {
        RvcMethod::BuildDown => (av - vnm) / av,
        RvcMethod::BuildUp => vom / av,
        RvcMethod::NetCost => (nc - vnm) / nc,
        RvcMethod::FocusedValue => (av - vnm_focused) / av,
    }
}

#[inline]
fn effective_pta_cost(inp: &InputComponent) -> f64 {
    match inp.substitution_sigma {
        Some(sig) if sig > 1.0 && inp.value_row > 0.0 && inp.value_pta > inp.value_row => {
            let ratio = inp.value_pta / inp.value_row;
            let ces_factor = (0.5 + 0.5 * ratio.powf(1.0 - sig)).powf(1.0 / (1.0 - sig));
            (inp.value_row * ces_factor)
                .min(inp.value_pta)
                .max(inp.value_row)
        }
        _ => inp.value_pta,
    }
}

// For focused RVC both constraints are dollar reductions. Conditional on
// the dollars switched in their intersection, each bucket is fractional
// knapsack. The sum of the three costs is linear between prefix breakpoints.
fn focused_switches(
    spec: &RooProductSpec,
    base: &[bool],
    passes: &[bool],
    ctc: f64,
    focus: f64,
    shares: &mut [f64],
) {
    let mut buckets: [Vec<(usize, f64, f64)>; 3] = Default::default();
    for (i, input) in spec.inputs.iter().enumerate() {
        let value = input.value_row;
        if base[i] || !input.switchable || value == 0.0 {
            continue;
        }
        let bucket = match (passes[i], input.focused_material) {
            (false, false) => 0,
            (true, true) => 1,
            (false, true) => 2,
            (true, false) => continue,
        };
        buckets[bucket].push((i, value, effective_pta_cost(input) / value - 1.0));
    }
    let mut points = vec![0.0, ctc, focus];
    for (b, items) in buckets.iter_mut().enumerate() {
        items.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut sum = 0.0;
        for &(_, value, _) in items.iter() {
            sum += value;
            points.push(match b {
                0 => ctc - sum,
                1 => focus - sum,
                _ => sum,
            });
        }
    }
    let mut trial = vec![0.0; shares.len()];
    let mut best = f64::INFINITY;
    for shared in points.into_iter().filter(|x| *x >= 0.0) {
        trial.fill(0.0);
        let mut cost = 0.0;
        for (items, mut need) in buckets.iter().zip([ctc - shared, focus - shared, shared]) {
            for &(i, value, penalty) in items {
                if need <= 0.0 {
                    break;
                }
                let take = value.min(need);
                trial[i] = take / value;
                cost += penalty * take;
                need -= take;
            }
            if need > 1e-12 {
                cost = f64::INFINITY;
                break;
            }
        }
        if cost < best {
            best = cost;
            shares.copy_from_slice(&trial);
        }
    }
}

/// Evaluate ROO compliance, Conconi et al. (2018) input-sourcing distortion, and endogenous PUR.
pub fn evaluate_roo(spec: &RooProductSpec) -> Result<RooEvaluation, TrqrooError> {
    if !spec.adjusted_value.is_finite() || spec.adjusted_value <= 0.0 {
        return Err(TrqrooError::InvalidInput(
            "adjusted_value must be finite and > 0".to_string(),
        ));
    }
    if !spec.net_cost.is_finite() || spec.net_cost <= 0.0 {
        return Err(TrqrooError::InvalidInput(
            "net_cost must be finite and > 0".to_string(),
        ));
    }
    if !spec.rvc_threshold.is_finite() || !(0.0..=1.0).contains(&spec.rvc_threshold) {
        return Err(TrqrooError::InvalidInput(
            "rvc_threshold must be in [0, 1]".to_string(),
        ));
    }
    if !spec.de_minimis_share.is_finite() || !(0.0..=1.0).contains(&spec.de_minimis_share) {
        return Err(TrqrooError::InvalidInput(
            "de_minimis_share must be in [0, 1]".to_string(),
        ));
    }
    if !spec.mfn_tariff.is_finite()
        || spec.mfn_tariff < 0.0
        || !spec.pta_tariff.is_finite()
        || spec.pta_tariff < 0.0
        || !spec.fixed_cert_cost.is_finite()
        || spec.fixed_cert_cost < 0.0
    {
        return Err(TrqrooError::InvalidInput(
            "tariffs and fixed_cert_cost must be finite and >= 0".to_string(),
        ));
    }

    let n = spec.inputs.len();
    let mut base_is_pta = vec![false; n];
    let mut switch_shares = vec![0.0_f64; n]; // 0 = baseline choice, 1 = switched to PTA
    let mut ctc_ok_flags = vec![true; n];
    let mut unconstrained_costs = vec![0.0; n];

    let mut vnm0 = 0.0;
    let mut vom0 = 0.0;
    let mut vnm_focused0 = 0.0;
    let mut ctc_fail_vnm0 = 0.0;
    let mut total_unconstrained_cost = 0.0;

    for (i, inp) in spec.inputs.iter().enumerate() {
        if !inp.value_pta.is_finite()
            || inp.value_pta < 0.0
            || !inp.value_row.is_finite()
            || inp.value_row < 0.0
            || inp
                .substitution_sigma
                .is_some_and(|s| !s.is_finite() || s <= 0.0)
        {
            return Err(TrqrooError::InvalidInput(format!(
                "invalid input values for '{}'",
                inp.name
            )));
        }
        let orig_eligible = is_naturally_originating(inp.origin_status, spec.cumulation);
        let ctc_ok = ctc_passes(&inp.hs_code, &spec.output_hs, spec.ctc_rule)?;
        ctc_ok_flags[i] = ctc_ok;

        // Cost-minimizing unconstrained sourcing: use originating if cheaper or non-switchable originating
        let choose_pta = if !inp.switchable {
            orig_eligible
        } else {
            inp.value_pta <= inp.value_row
        };
        base_is_pta[i] = choose_pta;
        let cost = if choose_pta {
            inp.value_pta
        } else {
            inp.value_row
        };
        unconstrained_costs[i] = cost;
        total_unconstrained_cost += cost;

        if choose_pta {
            vom0 += cost;
        } else {
            vnm0 += cost;
            if inp.focused_material {
                vnm_focused0 += cost;
            }
            if !ctc_ok {
                ctc_fail_vnm0 += cost;
            }
        }
    }

    let ctc_passed_unconstrained =
        ctc_fail_vnm0 <= spec.de_minimis_share * spec.adjusted_value + 1e-12;
    let rvc_unconstrained = compute_rvc(
        spec.rvc_method,
        spec.adjusted_value,
        spec.net_cost,
        vnm0,
        vom0,
        vnm_focused0,
    );
    let compliant_unconstrained =
        ctc_passed_unconstrained && rvc_unconstrained + 1e-12 >= spec.rvc_threshold;

    // Step 1: Fix any CTC violations above de minimis by switching cheapest CTC-failing inputs
    let mut current_vnm = vnm0;
    let mut current_vom = vom0;
    let mut current_vnm_focused = vnm_focused0;
    let mut current_ctc_fail = ctc_fail_vnm0;
    let de_minimis_cap = spec.de_minimis_share * spec.adjusted_value;

    if spec.rvc_method == RvcMethod::FocusedValue
        && !ctc_passed_unconstrained
        && rvc_unconstrained < spec.rvc_threshold
    {
        focused_switches(
            spec,
            &base_is_pta,
            &ctc_ok_flags,
            ctc_fail_vnm0 - de_minimis_cap,
            vnm_focused0 - spec.adjusted_value * (1.0 - spec.rvc_threshold),
            &mut switch_shares,
        );
        for (i, inp) in spec.inputs.iter().enumerate() {
            let reduction = inp.value_row * switch_shares[i];
            if !ctc_ok_flags[i] {
                current_ctc_fail -= reduction;
            }
            if inp.focused_material {
                current_vnm_focused -= reduction;
            }
            current_vnm -= reduction;
            current_vom += switch_shares[i] * effective_pta_cost(inp);
        }
    }
    if current_ctc_fail > de_minimis_cap + 1e-12 {
        let mut ctc_candidates: Vec<(usize, f64)> = Vec::new();
        for (i, inp) in spec.inputs.iter().enumerate() {
            if !base_is_pta[i] && inp.switchable && !ctc_ok_flags[i] && inp.value_row > 0.0 {
                let pta_cost = effective_pta_cost(inp);
                let penalty_per_vnm = (pta_cost - inp.value_row).max(0.0) / inp.value_row;
                ctc_candidates.push((i, penalty_per_vnm));
            }
        }
        ctc_candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (i, _) in ctc_candidates {
            let excess = current_ctc_fail - de_minimis_cap;
            if excess <= 1e-12 {
                break;
            }
            let inp = &spec.inputs[i];
            let pta_cost = effective_pta_cost(inp);
            let frac = (excess / inp.value_row).min(1.0);
            switch_shares[i] = frac;
            current_ctc_fail -= frac * inp.value_row;
            current_vnm -= frac * inp.value_row;
            current_vom += frac * pta_cost;
            if inp.focused_material {
                current_vnm_focused -= frac * inp.value_row;
            }
        }
    }
    let ctc_passed_compliant = current_ctc_fail <= de_minimis_cap + 1e-12;

    // Step 2: Satisfy RVC threshold with Conconi et al. (2018) minimum sourcing distortion
    let mut rvc_now = compute_rvc(
        spec.rvc_method,
        spec.adjusted_value,
        spec.net_cost,
        current_vnm,
        current_vom,
        current_vnm_focused,
    );

    if rvc_now + 1e-12 < spec.rvc_threshold {
        let mut rvc_candidates: Vec<(usize, f64, f64)> = Vec::new();
        for (i, inp) in spec.inputs.iter().enumerate() {
            let rem = 1.0 - switch_shares[i];
            if !base_is_pta[i] && inp.switchable && rem > 1e-12 {
                let pta_cost = effective_pta_cost(inp);
                let effective_extra = (pta_cost - inp.value_row).max(0.0);
                let gain = match spec.rvc_method {
                    RvcMethod::BuildDown => inp.value_row / spec.adjusted_value,
                    RvcMethod::NetCost => inp.value_row / spec.net_cost,
                    RvcMethod::BuildUp => pta_cost / spec.adjusted_value,
                    RvcMethod::FocusedValue => {
                        if inp.focused_material {
                            inp.value_row / spec.adjusted_value
                        } else {
                            0.0
                        }
                    }
                };
                if gain > 1e-15 {
                    rvc_candidates.push((i, effective_extra / gain, gain));
                }
            }
        }
        rvc_candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

        for (i, _, gain_full) in rvc_candidates {
            let deficit = spec.rvc_threshold - rvc_now;
            if deficit <= 1e-12 {
                break;
            }
            let rem = 1.0 - switch_shares[i];
            let max_gain = rem * gain_full;
            let take = if deficit < max_gain {
                deficit / gain_full
            } else {
                rem
            };
            let inp = &spec.inputs[i];
            let pta_cost = effective_pta_cost(inp);
            switch_shares[i] += take;
            current_vnm -= take * inp.value_row;
            current_vom += take * pta_cost;
            if inp.focused_material {
                current_vnm_focused -= take * inp.value_row;
            }
            rvc_now = compute_rvc(
                spec.rvc_method,
                spec.adjusted_value,
                spec.net_cost,
                current_vnm,
                current_vom,
                current_vnm_focused,
            );
        }
    }

    let compliance_feasible = ctc_passed_compliant && rvc_now + 1e-12 >= spec.rvc_threshold;

    let mut total_compliant_cost = 0.0;
    let mut input_decisions = Vec::with_capacity(n);
    for (i, inp) in spec.inputs.iter().enumerate() {
        let theta = switch_shares[i];
        let cost = if base_is_pta[i] {
            inp.value_pta
        } else {
            let effective_pta_val = effective_pta_cost(inp);
            (1.0 - theta) * inp.value_row + theta * effective_pta_val
        };
        total_compliant_cost += cost;
        input_decisions.push(InputSourcingDecision {
            name: inp.name.clone(),
            pta_switch_share: theta,
            unconstrained_cost: unconstrained_costs[i],
            compliant_cost: cost,
        });
    }

    let sourcing_distortion_wedge =
        ((total_compliant_cost - total_unconstrained_cost) / spec.adjusted_value).max(0.0);

    let net_preference_margin = if compliance_feasible {
        (1.0 + spec.mfn_tariff) - (1.0 + spec.pta_tariff) * (1.0 + sourcing_distortion_wedge)
    } else {
        -1.0
    };

    let (breakeven_export_value, pur_shipment_share, pur_value_share) =
        if !compliance_feasible || net_preference_margin <= 0.0 {
            eval_pur_shares(&spec.firm_distribution, 0.0)?;
            (f64::INFINITY, 0.0, 0.0)
        } else {
            let v_star = spec.fixed_cert_cost / net_preference_margin;
            let (s_share, v_share) = eval_pur_shares(&spec.firm_distribution, v_star)?;
            (v_star, s_share, v_share)
        };

    let effective_tariff =
        pur_value_share * spec.pta_tariff + (1.0 - pur_value_share) * spec.mfn_tariff;
    let foregone_margin_rate =
        (1.0 - pur_value_share) * (spec.mfn_tariff - spec.pta_tariff).max(0.0);
    let compliance_distortion_rate = pur_value_share * sourcing_distortion_wedge;

    Ok(RooEvaluation {
        compliant_unconstrained,
        compliance_feasible,
        ctc_passed_unconstrained,
        ctc_passed_compliant,
        rvc_unconstrained,
        rvc_compliant: rvc_now,
        unconstrained_input_cost: total_unconstrained_cost,
        compliant_input_cost: total_compliant_cost,
        sourcing_distortion_wedge,
        net_preference_margin,
        breakeven_export_value,
        pur_shipment_share,
        pur_value_share,
        effective_tariff,
        foregone_margin_rate,
        compliance_distortion_rate,
        input_decisions,
    })
}

fn eval_pur_shares(dist: &FirmSizeDist, v_star: f64) -> Result<(f64, f64), TrqrooError> {
    if !v_star.is_finite() || v_star < 0.0 {
        return Err(TrqrooError::InvalidInput(format!(
            "invalid breakeven value {v_star}"
        )));
    }
    match dist {
        FirmSizeDist::Pareto { x_min, shape } => {
            if !x_min.is_finite() || *x_min <= 0.0 || !shape.is_finite() || *shape <= 1.0 {
                return Err(TrqrooError::InvalidInput(
                    "Pareto FirmSizeDist requires x_min > 0 and shape > 1".to_string(),
                ));
            }
            if v_star <= *x_min {
                Ok((1.0, 1.0))
            } else {
                let ratio = *x_min / v_star;
                Ok((ratio.powf(*shape), ratio.powf(*shape - 1.0)))
            }
        }
        FirmSizeDist::LogNormal { mu, sigma } => {
            if !mu.is_finite() || !sigma.is_finite() || *sigma <= 0.0 {
                return Err(TrqrooError::InvalidInput(
                    "LogNormal FirmSizeDist requires finite mu and sigma > 0".to_string(),
                ));
            }
            if v_star <= 0.0 {
                return Ok((1.0, 1.0));
            }
            let z = (v_star.ln() - *mu) / *sigma;
            let ship_share = norm_cdf(-z);
            let val_share = norm_cdf(*sigma - z);
            Ok((ship_share.clamp(0.0, 1.0), val_share.clamp(0.0, 1.0)))
        }
        FirmSizeDist::Empirical { values } => {
            if values.is_empty() {
                return Err(TrqrooError::InvalidInput(
                    "Empirical FirmSizeDist requires non-empty values".to_string(),
                ));
            }
            let mut total_val = 0.0;
            let mut used_val = 0.0;
            let mut used_count = 0usize;
            for &v in values {
                if !v.is_finite() || v <= 0.0 {
                    return Err(TrqrooError::InvalidInput(
                        "Empirical export values must be finite and > 0".to_string(),
                    ));
                }
                total_val += v;
                if v >= v_star {
                    used_val += v;
                    used_count += 1;
                }
            }
            Ok((
                used_count as f64 / values.len() as f64,
                used_val / total_val,
            ))
        }
    }
}
