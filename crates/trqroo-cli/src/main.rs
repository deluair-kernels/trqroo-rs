#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Command-line interface for `trqroo`: 3-regime TRQ MCP, ROO compliance & PUR,
//! multi-HS6 Armington-CET-CBAM partial equilibrium, and tariff/FX pass-through econometrics.

mod table;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;
use trqroo_core::armington::{
    solve_portfolio_parallel, BilateralFlow, CbamParams, ExporterSupplyParams, Hs6Sector,
    ImporterDemandParams, SmartCut,
};
use trqroo_core::inference::Inference;
use trqroo_core::json::JsonValue;
use trqroo_core::passthrough::{estimate_with_inference, DomesticPricePanel, PassthroughPanel};
use trqroo_core::roo::{
    evaluate_roo, CtcRule, CumulationMode, FirmSizeDist, InputComponent, OriginStatus,
    RooProductSpec, RvcMethod,
};
use trqroo_core::trq::{
    estimate_trq_fill_rate, solve_multi_trq_mcp, solve_trq_mcp, DemandSpec, MultiTrqExporter,
    MultiTrqSpec, RentAllocation, SupplySpec, TrqObservation, TrqSpec,
};
use trqroo_core::TrqrooError;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), TrqrooError> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err(TrqrooError::InvalidInput("missing subcommand".to_string()));
    }

    let sub = args[1].as_str();
    if matches!(sub, "--help" | "-h" | "help") {
        print_usage();
        return Ok(());
    }

    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut threads: usize = 0;

    let mut inference = String::from("auto");
    let mut quota = None;
    let mut duty = None;
    let mut idx = 2;
    while idx < args.len() {
        match args[idx].as_str() {
            "--se" if sub == "passthrough" => {
                idx += 1;
                inference = args
                    .get(idx)
                    .ok_or_else(|| TrqrooError::InvalidInput("missing --se option".into()))?
                    .clone();
            }
            option @ ("--quota-share" | "--over-duty") if sub == "screen" => {
                idx += 1;
                let value = args
                    .get(idx)
                    .and_then(|x| x.parse::<f64>().ok())
                    .ok_or_else(|| TrqrooError::InvalidInput(format!("invalid {option}")))?;
                if option == "--quota-share" {
                    quota = Some(value);
                } else {
                    duty = Some(value);
                }
            }
            "--input" | "-i" => {
                idx += 1;
                let v = args.get(idx).ok_or_else(|| {
                    TrqrooError::InvalidInput("missing path after --input".into())
                })?;
                input_path = Some(v.clone());
            }
            "--output" | "-o" => {
                idx += 1;
                let v = args.get(idx).ok_or_else(|| {
                    TrqrooError::InvalidInput("missing path after --output".into())
                })?;
                output_path = Some(v.clone());
            }
            "--threads" | "-j" => {
                idx += 1;
                let v = args.get(idx).ok_or_else(|| {
                    TrqrooError::InvalidInput("missing count after --threads".into())
                })?;
                threads = v.parse::<usize>().map_err(|_| {
                    TrqrooError::InvalidInput(format!("invalid thread count '{v}'"))
                })?;
            }
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        idx += 1;
    }

    let in_file = input_path
        .ok_or_else(|| TrqrooError::InvalidInput("missing required --input <path>".into()))?;
    let raw = fs::read_to_string(&in_file)?;
    let doc = match sub {
        "screen" => table::screen(
            &raw,
            quota.ok_or_else(|| TrqrooError::InvalidInput("missing --quota-share".into()))?,
            duty.ok_or_else(|| TrqrooError::InvalidInput("missing --over-duty".into()))?,
        )?,
        "passthrough" if in_file.to_ascii_lowercase().ends_with(".csv") => table::panel(&raw)?,
        "passthrough" => table::complete_cases(JsonValue::parse(&raw)?)?,
        _ => JsonValue::parse(&raw)?,
    };

    let out_json = match sub {
        "screen" => doc,
        "smart" => handle_smart(&doc)?,
        "trq" => handle_trq(&doc)?,
        "multi-trq" => handle_multi_trq(&doc)?,
        "fill-rate" => handle_fill_rate(&doc)?,
        "roo" => handle_roo(&doc)?,
        "armington" => handle_armington(&doc, threads)?,
        "passthrough" => handle_passthrough(&doc, &inference)?,
        other => {
            return Err(TrqrooError::InvalidInput(format!(
                "unknown subcommand '{other}'"
            )));
        }
    };

    let serialized = out_json.to_json_pretty();
    match output_path {
        Some(path) => fs::write(path, serialized)?,
        None => print!("{serialized}"),
    }
    Ok(())
}

fn print_usage() {
    eprintln!(
        "Usage: trqroo <screen|smart|trq|multi-trq|fill-rate|roo|armington|passthrough> --input <file.json|file.csv> [--quota-share Q --over-duty T] [--output <file.json>] [--threads <N>] [--se <method>]"
    );
}

fn req<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Result<&'a JsonValue, TrqrooError> {
    obj.get(key)
        .ok_or_else(|| TrqrooError::JsonError(format!("missing required key '{key}'")))
}

fn opt_f64(obj: &BTreeMap<String, JsonValue>, key: &str, default: f64) -> Result<f64, TrqrooError> {
    match obj.get(key) {
        Some(v) => v.as_f64(),
        None => Ok(default),
    }
}

fn opt_bool(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
    default: bool,
) -> Result<bool, TrqrooError> {
    match obj.get(key) {
        Some(v) => v.as_bool(),
        None => Ok(default),
    }
}

fn parse_f64_vec(val: &JsonValue) -> Result<Vec<f64>, TrqrooError> {
    let arr = val.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_f64()?);
    }
    Ok(out)
}

fn parse_usize_vec(val: &JsonValue) -> Result<Vec<usize>, TrqrooError> {
    let arr = val.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_usize()?);
    }
    Ok(out)
}

fn handle_trq(doc: &JsonValue) -> Result<JsonValue, TrqrooError> {
    let obj = doc.as_object()?;
    let items = if let Some(arr) = obj.get("cases") {
        arr.as_array()?.to_vec()
    } else {
        vec![doc.clone()]
    };

    let t0 = Instant::now();
    let mut results = Vec::with_capacity(items.len());
    for item in &items {
        let o = item.as_object()?;
        let dem_o = req(o, "demand")?.as_object()?;
        let demand = match req(dem_o, "type")?.as_str()? {
            "iso_elastic" => DemandSpec::IsoElastic {
                scale: req(dem_o, "scale")?.as_f64()?,
                elasticity: req(dem_o, "elasticity")?.as_f64()?,
            },
            "linear" => DemandSpec::Linear {
                intercept: req(dem_o, "intercept")?.as_f64()?,
                slope: req(dem_o, "slope")?.as_f64()?,
            },
            "semi_log" => DemandSpec::SemiLog {
                scale: req(dem_o, "scale")?.as_f64()?,
                slope: req(dem_o, "slope")?.as_f64()?,
            },
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown demand type '{other}'"
                )));
            }
        };

        let sup_o = req(o, "supply")?.as_object()?;
        let supply = match req(sup_o, "type")?.as_str()? {
            "perfectly_elastic" => SupplySpec::PerfectlyElastic {
                world_price: req(sup_o, "world_price")?.as_f64()?,
            },
            "iso_elastic" => SupplySpec::IsoElastic {
                scale: req(sup_o, "scale")?.as_f64()?,
                elasticity: req(sup_o, "elasticity")?.as_f64()?,
            },
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown supply type '{other}'"
                )));
            }
        };

        let rent_o = req(o, "rent_allocation")?.as_object()?;
        let rent_allocation = match req(rent_o, "type")?.as_str()? {
            "license_on_demand" => RentAllocation::LicenseOnDemand {
                admin_cost_per_unit: opt_f64(rent_o, "admin_cost_per_unit", 0.0)?,
                dissipation_share: opt_f64(rent_o, "dissipation_share", 0.0)?,
            },
            "auctioned" => RentAllocation::Auctioned {
                auction_fee_rate: opt_f64(rent_o, "auction_fee_rate", 0.0)?,
            },
            "historical_share" => RentAllocation::HistoricalShare {
                exporter_rent_share: opt_f64(rent_o, "exporter_rent_share", 1.0)?,
                hoarding_loss_rate: opt_f64(rent_o, "hoarding_loss_rate", 0.0)?,
            },
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown rent_allocation type '{other}'"
                )));
            }
        };

        let spec = TrqSpec {
            quota_volume: req(o, "quota_volume")?.as_f64()?,
            in_quota_ad_valorem: req(o, "in_quota_ad_valorem")?.as_f64()?,
            in_quota_specific: opt_f64(o, "in_quota_specific", 0.0)?,
            over_quota_ad_valorem: req(o, "over_quota_ad_valorem")?.as_f64()?,
            over_quota_specific: opt_f64(o, "over_quota_specific", 0.0)?,
            demand,
            supply,
            rent_allocation,
        };
        let sol = solve_trq_mcp(&spec)?;
        let mut m = BTreeMap::new();
        m.insert(
            "regime".into(),
            JsonValue::Number((sol.regime as u8) as f64),
        );
        m.insert(
            "effective_quota".into(),
            JsonValue::Number(sol.effective_quota),
        );
        m.insert(
            "in_quota_volume".into(),
            JsonValue::Number(sol.in_quota_volume),
        );
        m.insert(
            "over_quota_volume".into(),
            JsonValue::Number(sol.over_quota_volume),
        );
        m.insert("total_imports".into(), JsonValue::Number(sol.total_imports));
        m.insert("fill_rate".into(), JsonValue::Number(sol.fill_rate));
        m.insert("world_price".into(), JsonValue::Number(sol.world_price));
        m.insert(
            "in_quota_landed_price".into(),
            JsonValue::Number(sol.in_quota_landed_price),
        );
        m.insert(
            "over_quota_landed_price".into(),
            JsonValue::Number(sol.over_quota_landed_price),
        );
        m.insert(
            "domestic_price".into(),
            JsonValue::Number(sol.domestic_price),
        );
        m.insert(
            "shadow_quota_rent".into(),
            JsonValue::Number(sol.shadow_quota_rent),
        );
        m.insert(
            "rent_ad_valorem_equiv".into(),
            JsonValue::Number(sol.rent_ad_valorem_equiv),
        );
        m.insert(
            "total_quota_rent".into(),
            JsonValue::Number(sol.total_quota_rent),
        );
        m.insert(
            "government_tariff_revenue".into(),
            JsonValue::Number(sol.government_tariff_revenue),
        );
        m.insert(
            "auction_revenue".into(),
            JsonValue::Number(sol.auction_revenue),
        );
        m.insert(
            "exporter_rent_captured".into(),
            JsonValue::Number(sol.exporter_rent_captured),
        );
        m.insert(
            "importer_rent_captured".into(),
            JsonValue::Number(sol.importer_rent_captured),
        );
        m.insert(
            "dissipated_rent".into(),
            JsonValue::Number(sol.dissipated_rent),
        );
        m.insert(
            "consumer_surplus_vs_overquota".into(),
            JsonValue::Number(sol.consumer_surplus_vs_overquota),
        );
        m.insert(
            "producer_surplus".into(),
            JsonValue::Number(sol.producer_surplus),
        );
        m.insert("kkt_residual".into(), JsonValue::Number(sol.kkt_residual));
        results.push(JsonValue::Object(m));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".into(), JsonValue::Number(elapsed_ms));
    root.insert("results".into(), JsonValue::Array(results));
    Ok(JsonValue::Object(root))
}

fn handle_multi_trq(doc: &JsonValue) -> Result<JsonValue, TrqrooError> {
    let o = doc.as_object()?;
    let gq = match o.get("global_quota") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v.as_f64()?),
    };
    let ex_arr = req(o, "exporters")?.as_array()?;
    let mut exporters = Vec::with_capacity(ex_arr.len());
    for item in ex_arr {
        let eo = item.as_object()?;
        let bi_q = match eo.get("bilateral_quota") {
            Some(JsonValue::Null) | None => None,
            Some(v) => Some(v.as_f64()?),
        };
        let eta = match eo.get("supply_elasticity") {
            Some(JsonValue::Null) | None => f64::INFINITY,
            Some(v) => v.as_f64()?,
        };
        exporters.push(MultiTrqExporter {
            base_quantity: req(eo, "base_quantity")?.as_f64()?,
            base_world_price: opt_f64(eo, "base_world_price", 1.0)?,
            supply_elasticity: eta,
            in_quota_ad_valorem: req(eo, "in_quota_ad_valorem")?.as_f64()?,
            in_quota_specific: opt_f64(eo, "in_quota_specific", 0.0)?,
            over_quota_ad_valorem: req(eo, "over_quota_ad_valorem")?.as_f64()?,
            over_quota_specific: opt_f64(eo, "over_quota_specific", 0.0)?,
            bilateral_quota: bi_q,
            shares_global_quota: opt_bool(eo, "shares_global_quota", true)?,
        });
    }
    let spec = MultiTrqSpec {
        armington_sigma: req(o, "armington_sigma")?.as_f64()?,
        composite_demand_elasticity: req(o, "composite_demand_elasticity")?.as_f64()?,
        global_quota: gq,
        exporters,
    };
    let sol = solve_multi_trq_mcp(&spec)?;

    let mut ex_out = Vec::with_capacity(sol.exporters.len());
    for ex in sol.exporters {
        let mut m = BTreeMap::new();
        m.insert("world_price".into(), JsonValue::Number(ex.world_price));
        m.insert(
            "domestic_price".into(),
            JsonValue::Number(ex.domestic_price),
        );
        m.insert(
            "in_quota_volume".into(),
            JsonValue::Number(ex.in_quota_volume),
        );
        m.insert(
            "over_quota_volume".into(),
            JsonValue::Number(ex.over_quota_volume),
        );
        m.insert(
            "bilateral_shadow_rent".into(),
            JsonValue::Number(ex.bilateral_shadow_rent),
        );
        m.insert("regime".into(), JsonValue::Number((ex.regime as u8) as f64));
        ex_out.push(JsonValue::Object(m));
    }
    let mut root = BTreeMap::new();
    root.insert("exporters".into(), JsonValue::Array(ex_out));
    root.insert(
        "global_shadow_rent".into(),
        JsonValue::Number(sol.global_shadow_rent),
    );
    root.insert(
        "composite_price_index".into(),
        JsonValue::Number(sol.composite_price_index),
    );
    root.insert(
        "max_kkt_residual".into(),
        JsonValue::Number(sol.max_kkt_residual),
    );
    Ok(JsonValue::Object(root))
}

fn handle_fill_rate(doc: &JsonValue) -> Result<JsonValue, TrqrooError> {
    let o = doc.as_object()?;
    let arr = req(o, "observations")?.as_array()?;
    let mut obs = Vec::with_capacity(arr.len());
    for item in arr {
        let eo = item.as_object()?;
        obs.push(TrqObservation {
            observed_fill_rate: req(eo, "observed_fill_rate")?.as_f64()?,
            in_quota_tariff: req(eo, "in_quota_tariff")?.as_f64()?,
            over_quota_tariff: req(eo, "over_quota_tariff")?.as_f64()?,
            log_demand_to_quota_proxy: req(eo, "log_demand_to_quota_proxy")?.as_f64()?,
            over_quota_active: opt_bool(eo, "over_quota_active", false)?,
        });
    }
    let est = estimate_trq_fill_rate(&obs)?;
    let mut root = BTreeMap::new();
    root.insert("intercept".into(), JsonValue::Number(est.intercept));
    root.insert(
        "tariff_semi_elasticity".into(),
        JsonValue::Number(est.tariff_semi_elasticity),
    );
    root.insert(
        "proxy_elasticity".into(),
        JsonValue::Number(est.proxy_elasticity),
    );
    root.insert("shock_std".into(), JsonValue::Number(est.shock_std));
    root.insert(
        "log_likelihood".into(),
        JsonValue::Number(est.log_likelihood),
    );
    root.insert(
        "predicted_fill_rates".into(),
        JsonValue::Array(
            est.predicted_fill_rates
                .into_iter()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    root.insert(
        "regime_probabilities".into(),
        JsonValue::Array(
            est.regime_probabilities
                .into_iter()
                .map(|p| JsonValue::Array(p.into_iter().map(JsonValue::Number).collect()))
                .collect(),
        ),
    );
    Ok(JsonValue::Object(root))
}

fn handle_roo(doc: &JsonValue) -> Result<JsonValue, TrqrooError> {
    let obj = doc.as_object()?;
    let items = if let Some(arr) = obj.get("products") {
        arr.as_array()?.to_vec()
    } else {
        vec![doc.clone()]
    };

    let t0 = Instant::now();
    let mut results = Vec::with_capacity(items.len());
    for item in &items {
        let o = item.as_object()?;
        let rvc_method = match req(o, "rvc_method")?.as_str()? {
            "build_down" => RvcMethod::BuildDown,
            "build_up" => RvcMethod::BuildUp,
            "net_cost" => RvcMethod::NetCost,
            "focused_value" => RvcMethod::FocusedValue,
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown rvc_method '{other}'"
                )));
            }
        };
        let ctc_rule = match req(o, "ctc_rule")?.as_str()? {
            "none" => CtcRule::None,
            "cc" => CtcRule::Cc,
            "cth" => CtcRule::Cth,
            "ctsh" => CtcRule::Ctsh,
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown ctc_rule '{other}'"
                )));
            }
        };
        let cumulation = match o.get("cumulation").map(|v| v.as_str()).transpose()? {
            Some("diagonal") => CumulationMode::Diagonal,
            Some("full") => CumulationMode::Full,
            Some("bilateral") | None => CumulationMode::Bilateral,
            Some(other) => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown cumulation '{other}'"
                )))
            }
        };
        let dist_o = req(o, "firm_distribution")?.as_object()?;
        let firm_distribution = match req(dist_o, "type")?.as_str()? {
            "pareto" => FirmSizeDist::Pareto {
                x_min: req(dist_o, "x_min")?.as_f64()?,
                shape: req(dist_o, "shape")?.as_f64()?,
            },
            "log_normal" => FirmSizeDist::LogNormal {
                mu: req(dist_o, "mu")?.as_f64()?,
                sigma: req(dist_o, "sigma")?.as_f64()?,
            },
            "empirical" => FirmSizeDist::Empirical {
                values: parse_f64_vec(req(dist_o, "values")?)?,
            },
            other => {
                return Err(TrqrooError::InvalidInput(format!(
                    "unknown firm_distribution '{other}'"
                )));
            }
        };

        let in_arr = req(o, "inputs")?.as_array()?;
        let mut inputs = Vec::with_capacity(in_arr.len());
        for inp_v in in_arr {
            let io = inp_v.as_object()?;
            let origin_status = match req(io, "origin_status")?.as_str()? {
                "originating" => OriginStatus::Originating,
                "diagonal_partner" => OriginStatus::DiagonalPartner,
                "non_originating_row" => OriginStatus::NonOriginatingRow,
                other => {
                    return Err(TrqrooError::InvalidInput(format!(
                        "unknown origin_status '{other}'"
                    )));
                }
            };
            let sub_sig = match io.get("substitution_sigma") {
                Some(JsonValue::Null) | None => None,
                Some(v) => Some(v.as_f64()?),
            };
            inputs.push(InputComponent {
                name: req(io, "name")?.as_str()?.to_string(),
                hs_code: req(io, "hs_code")?.as_str()?.to_string(),
                origin_status,
                value_pta: req(io, "value_pta")?.as_f64()?,
                value_row: req(io, "value_row")?.as_f64()?,
                switchable: opt_bool(io, "switchable", true)?,
                focused_material: opt_bool(io, "focused_material", false)?,
                substitution_sigma: sub_sig,
            });
        }

        let av = req(o, "adjusted_value")?.as_f64()?;
        let spec = RooProductSpec {
            output_hs: req(o, "output_hs")?.as_str()?.to_string(),
            adjusted_value: av,
            net_cost: opt_f64(o, "net_cost", av)?,
            rvc_method,
            rvc_threshold: req(o, "rvc_threshold")?.as_f64()?,
            ctc_rule,
            de_minimis_share: opt_f64(o, "de_minimis_share", 0.0)?,
            cumulation,
            mfn_tariff: req(o, "mfn_tariff")?.as_f64()?,
            pta_tariff: req(o, "pta_tariff")?.as_f64()?,
            fixed_cert_cost: req(o, "fixed_cert_cost")?.as_f64()?,
            firm_distribution,
            inputs,
        };
        let eval = evaluate_roo(&spec)?;
        let mut m = BTreeMap::new();
        m.insert(
            "compliant_unconstrained".into(),
            JsonValue::Bool(eval.compliant_unconstrained),
        );
        m.insert(
            "compliance_feasible".into(),
            JsonValue::Bool(eval.compliance_feasible),
        );
        m.insert(
            "ctc_passed_unconstrained".into(),
            JsonValue::Bool(eval.ctc_passed_unconstrained),
        );
        m.insert(
            "ctc_passed_compliant".into(),
            JsonValue::Bool(eval.ctc_passed_compliant),
        );
        m.insert(
            "rvc_unconstrained".into(),
            JsonValue::Number(eval.rvc_unconstrained),
        );
        m.insert(
            "rvc_compliant".into(),
            JsonValue::Number(eval.rvc_compliant),
        );
        m.insert(
            "unconstrained_input_cost".into(),
            JsonValue::Number(eval.unconstrained_input_cost),
        );
        m.insert(
            "compliant_input_cost".into(),
            JsonValue::Number(eval.compliant_input_cost),
        );
        m.insert(
            "sourcing_distortion_wedge".into(),
            JsonValue::Number(eval.sourcing_distortion_wedge),
        );
        m.insert(
            "net_preference_margin".into(),
            JsonValue::Number(eval.net_preference_margin),
        );
        m.insert(
            "breakeven_export_value".into(),
            if eval.breakeven_export_value.is_finite() {
                JsonValue::Number(eval.breakeven_export_value)
            } else {
                JsonValue::Null
            },
        );
        m.insert(
            "pur_shipment_share".into(),
            JsonValue::Number(eval.pur_shipment_share),
        );
        m.insert(
            "pur_value_share".into(),
            JsonValue::Number(eval.pur_value_share),
        );
        m.insert(
            "effective_tariff".into(),
            JsonValue::Number(eval.effective_tariff),
        );
        m.insert(
            "foregone_margin_rate".into(),
            JsonValue::Number(eval.foregone_margin_rate),
        );
        m.insert(
            "compliance_distortion_rate".into(),
            JsonValue::Number(eval.compliance_distortion_rate),
        );
        results.push(JsonValue::Object(m));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".into(), JsonValue::Number(elapsed_ms));
    root.insert("results".into(), JsonValue::Array(results));
    Ok(JsonValue::Object(root))
}

fn parse_cbam(v: Option<&JsonValue>) -> Result<CbamParams, TrqrooError> {
    match v {
        None | Some(JsonValue::Null) => Ok(CbamParams::default()),
        Some(val) => {
            let o = val.as_object()?;
            Ok(CbamParams {
                importer_carbon_price: opt_f64(o, "importer_carbon_price", 0.0)?,
                exporter_carbon_price_paid: opt_f64(o, "exporter_carbon_price_paid", 0.0)?,
                embedded_emissions_per_unit: opt_f64(o, "embedded_emissions_per_unit", 0.0)?,
                free_allocation_benchmark: opt_f64(o, "free_allocation_benchmark", 0.0)?,
            })
        }
    }
}

fn handle_smart(doc: &JsonValue) -> Result<JsonValue, TrqrooError> {
    let mut rows = Vec::new();
    for case in req(doc.as_object()?, "cases")?.as_array()? {
        let obj = case.as_object()?;
        let get = |key: &str| req(obj, key)?.as_f64();
        let effects = SmartCut {
            imports: get("imports")?,
            competitors: get("competitors")?,
            initial: get("initial")?,
            preferential: get("preferential")?,
            demand: get("demand")?,
            substitution: get("substitution")?,
        }
        .solve()?;
        rows.push(JsonValue::Object(BTreeMap::from([
            ("creation".into(), JsonValue::Number(effects.creation)),
            (
                "diversion_capped".into(),
                JsonValue::Number(effects.diversion_capped),
            ),
            (
                "diversion_smooth".into(),
                JsonValue::Number(effects.diversion_smooth),
            ),
        ])));
    }
    Ok(JsonValue::Array(rows))
}

fn handle_armington(doc: &JsonValue, threads: usize) -> Result<JsonValue, TrqrooError> {
    let o = doc.as_object()?;
    let sec_arr = req(o, "sectors")?.as_array()?;
    let include_sector_details = opt_bool(o, "include_sector_details", false)?;

    let mut sectors = Vec::with_capacity(sec_arr.len());
    for sv in sec_arr {
        let so = sv.as_object()?;
        let (code, width) = match (so.get("hs6"), so.get("hs10")) {
            (Some(code), None) => (code.as_str()?, 6),
            (None, Some(code)) => (code.as_str()?, 10),
            _ => {
                return Err(TrqrooError::InvalidInput(
                    "provide exactly one of hs6 and hs10".into(),
                ))
            }
        };
        if code.len() != width || !code.bytes().all(|b| b.is_ascii_digit()) {
            return Err(TrqrooError::InvalidInput(format!(
                "expected {width} digits, got '{code}'"
            )));
        }
        let hs6 = code.to_owned();

        let ex_arr = req(so, "exporters")?.as_array()?;
        let mut exporters = Vec::with_capacity(ex_arr.len());
        for ev in ex_arr {
            let eo = ev.as_object()?;
            let supply_elasticity = match eo.get("supply_elasticity") {
                Some(JsonValue::Null) | None => f64::INFINITY,
                Some(v) => v.as_f64()?,
            };
            let cet_elasticity = match eo.get("cet_elasticity") {
                Some(JsonValue::Null) | None => f64::INFINITY,
                Some(v) => v.as_f64()?,
            };
            exporters.push(ExporterSupplyParams {
                supply_elasticity,
                cet_elasticity,
            });
        }

        let im_arr = req(so, "importers")?.as_array()?;
        let mut importers = Vec::with_capacity(im_arr.len());
        for iv in im_arr {
            let io = iv.as_object()?;
            let dom_sup_el = match io.get("domestic_supply_elasticity") {
                Some(JsonValue::Null) | None => 2.0,
                Some(v) => v.as_f64()?,
            };
            importers.push(ImporterDemandParams {
                composite_demand_elasticity: req(io, "composite_demand_elasticity")?.as_f64()?,
                armington_sigma: req(io, "armington_sigma")?.as_f64()?,
                domestic_supply_value: opt_f64(io, "domestic_supply_value", 0.0)?,
                domestic_armington_sigma: opt_f64(io, "domestic_armington_sigma", 2.0)?,
                domestic_supply_elasticity: dom_sup_el,
            });
        }

        let fl_arr = req(so, "flows")?.as_array()?;
        let mut flows = Vec::with_capacity(fl_arr.len());
        for fv in fl_arr {
            let fo = fv.as_object()?;
            flows.push(BilateralFlow {
                exporter_idx: req(fo, "exporter_idx")?.as_usize()?,
                importer_idx: req(fo, "importer_idx")?.as_usize()?,
                base_value_cif: req(fo, "base_value_cif")?.as_f64()?,
                base_fob_price: opt_f64(fo, "base_fob_price", 1.0)?,
                cif_margin: opt_f64(fo, "cif_margin", 0.0)?,
                base_ad_valorem: opt_f64(fo, "base_ad_valorem", 0.0)?,
                shock_ad_valorem: opt_f64(fo, "shock_ad_valorem", 0.0)?,
                base_specific: opt_f64(fo, "base_specific", 0.0)?,
                shock_specific: opt_f64(fo, "shock_specific", 0.0)?,
                base_ad_cvd_ad_valorem: opt_f64(fo, "base_ad_cvd_ad_valorem", 0.0)?,
                shock_ad_cvd_ad_valorem: opt_f64(fo, "shock_ad_cvd_ad_valorem", 0.0)?,
                base_ad_cvd_specific: opt_f64(fo, "base_ad_cvd_specific", 0.0)?,
                shock_ad_cvd_specific: opt_f64(fo, "shock_ad_cvd_specific", 0.0)?,
                cbam_base: parse_cbam(fo.get("cbam_base"))?,
                cbam_shock: parse_cbam(fo.get("cbam_shock"))?,
                trq_wedge_base: opt_f64(fo, "trq_wedge_base", 0.0)?,
                trq_wedge_shock: opt_f64(fo, "trq_wedge_shock", 0.0)?,
            });
        }

        sectors.push(Hs6Sector {
            hs6,
            exporters,
            importers,
            flows,
        });
    }

    let t0 = Instant::now();
    let sol = solve_portfolio_parallel(&sectors, threads)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".into(), JsonValue::Number(elapsed_ms));
    root.insert(
        "num_sectors".into(),
        JsonValue::Number(sol.sectors.len() as f64),
    );
    root.insert(
        "total_base_value_cif".into(),
        JsonValue::Number(sol.total_base_value_cif),
    );
    root.insert(
        "total_new_value_cif".into(),
        JsonValue::Number(sol.total_new_value_cif),
    );
    root.insert(
        "total_trade_creation_value".into(),
        JsonValue::Number(sol.total_trade_creation_value),
    );
    root.insert(
        "total_trade_diversion_value".into(),
        JsonValue::Number(sol.total_trade_diversion_value),
    );
    root.insert(
        "total_equivalent_variation".into(),
        JsonValue::Number(sol.total_equivalent_variation),
    );
    root.insert(
        "total_compensating_variation".into(),
        JsonValue::Number(sol.total_compensating_variation),
    );
    root.insert(
        "total_delta_tariff_revenue".into(),
        JsonValue::Number(sol.total_delta_tariff_revenue),
    );
    root.insert(
        "total_delta_ad_cvd_revenue".into(),
        JsonValue::Number(sol.total_delta_ad_cvd_revenue),
    );
    root.insert(
        "total_delta_cbam_revenue".into(),
        JsonValue::Number(sol.total_delta_cbam_revenue),
    );
    root.insert(
        "total_delta_trq_rent".into(),
        JsonValue::Number(sol.total_delta_trq_rent),
    );
    root.insert(
        "total_exporter_ps_change".into(),
        JsonValue::Number(sol.total_exporter_ps_change),
    );
    root.insert(
        "total_domestic_ps_change".into(),
        JsonValue::Number(sol.total_domestic_ps_change),
    );
    root.insert(
        "total_global_welfare_change".into(),
        JsonValue::Number(sol.total_global_welfare_change),
    );
    root.insert(
        "max_market_clearing_residual".into(),
        JsonValue::Number(sol.max_market_clearing_residual),
    );

    if include_sector_details {
        let mut sec_outs = Vec::with_capacity(sol.sectors.len());
        for s in sol.sectors {
            let mut sm = BTreeMap::new();
            sm.insert(
                if s.hs6.len() == 10 { "hs10" } else { "hs6" }.into(),
                JsonValue::String(s.hs6),
            );
            sm.insert(
                "net_global_welfare_change".into(),
                JsonValue::Number(s.net_global_welfare_change),
            );
            sm.insert(
                "max_market_clearing_residual".into(),
                JsonValue::Number(s.max_market_clearing_residual),
            );
            sm.insert("iterations".into(), JsonValue::Number(s.iterations as f64));
            let mut fl_outs = Vec::with_capacity(s.flows.len());
            for f in s.flows {
                let mut fm = BTreeMap::new();
                fm.insert(
                    "exporter_idx".into(),
                    JsonValue::Number(f.exporter_idx as f64),
                );
                fm.insert(
                    "importer_idx".into(),
                    JsonValue::Number(f.importer_idx as f64),
                );
                fm.insert("base_quantity".into(), JsonValue::Number(f.base_quantity));
                fm.insert("new_quantity".into(), JsonValue::Number(f.new_quantity));
                fm.insert("new_fob_price".into(), JsonValue::Number(f.new_fob_price));
                fm.insert(
                    "new_landed_price".into(),
                    JsonValue::Number(f.new_landed_price),
                );
                fm.insert(
                    "trade_creation_value".into(),
                    JsonValue::Number(f.trade_creation_value),
                );
                fm.insert(
                    "trade_diversion_value".into(),
                    JsonValue::Number(f.trade_diversion_value),
                );
                for (name, value) in [
                    ("delta_tariff_revenue", f.delta_tariff_revenue),
                    ("delta_ad_cvd_revenue", f.delta_ad_cvd_revenue),
                    ("delta_cbam_revenue", f.delta_cbam_revenue),
                    ("delta_trq_rent", f.delta_trq_rent),
                    ("new_value_cif", f.new_value_cif),
                ] {
                    fm.insert(name.into(), JsonValue::Number(value));
                }
                fl_outs.push(JsonValue::Object(fm));
            }
            sm.insert("flows".into(), JsonValue::Array(fl_outs));
            sec_outs.push(JsonValue::Object(sm));
        }
        root.insert("sectors".into(), JsonValue::Array(sec_outs));
    }

    Ok(JsonValue::Object(root))
}

fn reg_to_json(reg: &trqroo_core::passthrough::RegressionResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "coefficients".into(),
        JsonValue::Array(
            reg.coefficients
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    m.insert(
        "std_errors".into(),
        JsonValue::Array(
            reg.std_errors
                .iter()
                .copied()
                .map(JsonValue::Number)
                .collect(),
        ),
    );
    m.insert(
        "vcov".into(),
        JsonValue::Array(reg.vcov.iter().copied().map(JsonValue::Number).collect()),
    );
    m.insert("n_obs".into(), JsonValue::Number(reg.n_obs as f64));
    m.insert("df_fe".into(), JsonValue::Number(reg.df_fe as f64));
    m.insert("within_r2".into(), JsonValue::Number(reg.within_r2));
    m.insert("rmse".into(), JsonValue::Number(reg.rmse));
    JsonValue::Object(m)
}

fn handle_passthrough(doc: &JsonValue, inference: &str) -> Result<JsonValue, TrqrooError> {
    let o = doc.as_object()?;
    let po = req(o, "panel")?.as_object()?;

    let mut fe_groups = Vec::new();
    if let Some(fes) = po.get("fe_groups") {
        for dim in fes.as_array()? {
            fe_groups.push(parse_usize_vec(dim)?);
        }
    }
    let d_ln_tariff_iv = match po.get("d_ln_tariff_iv") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(parse_f64_vec(v)?),
    };
    let cluster_1 = match po.get("cluster_1") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(parse_usize_vec(v)?),
    };
    let cluster_2 = match po.get("cluster_2") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(parse_usize_vec(v)?),
    };
    let weights = match po.get("weights") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(parse_f64_vec(v)?),
    };

    let panel = PassthroughPanel {
        d_ln_cif_price: parse_f64_vec(req(po, "d_ln_cif_price")?)?,
        d_ln_landed_price: parse_f64_vec(req(po, "d_ln_landed_price")?)?,
        d_ln_quantity: parse_f64_vec(req(po, "d_ln_quantity")?)?,
        d_ln_value: parse_f64_vec(req(po, "d_ln_value")?)?,
        d_ln_tariff: parse_f64_vec(req(po, "d_ln_tariff")?)?,
        d_ln_fx: parse_f64_vec(req(po, "d_ln_fx")?)?,
        d_ln_tariff_iv,
        fe_groups,
        cluster_1,
        cluster_2,
        weights,
    };

    let domestic = match o.get("domestic_panel") {
        Some(JsonValue::Null) | None => None,
        Some(dv) => {
            let d_o = dv.as_object()?;
            let mut d_fe = Vec::new();
            if let Some(fes) = d_o.get("fe_groups") {
                for dim in fes.as_array()? {
                    d_fe.push(parse_usize_vec(dim)?);
                }
            }
            let dc1 = match d_o.get("cluster_1") {
                Some(JsonValue::Null) | None => None,
                Some(v) => Some(parse_usize_vec(v)?),
            };
            let dw = match d_o.get("weights") {
                Some(JsonValue::Null) | None => None,
                Some(v) => Some(parse_f64_vec(v)?),
            };
            Some(DomesticPricePanel {
                d_ln_domestic_price: parse_f64_vec(req(d_o, "d_ln_domestic_price")?)?,
                d_ln_final_tariff: parse_f64_vec(req(d_o, "d_ln_final_tariff")?)?,
                d_ln_input_tariff: parse_f64_vec(req(d_o, "d_ln_input_tariff")?)?,
                d_ln_fx: parse_f64_vec(req(d_o, "d_ln_fx")?)?,
                fe_groups: d_fe,
                cluster_1: dc1,
                weights: dw,
            })
        }
    };

    let t0 = Instant::now();
    let method = match inference {
        "auto" => Inference::Auto,
        "hc0" => Inference::Hc0,
        "hc1" => Inference::Hc1,
        "hc2" => Inference::Hc2,
        "hc3" => Inference::Hc3,
        "crv1" => Inference::Crv1,
        "crv2" => Inference::Crv2,
        "crv3" => Inference::Crv3,
        other => {
            let invalid = || TrqrooError::InvalidInput(format!("invalid SE method {other}"));
            let (name, arg) = other.split_once(':').ok_or_else(invalid)?;
            let value = arg.parse().map_err(|_| invalid())?;
            match name {
                "hac" => Inference::Hac(value),
                "wild" => Inference::Wild {
                    draws: value,
                    seed: 1,
                },
                _ => return Err(invalid()),
            }
        }
    };
    let res = estimate_with_inference(&panel, domestic.as_ref(), method)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".into(), JsonValue::Number(elapsed_ms));
    if let Some(value) = o.get("domestic_dropped_rows") {
        root.insert("domestic_dropped_rows".into(), value.clone());
    }
    if let Some(value) = o.get("dropped_rows") {
        root.insert("dropped_rows".into(), value.clone());
    }
    root.insert("inference".into(), JsonValue::String(inference.into()));
    root.insert("cif_price_reg".into(), reg_to_json(&res.cif_price_reg));
    root.insert(
        "landed_price_reg".into(),
        reg_to_json(&res.landed_price_reg),
    );
    root.insert("quantity_reg".into(), reg_to_json(&res.quantity_reg));
    root.insert("value_reg".into(), reg_to_json(&res.value_reg));
    if let Some(dom) = res.domestic_price_result {
        let mut dm = BTreeMap::new();
        dm.insert("regression".into(), reg_to_json(&dom.regression));
        dm.insert(
            "psi_own_tariff".into(),
            JsonValue::Number(dom.psi_own_tariff),
        );
        dm.insert(
            "psi_input_tariff".into(),
            JsonValue::Number(dom.psi_input_tariff),
        );
        dm.insert("psi_fx".into(), JsonValue::Number(dom.psi_fx));
        root.insert("domestic_price_result".into(), JsonValue::Object(dm));
    }
    root.insert(
        "beta_cif_tariff".into(),
        JsonValue::Number(res.beta_cif_tariff),
    );
    root.insert(
        "beta_landed_tariff".into(),
        JsonValue::Number(res.beta_landed_tariff),
    );
    root.insert("beta_cif_fx".into(), JsonValue::Number(res.beta_cif_fx));
    root.insert(
        "beta_landed_fx".into(),
        JsonValue::Number(res.beta_landed_fx),
    );
    root.insert(
        "eta_quantity_tariff".into(),
        JsonValue::Number(res.eta_quantity_tariff),
    );
    root.insert(
        "eta_value_tariff".into(),
        JsonValue::Number(res.eta_value_tariff),
    );
    root.insert(
        "identity_gap_landed_vs_cif".into(),
        JsonValue::Number(res.identity_gap_landed_vs_cif),
    );
    root.insert(
        "identity_gap_value_vs_qty".into(),
        JsonValue::Number(res.identity_gap_value_vs_qty),
    );
    root.insert(
        "importer_incidence_share".into(),
        JsonValue::Number(res.importer_incidence_share),
    );
    root.insert(
        "exporter_incidence_share".into(),
        JsonValue::Number(res.exporter_incidence_share),
    );
    root.insert(
        "implied_supply_demand_ratio".into(),
        if res.implied_supply_demand_ratio.is_finite() {
            JsonValue::Number(res.implied_supply_demand_ratio)
        } else {
            JsonValue::Null
        },
    );
    root.insert(
        "harberger_dwl_share".into(),
        JsonValue::Number(res.harberger_dwl_share),
    );
    root.insert(
        "terms_of_trade_gain_share".into(),
        JsonValue::Number(res.terms_of_trade_gain_share),
    );
    root.insert("used_iv".into(), JsonValue::Bool(res.used_iv));
    Ok(JsonValue::Object(root))
}
