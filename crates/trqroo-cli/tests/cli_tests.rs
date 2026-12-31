use std::fs;
use std::process::Command;
use trqroo_core::json::JsonValue;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_trqroo")
}

#[test]
fn cli_runs_all_subcommands_cleanly() {
    let tmp = std::env::temp_dir().join(format!("trqroo_cli_test_{}", std::process::id()));
    fs::create_dir_all(&tmp).expect("create temp dir");

    // 1. TRQ
    let trq_in = tmp.join("trq.json");
    fs::write(
        &trq_in,
        r#"{
            "quota_volume": 250.0,
            "in_quota_ad_valorem": 0.05,
            "over_quota_ad_valorem": 0.50,
            "demand": {"type": "iso_elastic", "scale": 1000.0, "elasticity": 1.5},
            "supply": {"type": "perfectly_elastic", "world_price": 2.0},
            "rent_allocation": {"type": "auctioned", "auction_fee_rate": 0.0}
        }"#,
    )
    .expect("write trq");
    let out = Command::new(bin_path())
        .args(["trq", "--input", trq_in.to_str().expect("utf8")])
        .output()
        .expect("run trq");
    assert!(out.status.success());
    let parsed = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("valid json");
    let res_arr = parsed
        .as_object()
        .expect("obj")
        .get("results")
        .expect("results")
        .as_array()
        .expect("arr");
    assert_eq!(res_arr.len(), 1);
    assert_eq!(
        res_arr[0]
            .as_object()
            .expect("obj")
            .get("regime")
            .expect("regime")
            .as_usize()
            .expect("usize"),
        2
    );

    // 2. ROO
    let roo_in = tmp.join("roo.json");
    fs::write(
        &roo_in,
        r#"{
            "output_hs": "870323",
            "adjusted_value": 100.0,
            "rvc_method": "build_down",
            "rvc_threshold": 0.60,
            "ctc_rule": "cth",
            "de_minimis_share": 0.10,
            "mfn_tariff": 0.15,
            "pta_tariff": 0.0,
            "fixed_cert_cost": 1000.0,
            "firm_distribution": {"type": "pareto", "x_min": 5000.0, "shape": 2.0},
            "inputs": [
                {"name": "mat_a", "hs_code": "720810", "origin_status": "non_originating_row", "value_pta": 55.0, "value_row": 50.0}
            ]
        }"#,
    )
    .expect("write roo");
    let out_roo = Command::new(bin_path())
        .args(["roo", "--input", roo_in.to_str().expect("utf8")])
        .output()
        .expect("run roo");
    assert!(out_roo.status.success());

    // 3. Armington
    let arm_in = tmp.join("arm.json");
    fs::write(
        &arm_in,
        r#"{
            "sectors": [{
                "hs6": "720810",
                "exporters": [{"supply_elasticity": 2.0, "cet_elasticity": 4.0}, {"supply_elasticity": 3.0, "cet_elasticity": 4.0}],
                "importers": [{"composite_demand_elasticity": -1.1, "armington_sigma": 3.5}],
                "flows": [
                    {"exporter_idx": 0, "importer_idx": 0, "base_value_cif": 100.0, "base_ad_valorem": 0.10, "shock_ad_valorem": 0.0},
                    {"exporter_idx": 1, "importer_idx": 0, "base_value_cif": 120.0, "base_ad_valorem": 0.10, "shock_ad_valorem": 0.10}
                ]
            }]
        }"#,
    )
    .expect("write arm");
    let out_arm = Command::new(bin_path())
        .args(["armington", "--input", arm_in.to_str().expect("utf8")])
        .output()
        .expect("run arm");
    assert!(out_arm.status.success());

    // 4. Multi-TRQ
    let mtrq_in = tmp.join("multi_trq.json");
    fs::write(
        &mtrq_in,
        r#"{
            "armington_sigma": 3.0,
            "composite_demand_elasticity": -1.1,
            "global_quota": 150.0,
            "exporters": [
                {"base_quantity": 100.0, "base_world_price": 1.0, "supply_elasticity": 2.5, "in_quota_ad_valorem": 0.05, "over_quota_ad_valorem": 0.40, "bilateral_quota": 70.0, "shares_global_quota": true},
                {"base_quantity": 90.0, "base_world_price": 1.0, "supply_elasticity": 3.0, "in_quota_ad_valorem": 0.05, "over_quota_ad_valorem": 0.45, "shares_global_quota": true}
            ]
        }"#,
    )
    .expect("write multi_trq");
    let out_mtrq = Command::new(bin_path())
        .args(["multi-trq", "--input", mtrq_in.to_str().expect("utf8")])
        .output()
        .expect("run multi-trq");
    assert!(out_mtrq.status.success());

    // 5. Fill-Rate MLE
    let fr_in = tmp.join("fill_rate.json");
    fs::write(
        &fr_in,
        r#"{
            "observations": [
                {"observed_fill_rate": 0.55, "in_quota_tariff": 0.10, "over_quota_tariff": 0.50, "log_demand_to_quota_proxy": -0.4, "over_quota_active": false},
                {"observed_fill_rate": 0.72, "in_quota_tariff": 0.08, "over_quota_tariff": 0.50, "log_demand_to_quota_proxy": -0.1, "over_quota_active": false},
                {"observed_fill_rate": 0.88, "in_quota_tariff": 0.05, "over_quota_tariff": 0.50, "log_demand_to_quota_proxy": 0.1, "over_quota_active": false},
                {"observed_fill_rate": 1.00, "in_quota_tariff": 0.05, "over_quota_tariff": 0.45, "log_demand_to_quota_proxy": 0.3, "over_quota_active": false},
                {"observed_fill_rate": 1.00, "in_quota_tariff": 0.02, "over_quota_tariff": 0.35, "log_demand_to_quota_proxy": 0.8, "over_quota_active": true},
                {"observed_fill_rate": 0.63, "in_quota_tariff": 0.12, "over_quota_tariff": 0.55, "log_demand_to_quota_proxy": -0.25, "over_quota_active": false}
            ]
        }"#,
    )
    .expect("write fill_rate");
    let out_fr = Command::new(bin_path())
        .args(["fill-rate", "--input", fr_in.to_str().expect("utf8")])
        .output()
        .expect("run fill-rate");
    assert!(out_fr.status.success());

    // 6. Passthrough
    let pt_in = tmp.join("pt.json");
    fs::write(
        &pt_in,
        r#"{
            "panel": {
                "d_ln_cif_price": [-0.03, 0.01, -0.06, 0.02, -0.01, 0.04],
                "d_ln_landed_price": [0.07, 0.01, 0.14, 0.02, 0.04, 0.04],
                "d_ln_quantity": [-0.22, 0.02, -0.44, -0.01, -0.11, 0.03],
                "d_ln_value": [-0.25, 0.03, -0.50, 0.01, -0.12, 0.07],
                "d_ln_tariff": [0.10, 0.00, 0.20, 0.00, 0.05, 0.00],
                "d_ln_fx": [0.01, 0.02, -0.01, 0.03, 0.00, 0.04],
                "fe_groups": [[0, 0, 1, 1, 2, 2]]
            }
        }"#,
    )
    .expect("write pt");
    let out_pt = Command::new(bin_path())
        .args(["passthrough", "--input", pt_in.to_str().expect("utf8")])
        .output()
        .expect("run passthrough");
    assert!(out_pt.status.success());

    // 7. Error exit code check
    let bad = Command::new(bin_path())
        .args(["unknown-cmd", "--input", arm_in.to_str().expect("utf8")])
        .output()
        .expect("run bad");
    assert!(!bad.status.success());

    let _ = fs::remove_dir_all(&tmp);
}
