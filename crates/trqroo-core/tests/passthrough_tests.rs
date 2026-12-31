use trqroo_core::passthrough::{estimate_passthrough, DomesticPricePanel, PassthroughPanel};

#[test]
fn passthrough_hdfe_identities_and_iv_recovery() {
    // Construct balanced 30-product x 10-exporter x 6-period panel (N = 1800)
    // True DGP:
    // d_ln_cif = fe_pair + fe_time - 0.30 * d_ln_tau + 0.55 * d_ln_fx + eps_p
    // d_ln_landed = d_ln_cif + d_ln_tau  => beta_landed_tau == 1 + beta_cif_tau = 0.70
    // d_ln_qty = fe_pair + fe_time - 2.20 * d_ln_tau - 0.40 * d_ln_fx + eps_q
    // d_ln_val = d_ln_cif + d_ln_qty     => eta_val_tau == eta_q_tau + beta_cif_tau = -2.50
    let mut d_cif = Vec::new();
    let mut d_landed = Vec::new();
    let mut d_qty = Vec::new();
    let mut d_val = Vec::new();
    let mut d_tau = Vec::new();
    let mut d_fx = Vec::new();
    let mut d_iv = Vec::new();
    let mut fe_pair = Vec::new();
    let mut fe_time = Vec::new();
    let mut cluster_prod = Vec::new();
    let mut cluster_time = Vec::new();

    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 33) as f64) / ((1u64 << 31) as f64) - 0.5
    };

    for p in 0..30usize {
        for c in 0..10usize {
            let pair_id = p * 10 + c;
            let pair_fe_p = 0.02 * ((pair_id % 7) as f64 - 3.0);
            let pair_fe_q = -0.03 * ((pair_id % 5) as f64 - 2.0);
            for t in 0..6usize {
                let time_fe_p = 0.01 * (t as f64);
                let time_fe_q = -0.015 * (t as f64);
                let z_iv = 0.08 * next_u();
                let fx = 0.06 * next_u();
                let endog_noise = 0.005 * next_u();
                let tau = z_iv + 0.1 * fx + endog_noise;
                let eps_p = 0.002 * next_u();
                let eps_q = 0.004 * next_u();

                let cif = pair_fe_p + time_fe_p - 0.30 * tau + 0.55 * fx + eps_p;
                let landed = cif + tau;
                let qty = pair_fe_q + time_fe_q - 2.20 * tau - 0.40 * fx + eps_q;
                let val = cif + qty;

                d_cif.push(cif);
                d_landed.push(landed);
                d_qty.push(qty);
                d_val.push(val);
                d_tau.push(tau);
                d_fx.push(fx);
                d_iv.push(z_iv);
                fe_pair.push(pair_id);
                fe_time.push(t);
                cluster_prod.push(p);
                cluster_time.push(t);
            }
        }
    }

    let panel_ols = PassthroughPanel {
        d_ln_cif_price: d_cif.clone(),
        d_ln_landed_price: d_landed.clone(),
        d_ln_quantity: d_qty.clone(),
        d_ln_value: d_val.clone(),
        d_ln_tariff: d_tau.clone(),
        d_ln_fx: d_fx.clone(),
        d_ln_tariff_iv: None,
        fe_groups: vec![fe_pair.clone(), fe_time.clone()],
        cluster_1: Some(cluster_prod.clone()),
        cluster_2: Some(cluster_time.clone()),
        weights: None,
    };

    let dom_input_tau: Vec<f64> = d_tau
        .iter()
        .enumerate()
        .map(|(i, &t)| 0.5 * t + 0.02 * (((i * 7 + 3) % 11) as f64 / 11.0 - 0.5))
        .collect();
    let dom = DomesticPricePanel {
        d_ln_domestic_price: d_tau
            .iter()
            .zip(dom_input_tau.iter())
            .zip(d_fx.iter())
            .map(|((&t, &inp), &e)| 0.45 * t + 0.25 * inp + 0.15 * e)
            .collect(),
        d_ln_final_tariff: d_tau.clone(),
        d_ln_input_tariff: dom_input_tau,
        d_ln_fx: d_fx.clone(),
        fe_groups: vec![cluster_time.clone()],
        cluster_1: Some(cluster_prod.clone()),
        weights: None,
    };

    let res = estimate_passthrough(&panel_ols, Some(&dom)).expect("OLS HDFE must succeed");
    assert!(!res.used_iv);
    assert!(res.identity_gap_landed_vs_cif < 1e-12);
    assert!(res.identity_gap_value_vs_qty < 1e-12);
    assert!((res.beta_cif_tariff - (-0.30)).abs() < 0.02);
    assert!((res.beta_landed_tariff - 0.70).abs() < 0.02);
    assert!((res.beta_cif_fx - 0.55).abs() < 0.02);
    assert!((res.eta_quantity_tariff - (-2.20)).abs() < 0.03);
    assert!((res.importer_incidence_share - 0.70).abs() < 0.02);
    assert!((res.exporter_incidence_share - 0.30).abs() < 0.02);
    let dom_res = res.domestic_price_result.expect("domestic result expected");
    assert!((dom_res.psi_own_tariff - 0.45).abs() < 0.05);

    // 2SLS IV check
    let mut panel_iv = panel_ols;
    panel_iv.d_ln_tariff_iv = Some(d_iv);
    let res_iv = estimate_passthrough(&panel_iv, None).expect("2SLS HDFE must succeed");
    assert!(res_iv.used_iv);
    assert!(res_iv.identity_gap_landed_vs_cif < 1e-12);
    assert!(res_iv.identity_gap_value_vs_qty < 1e-12);
    assert!((res_iv.beta_cif_tariff - (-0.30)).abs() < 0.02);
}
