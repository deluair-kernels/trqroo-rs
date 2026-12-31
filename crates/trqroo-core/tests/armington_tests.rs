use trqroo_core::armington::{
    solve_hs6_sector, solve_portfolio_parallel, BilateralFlow, CbamParams, ExporterSupplyParams,
    Hs6Sector, ImporterDemandParams,
};

fn build_sample_sector(cet_omega: f64, with_domestic: bool) -> Hs6Sector {
    Hs6Sector {
        hs6: "720810".into(),
        exporters: vec![
            ExporterSupplyParams {
                supply_elasticity: 2.0,
                cet_elasticity: cet_omega,
            },
            ExporterSupplyParams {
                supply_elasticity: 3.5,
                cet_elasticity: cet_omega,
            },
        ],
        importers: vec![
            ImporterDemandParams {
                composite_demand_elasticity: -1.1,
                armington_sigma: 4.0,
                domestic_supply_value: if with_domestic { 400.0 } else { 0.0 },
                domestic_armington_sigma: 2.5,
                domestic_supply_elasticity: 1.5,
            },
            ImporterDemandParams {
                composite_demand_elasticity: -0.9,
                armington_sigma: 3.0,
                domestic_supply_value: 0.0,
                domestic_armington_sigma: 2.0,
                domestic_supply_elasticity: 2.0,
            },
        ],
        flows: vec![
            // Exp 0 -> Imp 0: tariff cut + CBAM introduction
            BilateralFlow {
                exporter_idx: 0,
                importer_idx: 0,
                base_value_cif: 120.0,
                base_fob_price: 1.0,
                cif_margin: 0.05,
                base_ad_valorem: 0.12,
                shock_ad_valorem: 0.04,
                base_specific: 0.02,
                shock_specific: 0.02,
                base_ad_cvd_ad_valorem: 0.0,
                shock_ad_cvd_ad_valorem: 0.0,
                base_ad_cvd_specific: 0.0,
                shock_ad_cvd_specific: 0.0,
                cbam_base: CbamParams::default(),
                cbam_shock: CbamParams {
                    importer_carbon_price: 0.08,
                    exporter_carbon_price_paid: 0.02,
                    embedded_emissions_per_unit: 1.5,
                    free_allocation_benchmark: 0.5,
                },
                trq_wedge_base: 0.0,
                trq_wedge_shock: 0.0,
            },
            // Exp 1 -> Imp 0: faces AD/CVD hike, no tariff cut
            BilateralFlow {
                exporter_idx: 1,
                importer_idx: 0,
                base_value_cif: 150.0,
                base_fob_price: 1.0,
                cif_margin: 0.06,
                base_ad_valorem: 0.10,
                shock_ad_valorem: 0.10,
                base_specific: 0.0,
                shock_specific: 0.0,
                base_ad_cvd_ad_valorem: 0.0,
                shock_ad_cvd_ad_valorem: 0.15,
                base_ad_cvd_specific: 0.0,
                shock_ad_cvd_specific: 0.03,
                cbam_base: CbamParams::default(),
                cbam_shock: CbamParams::default(),
                trq_wedge_base: 0.0,
                trq_wedge_shock: 0.0,
            },
            // Exp 0 -> Imp 1: unchanged baseline flow (couples through CET / exporter supply)
            BilateralFlow {
                exporter_idx: 0,
                importer_idx: 1,
                base_value_cif: 90.0,
                base_fob_price: 1.0,
                cif_margin: 0.04,
                base_ad_valorem: 0.05,
                shock_ad_valorem: 0.05,
                base_specific: 0.0,
                shock_specific: 0.0,
                base_ad_cvd_ad_valorem: 0.0,
                shock_ad_cvd_ad_valorem: 0.0,
                base_ad_cvd_specific: 0.0,
                shock_ad_cvd_specific: 0.0,
                cbam_base: CbamParams::default(),
                cbam_shock: CbamParams::default(),
                trq_wedge_base: 0.0,
                trq_wedge_shock: 0.0,
            },
            // Exp 1 -> Imp 1: unchanged baseline flow
            BilateralFlow {
                exporter_idx: 1,
                importer_idx: 1,
                base_value_cif: 110.0,
                base_fob_price: 1.0,
                cif_margin: 0.04,
                base_ad_valorem: 0.05,
                shock_ad_valorem: 0.05,
                base_specific: 0.0,
                shock_specific: 0.0,
                base_ad_cvd_ad_valorem: 0.0,
                shock_ad_cvd_ad_valorem: 0.0,
                base_ad_cvd_specific: 0.0,
                shock_ad_cvd_specific: 0.0,
                cbam_base: CbamParams::default(),
                cbam_shock: CbamParams::default(),
                trq_wedge_base: 0.0,
                trq_wedge_shock: 0.0,
            },
        ],
    }
}

#[test]
fn zero_shock_preserves_exact_baseline() {
    let mut sec = build_sample_sector(4.0, true);
    for f in &mut sec.flows {
        f.shock_ad_valorem = f.base_ad_valorem;
        f.shock_specific = f.base_specific;
        f.shock_ad_cvd_ad_valorem = f.base_ad_cvd_ad_valorem;
        f.shock_ad_cvd_specific = f.base_ad_cvd_specific;
        f.cbam_shock = f.cbam_base;
        f.trq_wedge_shock = f.trq_wedge_base;
    }
    let sol = solve_hs6_sector(&sec).expect("baseline must solve");
    assert!(sol.max_market_clearing_residual < 1e-12);
    assert!(sol.net_global_welfare_change.abs() < 1e-12);
    for f in &sol.flows {
        assert!((f.new_quantity - f.base_quantity).abs() < 1e-12);
        assert!(f.trade_creation_qty.abs() < 1e-12);
        assert!(f.trade_diversion_qty.abs() < 1e-12);
    }
}

#[test]
fn cet_vs_gsim_and_welfare_identities() {
    let sol_cet = solve_hs6_sector(&build_sample_sector(3.0, true)).expect("CET must solve");
    let sol_gsim =
        solve_hs6_sector(&build_sample_sector(f64::INFINITY, false)).expect("GSIM must solve");

    assert!(sol_cet.max_market_clearing_residual < 1e-10);
    assert!(sol_gsim.max_market_clearing_residual < 1e-10);

    // Check TC + TD == dq identically on every flow
    for f in &sol_cet.flows {
        assert!(
            ((f.trade_creation_qty + f.trade_diversion_qty) - (f.new_quantity - f.base_quantity))
                .abs()
                < 1e-11
        );
    }
    // Check CBAM & AD/CVD revenue sign
    assert!(sol_cet.flows[0].new_cbam_revenue > 0.0);
    assert!(sol_cet.flows[1].new_ad_cvd_revenue > 0.0);

    // Trade deflection check under CET: when transformation elasticity omega > supply elasticity eta,
    // AD/CVD barrier in Importer 0 deflects Exporter 1's output toward Importer 1.
    let mut defl_sec = build_sample_sector(5.0, true);
    defl_sec.exporters[1].supply_elasticity = 0.8;
    let sol_defl = solve_hs6_sector(&defl_sec).expect("deflection CET must solve");
    assert!(sol_defl.max_market_clearing_residual < 1e-10);
    assert!(sol_defl.flows[3].new_quantity > sol_defl.flows[3].base_quantity);
}

#[test]
fn ev_continuity_as_domestic_supply_vanishes() {
    let mut sec0 = build_sample_sector(3.5, false);
    sec0.importers[0].composite_demand_elasticity = -1.8;
    let mut sec_tiny = build_sample_sector(3.5, true);
    sec_tiny.importers[0].composite_demand_elasticity = -1.8;
    sec_tiny.importers[0].domestic_supply_value = 1e-8;

    let sol0 = solve_hs6_sector(&sec0).expect("no-dom must solve");
    let sol_tiny = solve_hs6_sector(&sec_tiny).expect("tiny-dom must solve");
    let iw0 = &sol0.importer_welfare[0];
    let iwt = &sol_tiny.importer_welfare[0];
    assert!((iwt.equivalent_variation - iwt.consumer_surplus_change).abs() < 1e-12);
    assert!((iwt.compensating_variation - iwt.consumer_surplus_change).abs() < 1e-12);
    assert!((iwt.equivalent_variation - iw0.equivalent_variation).abs() < 1e-6);
}

#[test]
fn infinite_supply_elasticity_with_finite_cet() {
    let mut sec = build_sample_sector(3.0, false);
    sec.exporters[0].supply_elasticity = f64::INFINITY;
    sec.exporters[0].cet_elasticity = 3.5;

    let sol = solve_hs6_sector(&sec).expect("inf supply + finite CET must solve");
    assert!(sol.max_market_clearing_residual < 1e-11);
    let ew0 = &sol.exporter_welfare[0];
    assert!(
        (ew0.export_price_index - 1.0).abs() < 1e-11,
        "P^S_0 must remain 1.0 under perfectly elastic capacity, got {}",
        ew0.export_price_index
    );
    assert_eq!(ew0.producer_surplus_change, 0.0);
    // Total export quantity/value must adjust endogenously to the tariff cut + CBAM
    assert!((ew0.new_fob_value - ew0.base_fob_value).abs() > 1e-2);
}

#[test]
fn parallel_portfolio_matches_single_thread() {
    let base = build_sample_sector(3.5, true);
    let mut sectors = Vec::with_capacity(200);
    for idx in 0..200 {
        let mut s = base.clone();
        s.hs6 = format!("{:06}", 100000 + idx);
        s.flows[0].shock_ad_valorem = 0.02 + 0.0002 * (idx as f64);
        sectors.push(s);
    }
    let single = solve_portfolio_parallel(&sectors, 1).expect("single thread");
    let multi = solve_portfolio_parallel(&sectors, 4).expect("multi thread");
    assert!((single.total_equivalent_variation - multi.total_equivalent_variation).abs() < 1e-12);
    assert!((single.total_global_welfare_change - multi.total_global_welfare_change).abs() < 1e-12);
    assert!(multi.max_market_clearing_residual < 1e-10);
}
