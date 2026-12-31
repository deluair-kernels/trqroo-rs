use trqroo_core::trq::{
    estimate_trq_fill_rate, solve_multi_trq_mcp, solve_trq_mcp, DemandSpec, MultiTrqExporter,
    MultiTrqSpec, RentAllocation, SupplySpec, TrqObservation, TrqRegime, TrqSpec,
};

#[test]
fn trq_three_regimes_and_rent_allocation() {
    let demand = DemandSpec::IsoElastic {
        scale: 1000.0,
        elasticity: 1.5,
    };
    let supply = SupplySpec::PerfectlyElastic { world_price: 2.0 };

    // At p1 = 2.1, D(2.1) = 1000 * 2.1^-1.5 = 328.597
    // At p2 = 3.0, D(3.0) = 1000 * 3.0^-1.5 = 192.450

    // Regime 1: Q = 400 > 328.6 => UnderFill
    let r1 = solve_trq_mcp(&TrqSpec {
        quota_volume: 400.0,
        in_quota_ad_valorem: 0.05,
        in_quota_specific: 0.0,
        over_quota_ad_valorem: 0.50,
        over_quota_specific: 0.0,
        demand,
        supply,
        rent_allocation: RentAllocation::Auctioned {
            auction_fee_rate: 0.0,
        },
    })
    .expect("R1 must solve");
    assert_eq!(r1.regime, TrqRegime::UnderFill);
    assert!(r1.shadow_quota_rent.abs() < 1e-12);
    assert!(r1.over_quota_volume.abs() < 1e-12);
    assert!(r1.kkt_residual < 1e-11);

    // Regime 2: Q = 250 in (192.45, 328.60) => BindingQuota
    let r2 = solve_trq_mcp(&TrqSpec {
        quota_volume: 250.0,
        in_quota_ad_valorem: 0.05,
        in_quota_specific: 0.0,
        over_quota_ad_valorem: 0.50,
        over_quota_specific: 0.0,
        demand,
        supply,
        rent_allocation: RentAllocation::Auctioned {
            auction_fee_rate: 0.02,
        },
    })
    .expect("R2 must solve");
    assert_eq!(r2.regime, TrqRegime::BindingQuota);
    assert!((r2.in_quota_volume - 250.0).abs() < 1e-12);
    assert!(r2.over_quota_volume.abs() < 1e-12);
    assert!(r2.shadow_quota_rent > 0.0 && r2.shadow_quota_rent < 0.90);
    assert!((r2.auction_revenue - 0.98 * r2.total_quota_rent).abs() < 1e-10);
    assert!(r2.kkt_residual < 1e-11);

    // Regime 3: Q = 120 < 192.45 => OverQuota
    let r3 = solve_trq_mcp(&TrqSpec {
        quota_volume: 120.0,
        in_quota_ad_valorem: 0.05,
        in_quota_specific: 0.0,
        over_quota_ad_valorem: 0.50,
        over_quota_specific: 0.0,
        demand,
        supply,
        rent_allocation: RentAllocation::HistoricalShare {
            exporter_rent_share: 0.75,
            hoarding_loss_rate: 0.10,
        },
    })
    .expect("R3 must solve");
    assert_eq!(r3.regime, TrqRegime::OverQuota);
    assert!((r3.effective_quota - 108.0).abs() < 1e-12);
    assert!((r3.in_quota_volume - 108.0).abs() < 1e-12);
    assert!(r3.over_quota_volume > 80.0);
    assert!((r3.shadow_quota_rent - 0.90).abs() < 1e-11);
    assert!((r3.exporter_rent_captured - 0.75 * r3.total_quota_rent).abs() < 1e-10);
    assert!(r3.kkt_residual < 1e-11);
}

#[test]
fn trq_endogenous_supply_and_lod_dissipation() {
    let sol = solve_trq_mcp(&TrqSpec {
        quota_volume: 200.0,
        in_quota_ad_valorem: 0.05,
        in_quota_specific: 0.10,
        over_quota_ad_valorem: 0.45,
        over_quota_specific: 0.25,
        demand: DemandSpec::Linear {
            intercept: 500.0,
            slope: 80.0,
        },
        supply: SupplySpec::IsoElastic {
            scale: 120.0,
            elasticity: 0.8,
        },
        rent_allocation: RentAllocation::LicenseOnDemand {
            admin_cost_per_unit: 0.04,
            dissipation_share: 0.35,
        },
    })
    .expect("endogenous supply TRQ must solve");
    assert!(sol.kkt_residual < 1e-10);
    assert!(sol.world_price > 0.0);
    assert!(sol.producer_surplus > 0.0);
    assert!(sol.dissipated_rent >= 0.0);
}

#[test]
fn multi_trq_coupled_global_and_bilateral() {
    let spec = MultiTrqSpec {
        armington_sigma: 3.0,
        composite_demand_elasticity: -1.1,
        global_quota: Some(150.0),
        exporters: vec![
            MultiTrqExporter {
                base_quantity: 100.0,
                base_world_price: 1.0,
                supply_elasticity: 2.5,
                in_quota_ad_valorem: 0.05,
                in_quota_specific: 0.0,
                over_quota_ad_valorem: 0.40,
                over_quota_specific: 0.0,
                bilateral_quota: Some(70.0),
                shares_global_quota: true,
            },
            MultiTrqExporter {
                base_quantity: 90.0,
                base_world_price: 1.0,
                supply_elasticity: 3.0,
                in_quota_ad_valorem: 0.05,
                in_quota_specific: 0.0,
                over_quota_ad_valorem: 0.45,
                over_quota_specific: 0.0,
                bilateral_quota: None,
                shares_global_quota: true,
            },
        ],
    };
    let sol = solve_multi_trq_mcp(&spec).expect("multi-trq MCP must converge");
    assert!(sol.max_kkt_residual < 1e-9);
    let m1_sum: f64 = sol.exporters.iter().map(|e| e.in_quota_volume).sum();
    assert!(m1_sum <= 150.0 + 1e-7);
    assert!(sol.exporters[0].in_quota_volume <= 70.0 + 1e-7);
}

#[test]
fn fill_rate_tobit_mle_recovers_monotone_probabilities() {
    let obs = vec![
        TrqObservation {
            observed_fill_rate: 0.55,
            in_quota_tariff: 0.10,
            over_quota_tariff: 0.50,
            log_demand_to_quota_proxy: -0.4,
            over_quota_active: false,
        },
        TrqObservation {
            observed_fill_rate: 0.72,
            in_quota_tariff: 0.08,
            over_quota_tariff: 0.50,
            log_demand_to_quota_proxy: -0.1,
            over_quota_active: false,
        },
        TrqObservation {
            observed_fill_rate: 0.88,
            in_quota_tariff: 0.05,
            over_quota_tariff: 0.50,
            log_demand_to_quota_proxy: 0.1,
            over_quota_active: false,
        },
        TrqObservation {
            observed_fill_rate: 1.0,
            in_quota_tariff: 0.05,
            over_quota_tariff: 0.45,
            log_demand_to_quota_proxy: 0.3,
            over_quota_active: false,
        },
        TrqObservation {
            observed_fill_rate: 1.0,
            in_quota_tariff: 0.02,
            over_quota_tariff: 0.35,
            log_demand_to_quota_proxy: 0.8,
            over_quota_active: true,
        },
        TrqObservation {
            observed_fill_rate: 0.63,
            in_quota_tariff: 0.12,
            over_quota_tariff: 0.55,
            log_demand_to_quota_proxy: -0.25,
            over_quota_active: false,
        },
        TrqObservation {
            observed_fill_rate: 1.0,
            in_quota_tariff: 0.03,
            over_quota_tariff: 0.40,
            log_demand_to_quota_proxy: 0.6,
            over_quota_active: true,
        },
    ];
    let est = estimate_trq_fill_rate(&obs).expect("MLE must converge");
    assert!(est.shock_std > 0.0);
    assert!(est.proxy_elasticity > 0.0);
    for (p, pred) in est
        .regime_probabilities
        .iter()
        .zip(est.predicted_fill_rates.iter())
    {
        let sum = p[0] + p[1] + p[2];
        assert!((sum - 1.0).abs() < 1e-12);
        assert!((0.0..=1.0).contains(pred));
    }
}

#[test]
fn fill_rate_tobit_mle_monte_carlo_recovery() {
    // True DGP: alpha = -0.15, beta_t = -2.4, beta_proxy = 1.15, sigma = 0.35
    let alpha_true = -0.15;
    let beta_t_true = -2.4;
    let beta_p_true = 1.15;
    let sigma_true = 0.35;

    let mut state: u64 = 0xCAFE_BABE_1234_5678;
    fn next_u(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_norm(state: &mut u64) -> f64 {
        let u1 = next_u(state).max(1e-12);
        let u2 = next_u(state);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    let mut obs = Vec::with_capacity(300);
    for _ in 0..300 {
        let t1 = 0.02 + 0.14 * next_u(&mut state);
        let t2 = t1 + 0.20 + 0.25 * next_u(&mut state);
        let proxy = -0.7 + 1.6 * next_u(&mut state);
        let eps = sigma_true * next_norm(&mut state);
        let ln_d1_q = alpha_true + beta_t_true * (1.0 + t1).ln() + beta_p_true * proxy + eps;
        let ln_d2_q = alpha_true + beta_t_true * (1.0 + t2).ln() + beta_p_true * proxy + eps;

        let (fill, over_active) = if ln_d1_q < 0.0 {
            (ln_d1_q.exp().max(1e-4), false)
        } else if ln_d2_q >= 0.0 {
            (1.0, true)
        } else {
            (1.0, false)
        };
        obs.push(TrqObservation {
            observed_fill_rate: fill,
            in_quota_tariff: t1,
            over_quota_tariff: t2,
            log_demand_to_quota_proxy: proxy,
            over_quota_active: over_active,
        });
    }

    let est = estimate_trq_fill_rate(&obs).expect("MC MLE must converge");
    assert!((est.intercept - alpha_true).abs() < 0.15);
    assert!((est.tariff_semi_elasticity - beta_t_true).abs() < 0.65);
    assert!((est.proxy_elasticity - beta_p_true).abs() < 0.15);
    assert!((est.shock_std - sigma_true).abs() < 0.10);
}

#[test]
fn trq_invalid_inputs_return_err() {
    let bad = solve_trq_mcp(&TrqSpec {
        quota_volume: -10.0,
        in_quota_ad_valorem: 0.0,
        in_quota_specific: 0.0,
        over_quota_ad_valorem: 0.2,
        over_quota_specific: 0.0,
        demand: DemandSpec::IsoElastic {
            scale: 100.0,
            elasticity: 1.5,
        },
        supply: SupplySpec::PerfectlyElastic { world_price: 1.0 },
        rent_allocation: RentAllocation::Auctioned {
            auction_fee_rate: 0.0,
        },
    });
    assert!(bad.is_err());
}
