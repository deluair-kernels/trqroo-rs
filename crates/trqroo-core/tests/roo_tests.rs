use trqroo_core::roo::{
    evaluate_roo, CtcRule, CumulationMode, FirmSizeDist, InputComponent, OriginStatus,
    RooProductSpec, RvcMethod,
};

fn sample_inputs() -> Vec<InputComponent> {
    vec![
        InputComponent {
            name: "engine_block".into(),
            hs_code: "840734".into(),
            origin_status: OriginStatus::Originating,
            value_pta: 30.0,
            value_row: 32.0,
            switchable: false,
            focused_material: false,
            substitution_sigma: None,
        },
        InputComponent {
            name: "wire_harness".into(),
            hs_code: "854430".into(),
            origin_status: OriginStatus::NonOriginatingRow,
            value_pta: 22.0,
            value_row: 20.0, // 10% surcharge
            switchable: true,
            focused_material: true,
            substitution_sigma: None,
        },
        InputComponent {
            name: "seat_assembly".into(),
            hs_code: "940120".into(),
            origin_status: OriginStatus::NonOriginatingRow,
            value_pta: 28.0,
            value_row: 20.0, // 40% surcharge
            switchable: true,
            focused_material: false,
            substitution_sigma: None,
        },
        InputComponent {
            name: "infotainment".into(),
            hs_code: "870399".into(), // Same HS4 heading 8703 as output!
            origin_status: OriginStatus::NonOriginatingRow,
            value_pta: 16.5,
            value_row: 15.0, // 10% surcharge, fails CTH unless switched or under de minimis
            switchable: true,
            focused_material: true,
            substitution_sigma: None,
        },
    ]
}

#[test]
fn roo_conconi_minimum_distortion_and_ctc() {
    let spec = RooProductSpec {
        output_hs: "870323".into(),
        adjusted_value: 100.0,
        net_cost: 90.0,
        rvc_method: RvcMethod::BuildDown,
        rvc_threshold: 0.70, // Unconstrained VNM = 20 + 20 + 15 = 55 => RVC = 0.45
        ctc_rule: CtcRule::Cth,
        de_minimis_share: 0.07, // 7.0 < 15.0, so infotainment exceeds de minimis!
        cumulation: CumulationMode::Bilateral,
        mfn_tariff: 0.15,
        pta_tariff: 0.0,
        fixed_cert_cost: 1500.0,
        firm_distribution: FirmSizeDist::Pareto {
            x_min: 10_000.0,
            shape: 2.2,
        },
        inputs: sample_inputs(),
    };

    let eval = evaluate_roo(&spec).expect("ROO evaluation must succeed");
    assert!(!eval.compliant_unconstrained);
    assert!(eval.compliance_feasible);
    assert!(!eval.ctc_passed_unconstrained);
    assert!(eval.ctc_passed_compliant);
    assert!((eval.rvc_unconstrained - 0.45).abs() < 1e-12);
    assert!(eval.rvc_compliant >= 0.70 - 1e-12);

    // Step 1 switches at least (15 - 7) / 15 of infotainment for CTC,
    // Step 2 finishes cheap 10% inputs (wire_harness + rest of infotainment) before expensive seat_assembly!
    assert!(eval.sourcing_distortion_wedge > 0.0);
    assert!(eval.sourcing_distortion_wedge < 0.05);
    assert!(eval.pur_value_share > 0.5 && eval.pur_value_share <= 1.0);
    assert!(eval.effective_tariff < spec.mfn_tariff && eval.effective_tariff >= spec.pta_tariff);
}

#[test]
fn roo_distortion_exceeding_margin_drives_pur_to_zero() {
    let mut inputs = sample_inputs();
    // Make PTA inputs prohibitively expensive
    inputs[1].value_pta = 40.0;
    inputs[2].value_pta = 40.0;
    inputs[3].value_pta = 30.0;
    let spec = RooProductSpec {
        output_hs: "870323".into(),
        adjusted_value: 100.0,
        net_cost: 90.0,
        rvc_method: RvcMethod::NetCost,
        rvc_threshold: 0.75,
        ctc_rule: CtcRule::Cth,
        de_minimis_share: 0.0,
        cumulation: CumulationMode::Bilateral,
        mfn_tariff: 0.05,
        pta_tariff: 0.0,
        fixed_cert_cost: 500.0,
        firm_distribution: FirmSizeDist::LogNormal {
            mu: 10.5,
            sigma: 1.2,
        },
        inputs,
    };

    let eval = evaluate_roo(&spec).expect("ROO evaluation must succeed");
    assert!(eval.net_preference_margin < 0.0);
    assert_eq!(eval.pur_value_share, 0.0);
    assert!((eval.effective_tariff - spec.mfn_tariff).abs() < 1e-12);
}

#[test]
fn roo_diagonal_cumulation_lowers_cost() {
    let inputs = vec![
        InputComponent {
            name: "partner_fabric".into(),
            hs_code: "520811".into(),
            origin_status: OriginStatus::DiagonalPartner,
            value_pta: 40.0,
            value_row: 40.0,
            switchable: false,
            focused_material: false,
            substitution_sigma: None,
        },
        InputComponent {
            name: "row_trim".into(),
            hs_code: "580610".into(),
            origin_status: OriginStatus::NonOriginatingRow,
            value_pta: 24.0,
            value_row: 20.0,
            switchable: true,
            focused_material: false,
            substitution_sigma: None,
        },
    ];
    let bilateral = RooProductSpec {
        output_hs: "620520".into(),
        adjusted_value: 100.0,
        net_cost: 90.0,
        rvc_method: RvcMethod::BuildUp,
        rvc_threshold: 0.40,
        ctc_rule: CtcRule::Cc,
        de_minimis_share: 0.10,
        cumulation: CumulationMode::Bilateral,
        mfn_tariff: 0.12,
        pta_tariff: 0.0,
        fixed_cert_cost: 800.0,
        firm_distribution: FirmSizeDist::Empirical {
            values: vec![5000.0, 15000.0, 50000.0],
        },
        inputs: inputs.clone(),
    };
    let mut diagonal = bilateral.clone();
    diagonal.cumulation = CumulationMode::Diagonal;

    let ev_bi = evaluate_roo(&bilateral).expect("bilateral");
    let ev_di = evaluate_roo(&diagonal).expect("diagonal");
    assert!(!ev_bi.compliance_feasible);
    assert!(ev_di.compliance_feasible);
    assert!(ev_di.compliant_unconstrained);
    assert!(ev_di.pur_value_share > ev_bi.pur_value_share);
}

#[test]
fn roo_conconi_ces_attenuation_consistent_across_ctc_rvc_and_cost() {
    let inputs_no_ces = sample_inputs();
    let mut inputs_ces = sample_inputs();
    for inp in &mut inputs_ces {
        if inp.switchable {
            inp.substitution_sigma = Some(4.0);
        }
    }

    let base_spec = RooProductSpec {
        output_hs: "870323".into(),
        adjusted_value: 100.0,
        net_cost: 90.0,
        rvc_method: RvcMethod::BuildUp,
        rvc_threshold: 0.65,
        ctc_rule: CtcRule::Cth,
        de_minimis_share: 0.05,
        cumulation: CumulationMode::Bilateral,
        mfn_tariff: 0.15,
        pta_tariff: 0.0,
        fixed_cert_cost: 1200.0,
        firm_distribution: FirmSizeDist::Pareto {
            x_min: 8000.0,
            shape: 2.0,
        },
        inputs: inputs_no_ces.clone(),
    };
    let mut ces_spec = base_spec.clone();
    ces_spec.inputs = inputs_ces;

    let ev_no = evaluate_roo(&base_spec).expect("no-CES BuildUp");
    let ev_ces = evaluate_roo(&ces_spec).expect("CES BuildUp");

    assert!(ev_ces.compliance_feasible);
    assert!(ev_ces.rvc_compliant >= 0.65 - 1e-12);
    assert!(ev_ces.sourcing_distortion_wedge < ev_no.sourcing_distortion_wedge);
    assert!(ev_ces.pur_value_share > ev_no.pur_value_share);

    // Check internal consistency: compliant_input_cost matches sum of per-input compliant_cost
    let sum_inputs: f64 = ev_ces
        .input_decisions
        .iter()
        .map(|d| d.compliant_cost)
        .sum();
    assert!((sum_inputs - ev_ces.compliant_input_cost).abs() < 1e-12);

    // Check BuildUp RVC uses the same attenuated PTA cost in VOM
    let vom_from_decisions: f64 = inputs_no_ces
        .iter()
        .zip(ev_ces.input_decisions.iter())
        .map(|(inp, dec)| {
            if !inp.switchable && matches!(inp.origin_status, OriginStatus::Originating) {
                dec.compliant_cost
            } else {
                // Only switched fraction counts as originating; non-switched fraction was ROW
                let theta = dec.pta_switch_share;
                if theta > 0.0 {
                    dec.compliant_cost - (1.0 - theta) * inp.value_row
                } else {
                    0.0
                }
            }
        })
        .sum();
    assert!((vom_from_decisions / ces_spec.adjusted_value - ev_ces.rvc_compliant).abs() < 1e-12);
}
