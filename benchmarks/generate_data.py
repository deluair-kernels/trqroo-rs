#!/usr/bin/env python3
"""Deterministic seeded workload generator for trqroo-rs parity and scale benchmarks."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


def generate_trq_cases(rng: random.Random, count: int = 250) -> dict:
    cases = []
    for idx in range(count):
        regime_hint = idx % 3
        pw = 1.5 + 0.5 * rng.random()
        t1 = 0.02 + 0.06 * rng.random()
        t2 = t1 + 0.25 + 0.35 * rng.random()
        s1 = 0.02 * (idx % 2)
        s2 = s1 + 0.05 * (idx % 3)
        scale = 400.0 + 600.0 * rng.random()
        sigma = 1.2 + 1.0 * rng.random()
        p1 = pw * (1.0 + t1) + s1
        p2 = pw * (1.0 + t2) + s2
        d1 = scale * (p1 ** (-sigma))
        d2 = scale * (p2 ** (-sigma))
        if regime_hint == 0:
            quota = d1 * (1.15 + 0.3 * rng.random())
        elif regime_hint == 1:
            quota = 0.5 * (d1 + d2)
        else:
            quota = d2 * (0.45 + 0.35 * rng.random())

        alloc_kind = idx % 3
        if alloc_kind == 0:
            rent_alloc = {"type": "auctioned", "auction_fee_rate": 0.01}
        elif alloc_kind == 1:
            rent_alloc = {
                "type": "license_on_demand",
                "admin_cost_per_unit": 0.01,
                "dissipation_share": 0.25,
            }
        else:
            rent_alloc = {
                "type": "historical_share",
                "exporter_rent_share": 0.65,
                "hoarding_loss_rate": 0.05 if idx % 6 == 2 else 0.0,
            }

        supply = (
            {"type": "perfectly_elastic", "world_price": pw}
            if idx % 2 == 0
            else {"type": "iso_elastic", "scale": quota / (pw ** 1.2), "elasticity": 1.2}
        )

        cases.append(
            {
                "quota_volume": quota,
                "in_quota_ad_valorem": t1,
                "in_quota_specific": s1,
                "over_quota_ad_valorem": t2,
                "over_quota_specific": s2,
                "demand": {"type": "iso_elastic", "scale": scale, "elasticity": sigma},
                "supply": supply,
                "rent_allocation": rent_alloc,
            }
        )
    return {"cases": cases}


def generate_roo_products(rng: random.Random, count: int = 250) -> dict:
    products = []
    methods = ["build_down", "build_up", "net_cost", "focused_value"]
    ctc_rules = ["none", "cc", "cth", "ctsh"]
    for idx in range(count):
        av = 100.0 + 50.0 * rng.random()
        nc = av * 0.90
        rvc_method = methods[idx % len(methods)]
        ctc_rule = ctc_rules[idx % len(ctc_rules)]
        mfn = 0.08 + 0.14 * rng.random()
        pta = 0.01 * (idx % 3)
        inputs = [
            {
                "name": "core_originating",
                "hs_code": "840734",
                "origin_status": "originating",
                "value_pta": av * 0.28,
                "value_row": av * 0.30,
                "switchable": False,
                "focused_material": False,
            },
            {
                "name": "partner_mat",
                "hs_code": "854430",
                "origin_status": "diagonal_partner",
                "value_pta": av * 0.18,
                "value_row": av * 0.16,
                "switchable": True,
                "focused_material": True,
                "substitution_sigma": 4.0 if idx % 5 == 0 else None,
            },
            {
                "name": "row_mat_low_gap",
                "hs_code": "870399" if idx % 2 == 0 else "720810",
                "origin_status": "non_originating_row",
                "value_pta": av * (0.20 * (1.03 + 0.05 * rng.random())),
                "value_row": av * 0.20,
                "switchable": True,
                "focused_material": True,
                "substitution_sigma": 4.0 if idx % 5 == 0 else None,
            },
            {
                "name": "row_mat_high_gap",
                "hs_code": "940120",
                "origin_status": "non_originating_row",
                "value_pta": av * (0.18 * (1.15 + 0.25 * rng.random())),
                "value_row": av * 0.18,
                "switchable": True,
                "focused_material": False,
            },
        ]
        dist = (
            {"type": "pareto", "x_min": 8000.0, "shape": 2.1}
            if idx % 2 == 0
            else {"type": "log_normal", "mu": 10.2, "sigma": 1.1}
        )
        products.append(
            {
                "output_hs": "870323",
                "adjusted_value": av,
                "net_cost": nc,
                "rvc_method": rvc_method,
                "rvc_threshold": 0.55 + 0.15 * rng.random(),
                "ctc_rule": ctc_rule,
                "de_minimis_share": 0.07,
                "cumulation": "diagonal" if idx % 3 == 0 else "bilateral",
                "mfn_tariff": mfn,
                "pta_tariff": pta,
                "fixed_cert_cost": 900.0 + 600.0 * rng.random(),
                "firm_distribution": dist,
                "inputs": inputs,
            }
        )
    return {"products": products}


def generate_armington_sectors(
    rng: random.Random, num_sectors: int = 2000
) -> dict:
    sectors = []
    for idx in range(num_sectors):
        hs6 = f"{100000 + idx:06d}"
        cet_omega = 3.5 + 1.5 * rng.random()
        exporters = [
            {"supply_elasticity": 1.5 + 1.0 * rng.random(), "cet_elasticity": cet_omega},
            {"supply_elasticity": 2.0 + 1.5 * rng.random(), "cet_elasticity": cet_omega},
            {"supply_elasticity": 2.5 + 1.0 * rng.random(), "cet_elasticity": cet_omega},
            {"supply_elasticity": 3.0 + 1.0 * rng.random(), "cet_elasticity": cet_omega},
        ]
        importers = [
            {
                "composite_demand_elasticity": -1.15,
                "armington_sigma": 3.8,
                "domestic_supply_value": 250.0 + 100.0 * rng.random(),
                "domestic_armington_sigma": 2.4,
                "domestic_supply_elasticity": 1.6,
            },
            {
                "composite_demand_elasticity": -0.95,
                "armington_sigma": 3.2,
                "domestic_supply_value": 0.0,
                "domestic_armington_sigma": 2.0,
                "domestic_supply_elasticity": 2.0,
            },
        ]
        flows = []
        for ex_i in range(4):
            for im_j in range(2):
                base_val = 40.0 + 120.0 * rng.random()
                t0 = 0.06 + 0.10 * rng.random()
                t1 = t0 * (0.3 if (ex_i == 0 and im_j == 0) else 1.0)
                ad1 = 0.12 if (ex_i == 1 and im_j == 0 and idx % 4 == 0) else 0.0
                cbam_p = 0.075 if (im_j == 0 and ex_i in (1, 2) and idx % 3 == 0) else 0.0
                flows.append(
                    {
                        "exporter_idx": ex_i,
                        "importer_idx": im_j,
                        "base_value_cif": base_val,
                        "base_fob_price": 1.0,
                        "cif_margin": 0.05,
                        "base_ad_valorem": t0,
                        "shock_ad_valorem": t1,
                        "base_specific": 0.01,
                        "shock_specific": 0.01,
                        "base_ad_cvd_ad_valorem": 0.0,
                        "shock_ad_cvd_ad_valorem": ad1,
                        "base_ad_cvd_specific": 0.0,
                        "shock_ad_cvd_specific": 0.0,
                        "cbam_base": {
                            "importer_carbon_price": 0.0,
                            "exporter_carbon_price_paid": 0.0,
                            "embedded_emissions_per_unit": 0.0,
                            "free_allocation_benchmark": 0.0,
                        },
                        "cbam_shock": {
                            "importer_carbon_price": cbam_p,
                            "exporter_carbon_price_paid": 0.015 if cbam_p > 0 else 0.0,
                            "embedded_emissions_per_unit": 1.4 if cbam_p > 0 else 0.0,
                            "free_allocation_benchmark": 0.4 if cbam_p > 0 else 0.0,
                        },
                        "trq_wedge_base": 0.0,
                        "trq_wedge_shock": 0.0,
                    }
                )
        sectors.append(
            {
                "hs6": hs6,
                "exporters": exporters,
                "importers": importers,
                "flows": flows,
            }
        )
    return {"sectors": sectors}


def generate_multi_trq(rng: random.Random) -> dict:
    return {
        "armington_sigma": 3.2,
        "composite_demand_elasticity": -1.15,
        "global_quota": 160.0,
        "exporters": [
            {
                "base_quantity": 100.0,
                "base_world_price": 1.0,
                "supply_elasticity": 2.4,
                "in_quota_ad_valorem": 0.04,
                "in_quota_specific": 0.01,
                "over_quota_ad_valorem": 0.42,
                "over_quota_specific": 0.05,
                "bilateral_quota": 75.0,
                "shares_global_quota": True,
            },
            {
                "base_quantity": 95.0,
                "base_world_price": 1.0,
                "supply_elasticity": 2.8,
                "in_quota_ad_valorem": 0.05,
                "in_quota_specific": 0.0,
                "over_quota_ad_valorem": 0.45,
                "over_quota_specific": 0.04,
                "bilateral_quota": None,
                "shares_global_quota": True,
            },
            {
                "base_quantity": 55.0 + 10.0 * rng.random(),
                "base_world_price": 1.0,
                "supply_elasticity": 3.1,
                "in_quota_ad_valorem": 0.03,
                "in_quota_specific": 0.0,
                "over_quota_ad_valorem": 0.35,
                "over_quota_specific": 0.0,
                "bilateral_quota": 45.0,
                "shares_global_quota": False,
            },
        ],
    }


def generate_fill_rate_obs(rng: random.Random, count: int = 120) -> dict:
    alpha_t, beta_t, beta_p, sigma_t = -0.1, -2.3, 1.1, 0.35
    obs = []
    for _ in range(count):
        t1 = 0.02 + 0.14 * rng.random()
        t2 = t1 + 0.20 + 0.25 * rng.random()
        proxy = -0.6 + 1.5 * rng.random()
        eps = sigma_t * rng.gauss(0.0, 1.0)
        ln_d1 = alpha_t + beta_t * math.log(1.0 + t1) + beta_p * proxy + eps
        ln_d2 = alpha_t + beta_t * math.log(1.0 + t2) + beta_p * proxy + eps
        if ln_d1 < 0.0:
            fill, over_act = max(1e-4, math.exp(ln_d1)), False
        elif ln_d2 >= 0.0:
            fill, over_act = 1.0, True
        else:
            fill, over_act = 1.0, False
        obs.append(
            {
                "observed_fill_rate": fill,
                "in_quota_tariff": t1,
                "over_quota_tariff": t2,
                "log_demand_to_quota_proxy": proxy,
                "over_quota_active": over_act,
            }
        )
    return {"observations": obs}


def generate_passthrough_panel(rng: random.Random) -> dict:
    n_prod = 200
    n_exp = 10
    n_t = 3
    d_cif, d_landed, d_qty, d_val, d_tau, d_fx, d_iv = [], [], [], [], [], [], []
    fe_pair, fe_time, cl_prod, cl_time = [], [], [], []
    for p in range(n_prod):
        for c in range(n_exp):
            pair_id = p * n_exp + c
            fe_p = 0.03 * math.sin(pair_id * 0.13)
            fe_q = -0.04 * math.cos(pair_id * 0.17)
            for t in range(n_t):
                t_p = 0.015 * t
                t_q = -0.02 * t
                iv = 0.08 * (rng.random() - 0.5)
                fx = 0.07 * (rng.random() - 0.5)
                tau = iv + 0.08 * fx + 0.005 * (rng.random() - 0.5)
                eps_p = 0.003 * (rng.random() - 0.5)
                eps_q = 0.006 * (rng.random() - 0.5)

                cif = fe_p + t_p - 0.28 * tau + 0.52 * fx + eps_p
                landed = cif + tau
                qty = fe_q + t_q - 2.15 * tau - 0.45 * fx + eps_q
                val = cif + qty

                d_cif.append(cif)
                d_landed.append(landed)
                d_qty.append(qty)
                d_val.append(val)
                d_tau.append(tau)
                d_fx.append(fx)
                d_iv.append(iv)
                fe_pair.append(pair_id)
                fe_time.append(t)
                cl_prod.append(p)
                cl_time.append(t)

    # Domestic producer price panel (Amiti-Redding-Weinstein 2019)
    dom_p, dom_ft, dom_it, dom_fx, dom_fe, dom_cl = [], [], [], [], [], []
    for p in range(n_prod):
        for t in range(n_t):
            ft = 0.06 * (rng.random() - 0.5)
            it = 0.05 * (rng.random() - 0.5)
            fx = 0.07 * (rng.random() - 0.5)
            dp = 0.01 * t + 0.42 * ft + 0.28 * it + 0.18 * fx + 0.004 * (rng.random() - 0.5)
            dom_p.append(dp)
            dom_ft.append(ft)
            dom_it.append(it)
            dom_fx.append(fx)
            dom_fe.append(t)
            dom_cl.append(p)

    return {
        "panel": {
            "d_ln_cif_price": d_cif,
            "d_ln_landed_price": d_landed,
            "d_ln_quantity": d_qty,
            "d_ln_value": d_val,
            "d_ln_tariff": d_tau,
            "d_ln_fx": d_fx,
            "d_ln_tariff_iv": d_iv,
            "fe_groups": [fe_pair, fe_time],
            "cluster_1": cl_prod,
            "cluster_2": cl_time,
        },
        "domestic_panel": {
            "d_ln_domestic_price": dom_p,
            "d_ln_final_tariff": dom_ft,
            "d_ln_input_tariff": dom_it,
            "d_ln_fx": dom_fx,
            "fe_groups": [dom_fe],
            "cluster_1": dom_cl,
        },
    }


def write_all_datasets(out_dir: Path, seed: int = 20261231) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paths = {
        "trq": out_dir / "trq_cases.json",
        "multi_trq": out_dir / "multi_trq.json",
        "fill_rate": out_dir / "fill_rate.json",
        "roo": out_dir / "roo_products.json",
        "armington": out_dir / "armington_2000hs6.json",
        "passthrough": out_dir / "passthrough_panel.json",
    }
    paths["trq"].write_text(json.dumps(generate_trq_cases(rng)))
    paths["multi_trq"].write_text(json.dumps(generate_multi_trq(rng)))
    paths["fill_rate"].write_text(json.dumps(generate_fill_rate_obs(rng)))
    paths["roo"].write_text(json.dumps(generate_roo_products(rng)))
    paths["armington"].write_text(json.dumps(generate_armington_sectors(rng, 2000)))
    paths["passthrough"].write_text(json.dumps(generate_passthrough_panel(rng)))
    return paths


if __name__ == "__main__":
    target_dir = Path(__file__).resolve().parent / "_generated"
    generated = write_all_datasets(target_dir)
    for name, path in generated.items():
        print(f"generated {name}: {path} ({path.stat().st_size} bytes)")
