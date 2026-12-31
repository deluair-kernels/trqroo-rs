#!/usr/bin/env python3
"""Real benchmark and Python/NumPy+SciPy numerical parity suite for trqroo-rs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import scipy
from generate_data import write_all_datasets
from scipy import integrate, optimize, special

# ---------------------------------------------------------------------------
# Independent Python / NumPy + SciPy Reference Solvers
# ---------------------------------------------------------------------------


def ref_solve_trq_batch(doc: dict) -> list[dict]:
    out = []
    for c in doc["cases"]:
        q = c["quota_volume"]
        t1 = c["in_quota_ad_valorem"]
        s1 = c.get("in_quota_specific", 0.0)
        t2 = c["over_quota_ad_valorem"]
        s2 = c.get("over_quota_specific", 0.0)
        scale = c["demand"]["scale"]
        sigma = c["demand"]["elasticity"]
        rent = c["rent_allocation"]

        q_eff = (
            q * (1.0 - rent.get("hoarding_loss_rate", 0.0))
            if rent["type"] == "historical_share"
            else q
        )
        admin = (
            rent.get("admin_cost_per_unit", 0.0)
            if rent["type"] == "license_on_demand"
            else 0.0
        )
        s1_eff = s1 + admin

        sup = c["supply"]
        if sup["type"] == "perfectly_elastic":
            pw1 = sup["world_price"]
            pd1 = pw1 * (1.0 + t1) + s1_eff
            d1 = scale * (pd1 ** (-sigma))
            pw3 = pw1
            pd3 = pw3 * (1.0 + t2) + s2
            d3 = scale * (pd3 ** (-sigma))
        else:
            b_sup = sup["scale"]
            eta = sup["elasticity"]

            def solve_pw(
                t_val: float,
                s_val: float,
                d_scale: float = scale,
                d_sig: float = sigma,
                s_scale: float = b_sup,
                s_eta: float = eta,
            ) -> tuple[float, float, float]:
                def excess(lpw: float) -> float:
                    pw_v = math.exp(lpw)
                    pd_v = pw_v * (1.0 + t_val) + s_val
                    return d_scale * (pd_v ** (-d_sig)) - s_scale * (pw_v**s_eta)

                lpw_sol = optimize.brentq(excess, -25.0, 25.0, xtol=1e-13)
                pw_v = math.exp(lpw_sol)
                pd_v = pw_v * (1.0 + t_val) + s_val
                return pw_v, pd_v, d_scale * (pd_v ** (-d_sig))

            pw1, pd1, d1 = solve_pw(t1, s1_eff)
            pw3, pd3, d3 = solve_pw(t2, s2)

        if d1 < q_eff - 1e-12:
            regime, m1, m2, pw, pd, mu = 1, d1, 0.0, pw1, pd1, 0.0
        elif d3 > q_eff + 1e-12:
            regime, m1, m2, pw, pd = 3, q_eff, d3 - q_eff, pw3, pd3
            p1_at_3 = pw3 * (1.0 + t1) + s1_eff
            mu = max(0.0, pd3 - p1_at_3)
        else:
            regime, m1, m2 = 2, q_eff, 0.0
            pw = (
                sup["world_price"]
                if sup["type"] == "perfectly_elastic"
                else (q_eff / sup["scale"]) ** (1.0 / sup["elasticity"])
            )
            pd = (q_eff / scale) ** (-1.0 / sigma)
            p1_at_2 = pw * (1.0 + t1) + s1_eff
            mu = max(0.0, pd - p1_at_2)

        out.append(
            {
                "regime": regime,
                "in_quota_volume": m1,
                "over_quota_volume": m2,
                "shadow_quota_rent": mu,
                "world_price": pw,
                "domestic_price": pd,
            }
        )
    return out


def ref_solve_multi_trq(doc: dict) -> dict:
    sigma = doc["armington_sigma"]
    eps_agg = doc["composite_demand_elasticity"]
    gq = doc.get("global_quota")
    exporters = doc["exporters"]
    n = len(exporters)

    pd0 = np.array(
        [
            e["base_world_price"] * (1.0 + e["in_quota_ad_valorem"])
            + e.get("in_quota_specific", 0.0)
            for e in exporters
        ]
    )
    q0 = np.array([e["base_quantity"] for e in exporters])
    shares = (pd0 * q0) / np.sum(pd0 * q0)

    def fb(a: float, b: float, eps: float) -> float:
        return math.sqrt(a * a + b * b + eps * eps) - a - b

    def residual(state: np.ndarray, eps: float) -> np.ndarray:
        mu_g = state[5 * n] if gq is not None else 0.0
        pds = np.maximum(state[1 : 5 * n : 5], 1e-10)
        pm = np.sum(shares * (pds / pd0) ** (1.0 - sigma)) ** (1.0 / (1.0 - sigma))
        f = np.zeros_like(state)
        g_m1_sum = 0.0
        for i, ex in enumerate(exporters):
            pw = max(state[5 * i], 1e-10)
            pd = pds[i]
            m1 = state[5 * i + 2]
            m2 = state[5 * i + 3]
            mu = state[5 * i + 4]
            d_i = q0[i] * (pd / pd0[i]) ** (-sigma) * (pm ** (sigma + eps_agg))
            p1 = pw * (1.0 + ex["in_quota_ad_valorem"]) + ex.get(
                "in_quota_specific", 0.0
            )
            p2 = pw * (1.0 + ex["over_quota_ad_valorem"]) + ex.get(
                "over_quota_specific", 0.0
            )
            s_i = q0[i] * (pw / ex["base_world_price"]) ** ex["supply_elasticity"]
            f[5 * i] = (m1 + m2) - s_i
            f[5 * i + 1] = (m1 + m2) - d_i
            g_in = p1 + mu + (mu_g if ex.get("shares_global_quota", True) else 0.0) - pd
            f[5 * i + 2] = fb(m1, g_in, eps)
            f[5 * i + 3] = fb(m2, p2 - pd, eps)
            bi_q = ex.get("bilateral_quota")
            f[5 * i + 4] = fb(mu, bi_q - m1, eps) if bi_q is not None else mu
            if ex.get("shares_global_quota", True):
                g_m1_sum += m1
        if gq is not None:
            f[5 * n] = fb(mu_g, gq - g_m1_sum, eps)
        return f

    x = np.zeros(5 * n + (1 if gq is not None else 0))
    for i, ex in enumerate(exporters):
        x[5 * i] = ex["base_world_price"]
        x[5 * i + 1] = pd0[i]
        bi_q = ex.get("bilateral_quota")
        qg = min(q0[i], bi_q) if bi_q is not None else q0[i]
        x[5 * i + 2] = qg
        x[5 * i + 3] = max(0.0, q0[i] - qg)

    for eps in (1e-3, 1e-6, 1e-9, 0.0):
        sol = optimize.root(residual, x, args=(eps,), method="hybr", tol=1e-12)
        x = sol.x
    x = optimize.least_squares(
        residual, x, args=(0.0,), xtol=1e-14, ftol=1e-14, gtol=1e-14
    ).x

    return {
        "global_shadow_rent": max(0.0, float(x[5 * n])) if gq is not None else 0.0,
        "in_quota_volumes": [max(0.0, float(x[5 * i + 2])) for i in range(n)],
        "over_quota_volumes": [max(0.0, float(x[5 * i + 3])) for i in range(n)],
        "world_prices": [float(x[5 * i]) for i in range(n)],
    }


def ref_solve_fill_rate_mle(doc: dict) -> dict:
    obs = doc["observations"]
    fills = np.array([o["observed_fill_rate"] for o in obs])
    x_t = np.log(1.0 + np.array([o["in_quota_tariff"] for o in obs]))
    gap = np.log(
        (1.0 + np.array([o["over_quota_tariff"] for o in obs]))
        / (1.0 + np.array([o["in_quota_tariff"] for o in obs]))
    )
    proxy = np.array([o["log_demand_to_quota_proxy"] for o in obs])
    over_act = np.array([bool(o["over_quota_active"]) for o in obs])

    uncensored = fills < 1.0 - 1e-6
    r3_mask = (~uncensored) & over_act
    r2_mask = (~uncensored) & (~over_act)

    def neg_ll(theta: np.ndarray) -> float:
        alpha, bt, bp, lsig = theta
        sig = float(np.clip(math.exp(lsig), 1e-4, 20.0))
        mu = alpha + bt * x_t + bp * proxy
        ll = 0.0
        if np.any(uncensored):
            z = (np.log(fills[uncensored]) - mu[uncensored]) / sig
            pdf = np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * sig)
            ll += float(np.sum(np.log(np.maximum(pdf, 1e-300))))
        if np.any(r3_mask):
            z2 = (mu[r3_mask] + bt * gap[r3_mask]) / sig
            ll += float(np.sum(np.log(np.maximum(special.ndtr(z2), 1e-300))))
        if np.any(r2_mask):
            p_fill = special.ndtr(mu[r2_mask] / sig)
            p_ov = np.minimum(
                p_fill, special.ndtr((mu[r2_mask] + bt * gap[r2_mask]) / sig)
            )
            ll += float(np.sum(np.log(np.maximum(p_fill - p_ov, 1e-300))))
        return -ll

    res = optimize.minimize(
        neg_ll,
        np.array([0.0, -2.0, 1.0, math.log(0.4)]),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 3000},
    )

    def score(b):
        sig = math.exp(b[3])
        x = np.column_stack([np.ones(len(fills)), x_t, proxy])
        z = x.copy()
        z[:, 1] += gap
        hi = x @ b[:3] / sig
        lo = z @ b[:3] / sig
        u = np.log(fills) / sig - hi
        p = special.ndtr(hi) - special.ndtr(lo)
        a = np.zeros(len(fills))
        d = np.zeros_like(a)
        a[uncensored] = u[uncensored]
        a[r2_mask] = np.exp(-0.5 * hi[r2_mask] ** 2) / np.sqrt(2 * np.pi) / p[r2_mask]
        d[r2_mask] = -np.exp(-0.5 * lo[r2_mask] ** 2) / np.sqrt(2 * np.pi) / p[r2_mask]
        d[r3_mask] = (
            np.exp(-0.5 * lo[r3_mask] ** 2)
            / np.sqrt(2 * np.pi)
            / special.ndtr(lo[r3_mask])
        )
        return np.r_[
            (a @ x + d @ z) / sig,
            np.where(uncensored, u * u - 1, -a * hi - d * lo).sum(),
        ]

    root = optimize.root(score, res.x, tol=1e-12)
    assert np.max(np.abs(score(root.x))) < 1e-10
    a, bt, bp, lsig = root.x
    sig = float(np.clip(math.exp(lsig), 1e-4, 20.0))
    mu = a + bt * x_t + bp * proxy
    p_fill = special.ndtr(mu / sig)
    trunc = np.exp(mu + 0.5 * sig * sig) * special.ndtr((-mu - sig * sig) / sig)
    preds = np.clip(trunc + p_fill, 0.0, 1.0)
    return {
        "intercept": float(a),
        "tariff_semi_elasticity": float(bt),
        "proxy_elasticity": float(bp),
        "shock_std": sig,
        "predicted_fill_rates": [float(v) for v in preds],
    }


def _ref_ctc_ok(in_hs: str, out_hs: str, ctc_rule: str) -> bool:
    if ctc_rule == "none":
        return True
    k = {"cc": 2, "cth": 4, "ctsh": 6}[ctc_rule]
    return in_hs[:k] != out_hs[:k]


def _ref_effective_pta(inp: dict) -> float:
    sig = inp.get("substitution_sigma")
    v_row = inp["value_row"]
    v_pta = inp["value_pta"]
    if sig is not None and sig > 1.0 and v_row > 0.0 and v_pta > v_row:
        ratio = v_pta / v_row
        ces = (0.5 + 0.5 * (ratio ** (1.0 - sig))) ** (1.0 / (1.0 - sig))
        return max(v_row, min(v_pta, v_row * ces))
    return v_pta


def _ref_get_rvc(
    method: str, av: float, nc: float, vnm: float, vom: float, vnm_f: float
) -> float:
    if method == "build_down":
        return (av - vnm) / av
    if method == "build_up":
        return vom / av
    if method == "net_cost":
        return (nc - vnm) / nc
    return (av - vnm_f) / av


def ref_solve_roo_batch(doc: dict) -> list[dict]:
    out = []
    for p in doc["products"]:
        av = p["adjusted_value"]
        nc = p["net_cost"]
        mfn = p["mfn_tariff"]
        pta = p["pta_tariff"]
        cumul = p["cumulation"]
        ctc_rule = p["ctc_rule"]
        dm_cap = p["de_minimis_share"] * av
        out_hs = p["output_hs"]
        method = p["rvc_method"]

        base_pta = []
        vnm, vom, vnm_f, ctc_fail = 0.0, 0.0, 0.0, 0.0
        for inp in p["inputs"]:
            orig = inp["origin_status"] == "originating" or (
                inp["origin_status"] == "diagonal_partner"
                and cumul in ("diagonal", "full")
            )
            choose_pta = (
                orig
                if not inp.get("switchable", True)
                else (inp["value_pta"] <= inp["value_row"])
            )
            base_pta.append(choose_pta)
            cost = inp["value_pta"] if choose_pta else inp["value_row"]
            if choose_pta:
                vom += cost
            else:
                vnm += cost
                if inp.get("focused_material", False):
                    vnm_f += cost
                if not _ref_ctc_ok(inp["hs_code"], out_hs, ctc_rule):
                    ctc_fail += cost

        # Solve a bounded two-constraint LP independently of Rust's sorting.
        opportunity = []
        for chosen, inp in zip(base_pta, p["inputs"], strict=True):
            if chosen or not inp.get("switchable", True):
                continue
            row = inp["value_row"]
            partner = _ref_effective_pta(inp)
            fail = not _ref_ctc_ok(inp["hs_code"], out_hs, ctc_rule)
            gain = {
                "build_down": row / av,
                "net_cost": row / nc,
                "build_up": partner / av,
                "focused_value": row / av
                if inp.get("focused_material", False)
                else 0.0,
            }[method]
            opportunity.append([partner - row, -row * fail, -gain])
        costs, ctc, rvc = np.array(opportunity).T
        constraints = [
            dm_cap - ctc_fail,
            _ref_get_rvc(method, av, nc, vnm, vom, vnm_f) - p["rvc_threshold"],
        ]
        result = optimize.linprog(
            costs, A_ub=[ctc, rvc], b_ub=constraints, bounds=(0, 1), method="highs"
        )
        if not result.success:
            raise ValueError(result.message)
        wedge = result.fun / av
        margin = (1.0 + mfn) - (1.0 + pta) * (1.0 + wedge)
        if margin <= 0.0:
            pur_v = 0.0
        else:
            v_star = p["fixed_cert_cost"] / margin
            dist = p["firm_distribution"]
            if dist["type"] == "pareto":
                pur_v = (
                    1.0
                    if v_star <= dist["x_min"]
                    else (dist["x_min"] / v_star) ** (dist["shape"] - 1.0)
                )
            else:
                z = (math.log(v_star) - dist["mu"]) / dist["sigma"]
                pur_v = float(1.0 - special.ndtr(z - dist["sigma"]))
        out.append(
            {
                "sourcing_distortion_wedge": wedge,
                "pur_value_share": pur_v,
                "effective_tariff": pur_v * pta + (1.0 - pur_v) * mfn,
            }
        )
    return out


def ref_solve_armington_sector(sec: dict, use_quad: bool = False) -> dict:
    exporters = sec["exporters"]
    importers = sec["importers"]
    flows = sec["flows"]
    n_exp = len(exporters)
    n_imp = len(importers)
    n_flows = len(flows)

    q0 = np.zeros(n_flows)
    pl0 = np.zeros(n_flows)
    imp_e0 = np.zeros(n_imp)
    exp_r0 = np.zeros(n_exp)
    imp_idx = np.array([f["importer_idx"] for f in flows], dtype=int)
    exp_idx = np.array([f["exporter_idx"] for f in flows], dtype=int)

    for k, f in enumerate(flows):
        pcif0 = f["base_fob_price"] * (1.0 + f["cif_margin"])
        q0[k] = f["base_value_cif"] / pcif0
        cb0 = f["cbam_base"]
        cbam0 = max(
            0.0, cb0["embedded_emissions_per_unit"] - cb0["free_allocation_benchmark"]
        ) * max(0.0, cb0["importer_carbon_price"] - cb0["exporter_carbon_price_paid"])
        pl0[k] = (
            pcif0 * (1.0 + f["base_ad_valorem"] + f["base_ad_cvd_ad_valorem"])
            + f["base_specific"]
            + f["base_ad_cvd_specific"]
            + cbam0
            + f["trq_wedge_base"]
        )
        imp_e0[imp_idx[k]] += pl0[k] * q0[k]
        exp_r0[exp_idx[k]] += f["base_fob_price"] * q0[k]

    alpha0 = (pl0 * q0) / imp_e0[imp_idx]
    gamma0 = (np.array([f["base_fob_price"] for f in flows]) * q0) / exp_r0[exp_idx]

    dom_importers = [
        j for j, im in enumerate(importers) if im["domestic_supply_value"] > 0.0
    ]
    n_dom = len(dom_importers)

    def residuals(state: np.ndarray) -> np.ndarray:
        xf = state[:n_flows]
        xd = state[n_flows:]
        pfob = np.array([f["base_fob_price"] for f in flows]) * np.exp(xf)
        pl = np.zeros(n_flows)
        for k, f in enumerate(flows):
            pcif = pfob[k] * (1.0 + f["cif_margin"])
            cbs = f["cbam_shock"]
            cbam1 = max(
                0.0,
                cbs["embedded_emissions_per_unit"] - cbs["free_allocation_benchmark"],
            ) * max(
                0.0, cbs["importer_carbon_price"] - cbs["exporter_carbon_price_paid"]
            )
            pl[k] = (
                pcif * (1.0 + f["shock_ad_valorem"] + f["shock_ad_cvd_ad_valorem"])
                + f["shock_specific"]
                + f["shock_ad_cvd_specific"]
                + cbam1
                + f["trq_wedge_shock"]
            )

        pm = np.ones(n_imp)
        ptop = np.ones(n_imp)
        pdom = np.ones(n_imp)
        for j, im in enumerate(importers):
            mask = imp_idx == j
            sig = im["armington_sigma"]
            pm[j] = np.sum(alpha0[mask] * (pl[mask] / pl0[mask]) ** (1.0 - sig)) ** (
                1.0 / (1.0 - sig)
            )
            if im["domestic_supply_value"] > 0.0:
                d_pos = dom_importers.index(j)
                pdom[j] = math.exp(xd[d_pos])
                d0 = im["domestic_supply_value"]
                tot0 = imp_e0[j] + d0
                sig_t = im["domestic_armington_sigma"]
                ptop[j] = (
                    (d0 / tot0) * pdom[j] ** (1.0 - sig_t)
                    + (imp_e0[j] / tot0) * pm[j] ** (1.0 - sig_t)
                ) ** (1.0 / (1.0 - sig_t))
            else:
                ptop[j] = pm[j]

        qd = np.zeros(n_flows)
        for k, f in enumerate(flows):
            j = f["importer_idx"]
            im = importers[j]
            sig = im["armington_sigma"]
            eps = im["composite_demand_elasticity"]
            sig_t = (
                im["domestic_armington_sigma"]
                if im["domestic_supply_value"] > 0
                else sig
            )
            qd[k] = (
                q0[k]
                * (pl[k] / pl0[k]) ** (-sig)
                * (pm[j] ** (sig - sig_t))
                * (ptop[j] ** (sig_t + eps))
            )

        qs = np.zeros(n_flows)
        for i, ex in enumerate(exporters):
            mask = exp_idx == i
            omega = ex["cet_elasticity"]
            eta = ex["supply_elasticity"]
            ps = np.sum(gamma0[mask] * np.exp((1.0 + omega) * xf[mask])) ** (
                1.0 / (1.0 + omega)
            )
            qs[mask] = q0[mask] * np.exp(omega * xf[mask]) * (ps ** (eta - omega))

        res_f = qd - qs
        res_d = np.zeros(n_dom)
        for idx_d, j in enumerate(dom_importers):
            im = importers[j]
            sig_t = im["domestic_armington_sigma"]
            eps = im["composite_demand_elasticity"]
            d_dem = (
                im["domestic_supply_value"]
                * (pdom[j] ** (-sig_t))
                * (ptop[j] ** (sig_t + eps))
            )
            d_sup = im["domestic_supply_value"] * (
                pdom[j] ** im["domestic_supply_elasticity"]
            )
            res_d[idx_d] = d_dem - d_sup
        return np.concatenate([res_f, res_d])

    x0 = np.zeros(n_flows + n_dom)
    sol = optimize.root(residuals, x0, method="hybr", tol=1e-14)
    xf = sol.x[:n_flows]
    xd = sol.x[n_flows:]
    pfob = np.array([f["base_fob_price"] for f in flows]) * np.exp(xf)
    pl = np.zeros(n_flows)
    for k, f in enumerate(flows):
        pcif = pfob[k] * (1.0 + f["cif_margin"])
        cbs = f["cbam_shock"]
        cbam1 = max(
            0.0, cbs["embedded_emissions_per_unit"] - cbs["free_allocation_benchmark"]
        ) * max(0.0, cbs["importer_carbon_price"] - cbs["exporter_carbon_price_paid"])
        pl[k] = (
            pcif * (1.0 + f["shock_ad_valorem"] + f["shock_ad_cvd_ad_valorem"])
            + f["shock_specific"]
            + f["shock_ad_cvd_specific"]
            + cbam1
            + f["trq_wedge_shock"]
        )

    pm = np.ones(n_imp)
    ptop = np.ones(n_imp)
    for j, im in enumerate(importers):
        mask = imp_idx == j
        sig = im["armington_sigma"]
        pm[j] = np.sum(alpha0[mask] * (pl[mask] / pl0[mask]) ** (1.0 - sig)) ** (
            1.0 / (1.0 - sig)
        )
        if im["domestic_supply_value"] > 0.0:
            pd = math.exp(xd[dom_importers.index(j)])
            d0 = im["domestic_supply_value"]
            tot0 = imp_e0[j] + d0
            sig_t = im["domestic_armington_sigma"]
            ptop[j] = (
                (d0 / tot0) * pd ** (1.0 - sig_t)
                + (imp_e0[j] / tot0) * pm[j] ** (1.0 - sig_t)
            ) ** (1.0 / (1.0 - sig_t))
        else:
            ptop[j] = pm[j]

    ev_tot = 0.0
    for j, im in enumerate(importers):
        y0 = imp_e0[j] + im["domestic_supply_value"]
        e_p = im["composite_demand_elasticity"]
        p1 = ptop[j]
        if use_quad and abs(p1 - 1.0) > 1e-14:
            # Independent numerical quadrature of Marshallian demand y0 * p^eps from p1 to 1.0
            val, _ = integrate.quad(
                lambda p, y=y0, ep=e_p: y * (p**ep), p1, 1.0, epsabs=1e-12, epsrel=1e-12
            )
            ev_tot += val
        else:
            ev_tot += -y0 * math.expm1((1 + e_p) * math.log(p1)) / (1.0 + e_p)
    return {"ev": ev_tot, "residual": float(np.max(np.abs(residuals(sol.x))))}


def ref_solve_armington_batch(doc: dict) -> dict:
    tot_ev = 0.0
    max_res = 0.0
    for idx, sec in enumerate(doc["sectors"]):
        # Use scipy.integrate.quad independently on a sample of sectors to verify exact EV integration
        r = ref_solve_armington_sector(sec, use_quad=(idx < 25))
        tot_ev += r["ev"]
        max_res = max(max_res, r["residual"])
    return {"total_equivalent_variation": tot_ev, "max_residual": max_res}


def _demean_numpy(
    cols: np.ndarray, fe_groups: list[list[int]]
) -> tuple[np.ndarray, int]:
    arr = cols.copy()
    remapped = []
    counts = []
    for g in fe_groups:
        _, inv = np.unique(np.asarray(g, dtype=int), return_inverse=True)
        remapped.append(inv)
        counts.append(int(inv.max()) + 1)

    for _ in range(500):
        max_delta = 0.0
        for g, cnt in zip(remapped, counts, strict=True):
            sums = np.zeros((cnt, arr.shape[1]))
            np.add.at(sums, g, arr)
            c = np.bincount(g, minlength=cnt)[:, None]
            delta = (sums / c)[g]
            arr -= delta
            max_delta = max(max_delta, float(np.max(np.abs(delta))))
        if max_delta < 1e-12:
            break

    if len(remapped) == 1:
        df_fe = counts[0]
    elif len(remapped) >= 2:
        # Bipartite connected components via BFS
        n0, n1 = counts[0], counts[1]
        adj: list[list[int]] = [[] for _ in range(n0 + n1)]
        for a, b in zip(remapped[0], remapped[1], strict=True):
            adj[a].append(n0 + b)
            adj[n0 + b].append(a)
        seen = [False] * (n0 + n1)
        comps = 0
        for start in range(n0 + n1):
            if not seen[start]:
                comps += 1
                stack = [start]
                seen[start] = True
                while stack:
                    cur = stack.pop()
                    for nxt in adj[cur]:
                        if not seen[nxt]:
                            seen[nxt] = True
                            stack.append(nxt)
        df_fe = n0 + n1 - comps + sum(c - 1 for c in counts[2:])
    else:
        df_fe = 0
    return arr, df_fe


def _cluster_meat_numpy(
    x: np.ndarray, resid: np.ndarray, cl_ids: list[int]
) -> tuple[np.ndarray, int]:
    _, inv = np.unique(np.asarray(cl_ids, dtype=int), return_inverse=True)
    g_cnt = int(inv.max()) + 1
    k = x.shape[1]
    scores = np.zeros((g_cnt, k))
    np.add.at(scores, inv, x * resid[:, None])
    return scores.T @ scores, g_cnt


def ref_solve_passthrough_full(doc: dict) -> dict:
    p = doc["panel"]
    y_mat = np.column_stack(
        [
            np.asarray(p["d_ln_cif_price"], dtype=float),
            np.asarray(p["d_ln_landed_price"], dtype=float),
            np.asarray(p["d_ln_quantity"], dtype=float),
            np.asarray(p["d_ln_value"], dtype=float),
        ]
    )
    x_mat = np.column_stack(
        [
            np.asarray(p["d_ln_tariff"], dtype=float),
            np.asarray(p["d_ln_fx"], dtype=float),
        ]
    )
    z_mat = np.column_stack(
        [
            np.asarray(p["d_ln_tariff_iv"], dtype=float),
            np.asarray(p["d_ln_fx"], dtype=float),
        ]
    )
    all_dm, df_fe = _demean_numpy(np.hstack([y_mat, x_mat, z_mat]), p["fe_groups"])
    y_dm = all_dm[:, :4]
    x_dm = all_dm[:, 4:6]
    z_dm = all_dm[:, 6:8]
    n = len(y_dm)
    k = 2
    dof = max(1, n - k - df_fe)

    # OLS
    ols_cif, _, _, _ = np.linalg.lstsq(x_dm, y_dm[:, 0], rcond=None)
    ols_landed, _, _, _ = np.linalg.lstsq(x_dm, y_dm[:, 1], rcond=None)
    ols_qty, _, _, _ = np.linalg.lstsq(x_dm, y_dm[:, 2], rcond=None)
    ols_val, _, _, _ = np.linalg.lstsq(x_dm, y_dm[:, 3], rcond=None)

    # 2SLS IV + two-way CGM SEs
    gamma, _, _, _ = np.linalg.lstsq(z_dm, x_dm, rcond=None)
    x_hat = z_dm @ gamma
    bread = np.linalg.inv(x_hat.T @ x_hat)
    iv_cif = bread @ (x_hat.T @ y_dm[:, 0])
    iv_landed = bread @ (x_hat.T @ y_dm[:, 1])
    iv_qty = bread @ (x_hat.T @ y_dm[:, 2])
    iv_val = bread @ (x_hat.T @ y_dm[:, 3])

    resid_iv = y_dm[:, 0] - x_dm @ iv_cif
    c1 = p["cluster_1"]
    c2 = p["cluster_2"]
    m1, g1 = _cluster_meat_numpy(x_hat, resid_iv, c1)
    m2, g2 = _cluster_meat_numpy(x_hat, resid_iv, c2)
    c12_pairs = [a * 10000 + b for a, b in zip(c1, c2, strict=True)]
    m12, g12 = _cluster_meat_numpy(x_hat, resid_iv, c12_pairs)
    dof_adj = (n - 1) / dof
    meat = (
        (g1 / (g1 - 1)) * dof_adj * m1
        + (g2 / (g2 - 1)) * dof_adj * m2
        - (g12 / (g12 - 1)) * dof_adj * m12
    )
    vcov_cgm = bread @ meat @ bread
    se_cgm = np.sqrt(np.maximum(np.diag(vcov_cgm), 0.0))

    # Domestic price panel
    dp = doc["domestic_panel"]
    dom_cols = np.column_stack(
        [
            np.asarray(dp["d_ln_domestic_price"], dtype=float),
            np.asarray(dp["d_ln_final_tariff"], dtype=float),
            np.asarray(dp["d_ln_input_tariff"], dtype=float),
            np.asarray(dp["d_ln_fx"], dtype=float),
        ]
    )
    dom_dm, _ = _demean_numpy(dom_cols, dp["fe_groups"])
    dom_beta, _, _, _ = np.linalg.lstsq(dom_dm[:, 1:], dom_dm[:, 0], rcond=None)

    return {
        "ols_beta_cif_tariff": float(ols_cif[0]),
        "ols_beta_cif_fx": float(ols_cif[1]),
        "ols_beta_landed_tariff": float(ols_landed[0]),
        "ols_eta_quantity_tariff": float(ols_qty[0]),
        "ols_eta_value_tariff": float(ols_val[0]),
        "iv_beta_cif_tariff": float(iv_cif[0]),
        "iv_beta_cif_fx": float(iv_cif[1]),
        "iv_beta_landed_tariff": float(iv_landed[0]),
        "iv_eta_quantity_tariff": float(iv_qty[0]),
        "iv_eta_value_tariff": float(iv_val[0]),
        "iv_cif_cgm_se": [float(se_cgm[0]), float(se_cgm[1])],
        "psi_own_tariff": float(dom_beta[0]),
        "psi_input_tariff": float(dom_beta[1]),
        "psi_fx": float(dom_beta[2]),
    }


def check_inference(binary, tmp, panel):
    # Reuse a slice of the existing econometric parity fixture. Compare
    # Rust's 2x2 CRV corrections with full observation-space projections.
    keys = [
        "d_ln_cif_price",
        "d_ln_landed_price",
        "d_ln_quantity",
        "d_ln_value",
        "d_ln_tariff",
        "d_ln_fx",
        "cluster_1",
    ]
    rows = np.column_stack([panel[k][:300] for k in keys])
    path = tmp / "border.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerows(rows)
    x = rows[:, 4:6]
    y = rows[:, 0]
    ids = rows[:, 6]
    n = len(x)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ beta
    bread = np.linalg.inv(x.T @ x)
    scores = x * e[:, None]
    h = np.diag(x @ bread @ x.T)
    meat = scores.T @ scores
    matrices = {"hc0": meat, "hc1": meat * n / (n - 2)}
    for power in (1, 2):
        matrices[f"hc{power + 1}"] = scores.T @ (scores / (1 - h[:, None]) ** power)
    matrices["hac:3"] = meat.copy()
    for lag in range(1, 4):
        term = scores[lag:].T @ scores[:-lag]
        matrices["hac:3"] += (term + term.T) * (1 - lag / 4)
    group_scores = []
    clusters = np.unique(ids)
    g = len(clusters)
    for label in clusters:
        mask = ids == label
        a = x[mask]
        u = e[mask]
        vals, vecs = np.linalg.eigh(np.eye(len(a)) - a @ bread @ a.T)
        group_scores.append(
            [
                a.T @ u,
                a.T @ vecs @ ((vecs.T @ u) / np.sqrt(vals)),
                a.T @ np.linalg.solve(np.eye(len(a)) - a @ bread @ a.T, u),
            ]
        )
    groups = np.asarray(group_scores)
    for j, scale in enumerate([g / (g - 1) * (n - 1) / (n - 2), 1, (g - 1) / g]):
        matrices[f"crv{j + 1}"] = groups[:, j].T @ groups[:, j] * scale
    seed = 1
    signs = []
    for _ in range(199 * g):
        seed = (6364136223846793005 * seed + 1442695040888963407) % (2**64)
        signs.append(1 if seed >= 2**63 else -1)
    matrices["wild:199"] = np.cov((np.reshape(signs, (199, g)) @ groups[:, 0]).T)
    errors = {}
    for method, m in matrices.items():
        r = json.loads(command(binary, "passthrough", "--input", path, "--se", method))[
            "cif_price_reg"
        ]
        expected = bread @ m @ bread
        diff = np.max(np.abs(np.array(r["vcov"]).reshape(2, 2) - expected))
        errors[method] = float(
            max(diff, np.max(np.abs(r["std_errors"] - np.sqrt(np.diag(expected)))))
        )
    return errors


def check_smart(binary, tmp):
    with BOOK.open() as f:
        imports = [r for r in csv.DictReader(f) if r["origin"] != r["destination"]]
    cases = []
    for row in imports:
        others = sum(
            float(r["flow_usd_tn"])
            for r in imports
            if r["destination"] == row["destination"]
            and r["sector"] == row["sector"]
            and r["origin"] != row["origin"]
        )
        cases.append(
            {
                "imports": float(row["flow_usd_tn"]),
                "competitors": others,
                "initial": 0.2,
                "preferential": 0.0,
                "demand": 1.0,
                "substitution": 2.0,
            }
        )
    path = tmp / "smart.json"
    path.write_text(json.dumps({"cases": cases}))
    effects = json.loads(command(binary, "smart", "--input", path))
    errors = []
    for case, effect in zip(cases, effects, strict=True):
        a, b = case["imports"], case["competitors"]
        # 20 percentage points off a tariff factor of 1.2 gives a
        # one-sixth price reduction. The substitution magnitude is two.
        errors.extend(
            [
                abs(effect["creation"] - a / 6),
                abs(effect["diversion_capped"] - min(b, a * b / (3 * (a + b)))),
                abs(effect["diversion_smooth"] - a * b / (4 * a + 3 * b)),
            ]
        )
    return max(errors)


def check_solvers(binary, tmp_dir):
    paths = write_all_datasets(tmp_dir, seed=20261231)

    def solve(sub, path):
        return json.loads(subprocess.check_output([binary, sub, "--input", path]))

    trq_rust = solve("trq", paths["trq"])
    mtrq_rust = solve("multi-trq", paths["multi_trq"])
    fr_rust = solve("fill-rate", paths["fill_rate"])
    roo_rust = solve("roo", paths["roo"])
    arm_rust = solve("armington", paths["armington"])
    pt_iv_rust = solve("passthrough", paths["passthrough"])
    pt_ols_doc = json.loads(paths["passthrough"].read_text())
    del pt_ols_doc["panel"]["d_ln_tariff_iv"]
    pt_ols_path = tmp_dir / "ols.json"
    pt_ols_path.write_text(json.dumps(pt_ols_doc))
    pt_ols_rust = solve("passthrough", pt_ols_path)
    trq_ref = ref_solve_trq_batch(json.loads(paths["trq"].read_text()))
    mtrq_ref = ref_solve_multi_trq(json.loads(paths["multi_trq"].read_text()))
    fr_ref = ref_solve_fill_rate_mle(json.loads(paths["fill_rate"].read_text()))
    roo_ref = ref_solve_roo_batch(json.loads(paths["roo"].read_text()))
    arm_ref = ref_solve_armington_batch(json.loads(paths["armington"].read_text()))
    pt_ref = ref_solve_passthrough_full(json.loads(paths["passthrough"].read_text()))
    # These generated regression fixtures are never timed.
    trq_diffs = []
    trq_max_kkt = 0.0
    for r_item, p_item in zip(trq_rust["results"], trq_ref, strict=True):
        trq_max_kkt = max(trq_max_kkt, float(r_item["kkt_residual"]))
        for k in (
            "in_quota_volume",
            "over_quota_volume",
            "shadow_quota_rent",
            "world_price",
            "domestic_price",
        ):
            trq_diffs.append(abs(float(r_item[k]) - float(p_item[k])))

    mtrq_diffs = [
        abs(float(mtrq_rust["global_shadow_rent"]) - mtrq_ref["global_shadow_rent"])
    ]
    for idx, ex_r in enumerate(mtrq_rust["exporters"]):
        mtrq_diffs.append(
            abs(float(ex_r["in_quota_volume"]) - mtrq_ref["in_quota_volumes"][idx])
        )
        mtrq_diffs.append(
            abs(float(ex_r["over_quota_volume"]) - mtrq_ref["over_quota_volumes"][idx])
        )
        mtrq_diffs.append(
            abs(float(ex_r["world_price"]) - mtrq_ref["world_prices"][idx])
        )

    fr_diffs = [
        abs(float(fr_rust["intercept"]) - fr_ref["intercept"]),
        abs(
            float(fr_rust["tariff_semi_elasticity"]) - fr_ref["tariff_semi_elasticity"]
        ),
        abs(float(fr_rust["proxy_elasticity"]) - fr_ref["proxy_elasticity"]),
        abs(float(fr_rust["shock_std"]) - fr_ref["shock_std"]),
    ] + [
        abs(float(a) - b)
        for a, b in zip(
            fr_rust["predicted_fill_rates"], fr_ref["predicted_fill_rates"], strict=True
        )
    ]

    roo_diffs = []
    for r_item, p_item in zip(roo_rust["results"], roo_ref, strict=True):
        for k in ("sourcing_distortion_wedge", "pur_value_share", "effective_tariff"):
            roo_diffs.append(abs(float(r_item[k]) - float(p_item[k])))

    arm_ev_diff = abs(
        float(arm_rust["total_equivalent_variation"])
        - float(arm_ref["total_equivalent_variation"])
    )
    arm_ev_rel = arm_ev_diff / max(
        1.0, abs(float(arm_ref["total_equivalent_variation"]))
    )

    dom_r = pt_iv_rust["domestic_price_result"]
    pt_diffs = [
        abs(float(pt_ols_rust["beta_cif_tariff"]) - pt_ref["ols_beta_cif_tariff"]),
        abs(float(pt_ols_rust["beta_cif_fx"]) - pt_ref["ols_beta_cif_fx"]),
        abs(
            float(pt_ols_rust["beta_landed_tariff"]) - pt_ref["ols_beta_landed_tariff"]
        ),
        abs(
            float(pt_ols_rust["eta_quantity_tariff"])
            - pt_ref["ols_eta_quantity_tariff"]
        ),
        abs(float(pt_ols_rust["eta_value_tariff"]) - pt_ref["ols_eta_value_tariff"]),
        abs(float(pt_iv_rust["beta_cif_tariff"]) - pt_ref["iv_beta_cif_tariff"]),
        abs(float(pt_iv_rust["beta_cif_fx"]) - pt_ref["iv_beta_cif_fx"]),
        abs(float(pt_iv_rust["beta_landed_tariff"]) - pt_ref["iv_beta_landed_tariff"]),
        abs(
            float(pt_iv_rust["eta_quantity_tariff"]) - pt_ref["iv_eta_quantity_tariff"]
        ),
        abs(float(pt_iv_rust["eta_value_tariff"]) - pt_ref["iv_eta_value_tariff"]),
        abs(
            float(pt_iv_rust["cif_price_reg"]["std_errors"][0])
            - pt_ref["iv_cif_cgm_se"][0]
        ),
        abs(
            float(pt_iv_rust["cif_price_reg"]["std_errors"][1])
            - pt_ref["iv_cif_cgm_se"][1]
        ),
        abs(float(dom_r["psi_own_tariff"]) - pt_ref["psi_own_tariff"]),
        abs(float(dom_r["psi_input_tariff"]) - pt_ref["psi_input_tariff"]),
        abs(float(dom_r["psi_fx"]) - pt_ref["psi_fx"]),
    ]

    return {
        **check_inference(binary, tmp_dir, pt_ols_doc["panel"]),
        "smart": check_smart(binary, tmp_dir),
        "trq": max(trq_diffs),
        "trq_kkt": trq_max_kkt,
        "multi_trq": max(mtrq_diffs),
        "multi_kkt": mtrq_rust["max_kkt_residual"],
        "fill_mle": max(fr_diffs),
        "roo": max(roo_diffs),
        "armington_max_residual": arm_rust["max_market_clearing_residual"],
        "armington_ev_abs": arm_ev_diff,
        "armington_ev_rel": arm_ev_rel,
        "passthrough": max(pt_diffs),
        "landed_identity": pt_iv_rust["identity_gap_landed_vs_cif"],
    }


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "benchmarks/results.json"
BOOK = ROOT / "data/oecd_icio_2020_sam_bilateral.csv"
FACTORS = ROOT / "data/oecd_icio_2020_sam_factors_fd.csv"
THREADS = 8
LIMIT = 1e-10


def inputs():
    with BOOK.open() as f:
        rows = list(csv.DictReader(f))
    with FACTORS.open() as f:
        output = list(csv.DictReader(f))
    assert (
        len(rows)
        == len({(r["origin"], r["destination"], r["sector"]) for r in rows})
        == 216
    )
    assert len(output) == len({(r["region"], r["sector"]) for r in output}) == 36
    for item in output:
        total = sum(
            Decimal(r["flow_usd_tn"])
            for r in rows
            if (r["origin"], r["sector"]) == (item["region"], item["sector"])
        )
        assert abs(total - Decimal(item["gross_output_usd_tn"])) <= Decimal("2e-15")
    totals = {}
    for r in rows:
        key = r["destination"], r["sector"]
        assert Decimal(r["tariff_power_t0"]) == 1
        totals[key] = totals.get(key, 0.0) + float(r["flow_usd_tn"]) * float(
            r["tariff_power_t0"]
        )
    cross = [r for r in rows if r["origin"] != r["destination"]]
    flows = np.array(
        [
            (
                float(r["flow_usd_tn"]),
                totals[r["destination"], r["sector"]],
                float(r["tariff_power_t0"]),
            )
            for r in cross
        ]
    )
    grid = np.array([(q / 50, d / 100) for q in range(16, 56) for d in range(1, 41)])
    data = np.column_stack(
        (np.repeat(flows, len(grid), axis=0), np.tile(grid, (len(flows), 1)))
    ).astype("<f8")
    assert np.isfinite(data).all() and (data > 0).all()

    def amount(items):
        return str(sum(Decimal(r["flow_usd_tn"]) for r in items))

    facts = {
        "source_rows": len(rows),
        "cross_region_rows": len(cross),
        "markets": len(totals),
        "total_usd_tn": amount(rows),
        "cross_region_usd_tn": amount(cross),
        "within_region_usd_tn": amount([r for r in rows if r not in cross]),
        "by_sector_usd_tn": {
            s: amount([r for r in cross if r["sector"] == s])
            for s in sorted({r["sector"] for r in rows})
        },
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (BOOK, FACTORS)
        },
        "workload_sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        "quota_share": "16/50 through 55/50, step 1/50",
        "over_duty_increment": "1/100 through 40/100, step 1/100",
        "scenarios_per_flow": len(grid),
        "scenario_rows": len(data),
    }
    return data, facts


def numpy_kernel(v, s, t, c, u, out):
    inv = 1 / c
    root = 2 * inv / (s + np.sqrt(s * s + 4 * (1 - s) * inv))
    r = np.minimum(u, np.maximum(1.0, root))
    discount = s * ((r - 1) / r)
    index = 1 / (1 - discount)
    q = v * index / (r * r)
    inside = np.minimum(q, v * c)
    out[:, 0] = r
    out[:, 1] = q
    out[:, 2] = v * t * (1 - s) / s * (discount * index)
    out[:, 3] = inside * t * (r - 1)
    out[:, 4] = (t - 1) * (q - v) + t * (u - 1) * (q - inside)
    out[:, 5] = v * t / s * np.log1p(-discount)


def reference(data):
    v, e, t, c, d = data.T.copy()
    s = v * t / e
    u = 1 + d / t
    out = np.empty((len(v), 6))
    numpy_kernel(v, s, t, c, u, out)
    samples = []
    for _ in range(9):
        start = time.perf_counter_ns()
        numpy_kernel(v, s, t, c, u, out)
        samples.append(time.perf_counter_ns() - start)
    # Independent regime selection by demand at the tariff endpoints.
    r, q, other, rent, rev, cs = out.T
    q_upper = v / (u * (s + (1 - s) * u))
    expected = np.maximum(q_upper, np.minimum(v, c * v))
    np.testing.assert_allclose(q, expected, rtol=0, atol=LIMIT)
    np.testing.assert_allclose(q * t * r + other, v * t, rtol=0, atol=LIMIT)
    np.testing.assert_allclose(cs, e * np.log(1 - s + s / r), rtol=0, atol=LIMIT)
    np.testing.assert_allclose(
        rent + rev, q * (r * t - 1) - v * (t - 1), rtol=0, atol=LIMIT
    )
    counts = {"under": int(np.sum(c > 1)), "over": int(np.sum(q_upper > c * v))}
    counts["binding"] = len(v) - sum(counts.values())
    assert min(counts.values()) > 0
    return out, samples, counts


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def compare(tmp, binary):
    data, facts = inputs()
    path = tmp / "input.bin"
    data.tofile(path)
    flags = [
        "-O3",
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native",
        "-pthread",
        "-std=c11",
    ]
    c_bin = tmp / "measure"
    subprocess.run(
        ["clang", *flags, ROOT / "benchmarks/screen.c", "-o", c_bin, "-lm"], check=True
    )
    expected, py_times, counts = reference(data)
    engines = {}

    def record(name, samples, arr, workers):
        assert len(samples) == 9 and min(samples) > 0 and np.isfinite(arr).all()
        assert arr.shape == expected.shape
        diffs = np.max(np.abs(arr - expected), axis=0)
        assert np.max(diffs) <= LIMIT, (name, diffs)
        # Pairwise summation over contiguous columns, reported as means.
        checksums = [float(a.copy().mean()) for a in arr.T]
        engines[name] = {
            "workers": workers,
            "samples_ns": samples,
            "median_ms": statistics.median(samples) / 1e6,
            "checksum_means": checksums,
            "max_abs_by_column": diffs.tolist(),
            "max_abs": float(max(diffs)),
        }

    record("numpy", py_times, expected, 1)
    for name, exe in [
        ("clang", c_bin),
        ("rust", ROOT / "target/release/examples/measure"),
    ]:
        result = tmp / f"{name}.bin"
        samples = list(map(int, command(exe, path, result, str(THREADS)).splitlines()))
        record(name, samples, np.fromfile(result, dtype="<f8").reshape(-1, 6), THREADS)
    rust_output = np.fromfile(tmp / "rust.bin", dtype="<f8").reshape(-1, 6)
    for name, engine in engines.items():
        other = (
            expected
            if name == "numpy"
            else np.fromfile(tmp / f"{name}.bin", dtype="<f8").reshape(-1, 6)
        )
        engine["max_abs_vs_rust"] = float(np.abs(rust_output - other).max())
        engine["speedup_rust"] = engine["median_ms"] / engines["rust"]["median_ms"]
        engine["checksum_max_abs"] = max(
            abs(a - b)
            for a, b in zip(
                engine["checksum_means"],
                engines["rust"]["checksum_means"],
                strict=True,
            )
        )
        assert engine["checksum_max_abs"] <= LIMIT
    cli = json.loads(
        command(
            binary,
            "screen",
            "--input",
            BOOK,
            "--quota-share",
            "0.8",
            "--over-duty",
            "0.2",
        )
    )
    names = [
        "price_ratio",
        "quantity",
        "other_change",
        "rent",
        "revenue_change",
        "consumer_surplus_change",
    ]
    screen = np.array([[r[k] for k in names] for r in cli["scenarios"]])
    selection = expected[(data[:, 3] == 0.8) & (data[:, 4] == 0.2)]
    np.testing.assert_allclose(screen, selection, rtol=0, atol=LIMIT)
    return {
        "measured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
            if platform.system() == "Darwin"
            else platform.processor(),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        },
        "versions": {
            "rustc": command("rustc", "--version"),
            "cargo": command("cargo", "--version"),
            "clang": command("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "Rscript": command("Rscript", "--version")
            if shutil.which("Rscript")
            else None,
        },
        "kernel": "single-origin TRQ Armington, sigma=2, demand=-1",
        "columns": names,
        "flags": {"clang": flags, "rust": "--release -C target-cpu=native"},
        "data": facts,
        "regimes": counts,
        "engines": engines,
        "limit": LIMIT,
    }


def validate(result):
    _, facts = inputs()
    assert result["data"] == facts
    manifest = (ROOT / "data/MANIFEST.md").read_text()
    for digest in facts["sha256"].values():
        assert digest in manifest
    assert sum(result["regimes"].values()) == facts["scenario_rows"]
    assert set(result["engines"]) == {"numpy", "rust", "clang"}
    rust = result["engines"]["rust"]["median_ms"]
    for engine in result["engines"].values():
        runs = engine["samples_ns"]
        assert (
            len(runs) == 9
            and min(runs) > 0
            and statistics.median(runs) / 1e6 == engine["median_ms"]
        )
        assert engine["speedup_rust"] == engine["median_ms"] / rust
        assert engine["max_abs"] == max(engine["max_abs_by_column"]) <= LIMIT
        assert 0 <= engine["max_abs_vs_rust"] <= LIMIT
        assert (
            engine["checksum_max_abs"]
            == max(
                abs(a - b)
                for a, b in zip(
                    engine["checksum_means"],
                    result["engines"]["rust"]["checksum_means"],
                    strict=True,
                )
            )
            <= LIMIT
        )
    assert all(0 <= v <= LIMIT for v in result["solver_parity"].values()), result[
        "solver_parity"
    ]


def tables(receipt):
    for name in ("rust", "clang", "numpy"):
        item = receipt["engines"][name]
        yield f"| {name} | {item['workers']} | {item['median_ms']:.6f} | {item['speedup_rust']:.3f}× | {item['max_abs_vs_rust']:.6g} | {item['checksum_max_abs']:.6g} |"
    for sector, value in receipt["data"]["by_sector_usd_tn"].items():
        yield f"| {sector} | {value} |"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--workspace",
            "--bins",
            "--examples",
        ],
        env={**os.environ, "RUSTFLAGS": "-C target-cpu=native"},
        check=True,
    )
    binary = ROOT / "target/release/trqroo"
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        result = compare(tmp, binary)
        result["solver_parity"] = check_solvers(binary, tmp)
    validate(result)
    if args.check:
        saved = json.loads(RECEIPT.read_text())
        validate(saved)
        assert saved["solver_parity"].keys() == result["solver_parity"].keys()
        assert saved["regimes"] == result["regimes"]
        readme = (ROOT / "README.md").read_text()
        for row in tables(saved):
            assert row in readme, f"Stale README row {row}"
        for engine, item in result["engines"].items():
            np.testing.assert_allclose(
                item["checksum_means"],
                saved["engines"][engine]["checksum_means"],
                atol=LIMIT,
                rtol=0,
            )
    else:
        RECEIPT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, item in result["engines"].items():
        print(
            f"{name} {item['median_ms']:.6f} ms, Rust speedup {item['speedup_rust']:.3f}x, max error {item['max_abs']:.3g}"
        )
    print("Worst solver diagnostic", max(result["solver_parity"].values()))


if __name__ == "__main__":
    main()
