#!/usr/bin/env python3
"""Real benchmark and Python/NumPy+SciPy numerical parity suite for trqroo-rs."""

from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import write_all_datasets
from scipy import integrate, optimize, special


def run_timed_cmd(cmd: list[str], repeats: int = 3) -> tuple[float, float, dict]:
    times_ms = []
    peak_rss_mib = 0.0
    parsed = {}
    for _ in range(repeats):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)
        parsed = json.loads(proc.stdout)
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        rss_mib = ru.ru_maxrss / (1024.0 * 1024.0)
        peak_rss_mib = max(peak_rss_mib, rss_mib)
    return float(statistics.median(times_ms)), peak_rss_mib, parsed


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
                    return d_scale * (pd_v ** (-d_sig)) - s_scale * (pw_v ** s_eta)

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
            p1 = pw * (1.0 + ex["in_quota_ad_valorem"]) + ex.get("in_quota_specific", 0.0)
            p2 = pw * (1.0 + ex["over_quota_ad_valorem"]) + ex.get("over_quota_specific", 0.0)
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
            p_ov = np.minimum(p_fill, special.ndtr((mu[r2_mask] + bt * gap[r2_mask]) / sig))
            ll += float(np.sum(np.log(np.maximum(p_fill - p_ov, 1e-300))))
        return -ll

    res = optimize.minimize(
        neg_ll, np.array([0.0, -2.0, 1.0, math.log(0.4)]), method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 3000},
    )
    a, bt, bp, lsig = res.x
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
        vnm, vom, vnm_f, ctc_fail, base_cost = 0.0, 0.0, 0.0, 0.0, 0.0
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
            base_cost += cost
            if choose_pta:
                vom += cost
            else:
                vnm += cost
                if inp.get("focused_material", False):
                    vnm_f += cost
                if not _ref_ctc_ok(inp["hs_code"], out_hs, ctc_rule):
                    ctc_fail += cost

        shares = [0.0] * len(p["inputs"])
        if ctc_fail > dm_cap + 1e-12:
            cands = []
            for i, inp in enumerate(p["inputs"]):
                if (
                    not base_pta[i]
                    and inp.get("switchable", True)
                    and not _ref_ctc_ok(inp["hs_code"], out_hs, ctc_rule)
                    and inp["value_row"] > 0
                ):
                    pta_c = _ref_effective_pta(inp)
                    cands.append((i, max(0.0, pta_c - inp["value_row"]) / inp["value_row"]))
            cands.sort(key=lambda x: x[1])
            for i, _ in cands:
                ex = ctc_fail - dm_cap
                if ex <= 1e-12:
                    break
                inp = p["inputs"][i]
                pta_c = _ref_effective_pta(inp)
                frac = min(1.0, ex / inp["value_row"])
                shares[i] = frac
                ctc_fail -= frac * inp["value_row"]
                vnm -= frac * inp["value_row"]
                vom += frac * pta_c
                if inp.get("focused_material", False):
                    vnm_f -= frac * inp["value_row"]

        rvc_now = _ref_get_rvc(method, av, nc, vnm, vom, vnm_f)
        if rvc_now + 1e-12 < p["rvc_threshold"]:
            cands = []
            for i, inp in enumerate(p["inputs"]):
                rem = 1.0 - shares[i]
                if not base_pta[i] and inp.get("switchable", True) and rem > 1e-12:
                    pta_c = _ref_effective_pta(inp)
                    extra = max(0.0, pta_c - inp["value_row"])
                    if method == "build_down":
                        gain = inp["value_row"] / av
                    elif method == "net_cost":
                        gain = inp["value_row"] / nc
                    elif method == "build_up":
                        gain = pta_c / av
                    else:
                        gain = (
                            (inp["value_row"] / av)
                            if inp.get("focused_material", False)
                            else 0.0
                        )
                    if gain > 1e-15:
                        cands.append((i, extra / gain, gain))
            cands.sort(key=lambda x: x[1])
            for i, _, gain_full in cands:
                deficit = p["rvc_threshold"] - rvc_now
                if deficit <= 1e-12:
                    break
                rem = 1.0 - shares[i]
                take = min(rem, deficit / gain_full)
                inp = p["inputs"][i]
                pta_c = _ref_effective_pta(inp)
                shares[i] += take
                vnm -= take * inp["value_row"]
                vom += take * pta_c
                if inp.get("focused_material", False):
                    vnm_f -= take * inp["value_row"]
                rvc_now = _ref_get_rvc(method, av, nc, vnm, vom, vnm_f)

        feasible = (ctc_fail <= dm_cap + 1e-12) and (
            rvc_now + 1e-12 >= p["rvc_threshold"]
        )
        comp_cost = sum(
            inp["value_pta"]
            if base_pta[i]
            else (1.0 - shares[i]) * inp["value_row"]
            + shares[i] * _ref_effective_pta(inp)
            for i, inp in enumerate(p["inputs"])
        )
        wedge = max(0.0, (comp_cost - base_cost) / av)
        margin = (1.0 + mfn) - (1.0 + pta) * (1.0 + wedge) if feasible else -1.0
        if not feasible or margin <= 0.0:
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

    dom_importers = [j for j, im in enumerate(importers) if im["domestic_supply_value"] > 0.0]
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
            sig_t = im["domestic_armington_sigma"] if im["domestic_supply_value"] > 0 else sig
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
            d_sup = im["domestic_supply_value"] * (pdom[j] ** im["domestic_supply_elasticity"])
            res_d[idx_d] = d_dem - d_sup
        return np.concatenate([res_f, res_d])

    x0 = np.zeros(n_flows + n_dom)
    sol = optimize.root(residuals, x0, method="hybr", tol=1e-12)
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
            val, _ = integrate.quad(lambda p, y=y0, ep=e_p: y * (p ** ep), p1, 1.0, epsabs=1e-12, epsrel=1e-12)
            ev_tot += val
        else:
            ev_tot += y0 * (1.0 - p1 ** (1.0 + e_p)) / (1.0 + e_p)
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


def _demean_numpy(cols: np.ndarray, fe_groups: list[list[int]]) -> tuple[np.ndarray, int]:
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


def _cluster_meat_numpy(x: np.ndarray, resid: np.ndarray, cl_ids: list[int]) -> tuple[np.ndarray, int]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trqroo-rs benchmarks and SciPy parity checks.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate live benchmark/parity execution without overwriting committed benchmarks/results.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output path for results JSON (ignored when --check is set).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    binary = repo_root / "target" / "release" / "trqroo"
    if not binary.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--workspace"],
            cwd=repo_root,
            check=True,
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="trqroo_bench_"))
    try:
        paths = write_all_datasets(tmp_dir, seed=20261231)

        # 1. Measure Rust CLI on all workloads
        trq_ms, trq_rss, trq_rust = run_timed_cmd(
            [str(binary), "trq", "--input", str(paths["trq"])], repeats=3
        )
        _, _, mtrq_rust = run_timed_cmd(
            [str(binary), "multi-trq", "--input", str(paths["multi_trq"])], repeats=1
        )
        _, _, fr_rust = run_timed_cmd(
            [str(binary), "fill-rate", "--input", str(paths["fill_rate"])], repeats=1
        )
        roo_ms, roo_rss, roo_rust = run_timed_cmd(
            [str(binary), "roo", "--input", str(paths["roo"])], repeats=3
        )
        arm_ms, arm_rss, arm_rust = run_timed_cmd(
            [str(binary), "armington", "--input", str(paths["armington"])], repeats=3
        )

        # Run passthrough BOTH with 2SLS IV + domestic panel AND OLS-only
        pt_iv_ms, pt_rss, pt_iv_rust = run_timed_cmd(
            [str(binary), "passthrough", "--input", str(paths["passthrough"])], repeats=3
        )
        pt_ols_doc = json.loads(paths["passthrough"].read_text())
        del pt_ols_doc["panel"]["d_ln_tariff_iv"]
        pt_ols_path = tmp_dir / "pt_ols.json"
        pt_ols_path.write_text(json.dumps(pt_ols_doc))
        pt_ols_ms, _, pt_ols_rust = run_timed_cmd(
            [str(binary), "passthrough", "--input", str(pt_ols_path)], repeats=3
        )

        # 2. Run independent Python/NumPy+SciPy Reference Solvers
        trq_doc = json.loads(paths["trq"].read_text())
        t0 = time.perf_counter()
        trq_ref = ref_solve_trq_batch(trq_doc)
        py_trq_ms = (time.perf_counter() - t0) * 1000.0

        mtrq_ref = ref_solve_multi_trq(json.loads(paths["multi_trq"].read_text()))
        fr_ref = ref_solve_fill_rate_mle(json.loads(paths["fill_rate"].read_text()))

        roo_doc = json.loads(paths["roo"].read_text())
        t0 = time.perf_counter()
        roo_ref = ref_solve_roo_batch(roo_doc)
        py_roo_ms = (time.perf_counter() - t0) * 1000.0

        arm_doc = json.loads(paths["armington"].read_text())
        t0 = time.perf_counter()
        arm_ref = ref_solve_armington_batch(arm_doc)
        py_arm_ms = (time.perf_counter() - t0) * 1000.0

        pt_full_doc = json.loads(paths["passthrough"].read_text())
        t0 = time.perf_counter()
        pt_ref = ref_solve_passthrough_full(pt_full_doc)
        py_pt_ms = (time.perf_counter() - t0) * 1000.0

        py_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

        # 3. Parity across ALL modules & estimators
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
            mtrq_diffs.append(abs(float(ex_r["in_quota_volume"]) - mtrq_ref["in_quota_volumes"][idx]))
            mtrq_diffs.append(abs(float(ex_r["over_quota_volume"]) - mtrq_ref["over_quota_volumes"][idx]))
            mtrq_diffs.append(abs(float(ex_r["world_price"]) - mtrq_ref["world_prices"][idx]))

        fr_diffs = [
            abs(float(fr_rust["intercept"]) - fr_ref["intercept"]),
            abs(float(fr_rust["tariff_semi_elasticity"]) - fr_ref["tariff_semi_elasticity"]),
            abs(float(fr_rust["proxy_elasticity"]) - fr_ref["proxy_elasticity"]),
            abs(float(fr_rust["shock_std"]) - fr_ref["shock_std"]),
        ] + [
            abs(float(a) - b)
            for a, b in zip(fr_rust["predicted_fill_rates"], fr_ref["predicted_fill_rates"], strict=True)
        ]

        roo_diffs = []
        for r_item, p_item in zip(roo_rust["results"], roo_ref, strict=True):
            for k in ("sourcing_distortion_wedge", "pur_value_share", "effective_tariff"):
                roo_diffs.append(abs(float(r_item[k]) - float(p_item[k])))

        arm_ev_diff = abs(
            float(arm_rust["total_equivalent_variation"])
            - float(arm_ref["total_equivalent_variation"])
        )
        arm_ev_rel = arm_ev_diff / max(1.0, abs(float(arm_ref["total_equivalent_variation"])))

        dom_r = pt_iv_rust["domestic_price_result"]
        pt_diffs = [
            abs(float(pt_ols_rust["beta_cif_tariff"]) - pt_ref["ols_beta_cif_tariff"]),
            abs(float(pt_ols_rust["beta_cif_fx"]) - pt_ref["ols_beta_cif_fx"]),
            abs(float(pt_ols_rust["beta_landed_tariff"]) - pt_ref["ols_beta_landed_tariff"]),
            abs(float(pt_ols_rust["eta_quantity_tariff"]) - pt_ref["ols_eta_quantity_tariff"]),
            abs(float(pt_ols_rust["eta_value_tariff"]) - pt_ref["ols_eta_value_tariff"]),
            abs(float(pt_iv_rust["beta_cif_tariff"]) - pt_ref["iv_beta_cif_tariff"]),
            abs(float(pt_iv_rust["beta_cif_fx"]) - pt_ref["iv_beta_cif_fx"]),
            abs(float(pt_iv_rust["beta_landed_tariff"]) - pt_ref["iv_beta_landed_tariff"]),
            abs(float(pt_iv_rust["eta_quantity_tariff"]) - pt_ref["iv_eta_quantity_tariff"]),
            abs(float(pt_iv_rust["eta_value_tariff"]) - pt_ref["iv_eta_value_tariff"]),
            abs(float(pt_iv_rust["cif_price_reg"]["std_errors"][0]) - pt_ref["iv_cif_cgm_se"][0]),
            abs(float(pt_iv_rust["cif_price_reg"]["std_errors"][1]) - pt_ref["iv_cif_cgm_se"][1]),
            abs(float(dom_r["psi_own_tariff"]) - pt_ref["psi_own_tariff"]),
            abs(float(dom_r["psi_input_tariff"]) - pt_ref["psi_input_tariff"]),
            abs(float(dom_r["psi_fx"]) - pt_ref["psi_fx"]),
        ]

        max_abs_diff = max(
            max(trq_diffs),
            max(mtrq_diffs),
            max(roo_diffs),
            arm_ev_diff,
            max(pt_diffs),
            float(arm_rust["max_market_clearing_residual"]),
            trq_max_kkt,
        )
        max_rel_diff = max(arm_ev_rel, max(pt_diffs), max(roo_diffs), max(mtrq_diffs))

        total_rust_ms = trq_ms + roo_ms + arm_ms + pt_iv_ms
        total_py_ms = py_trq_ms + py_roo_ms + py_arm_ms + py_pt_ms
        scale_speedup = py_arm_ms / arm_ms
        suite_speedup = total_py_ms / total_rust_ms

        results = {
            "repo": "trqroo-rs",
            "crate": "trqroo",
            "domain": "macro-trade",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_host": "m5",
            "engines": {
                "rust_m5": {
                    "median_ms": round(arm_ms, 3),
                    "scale_ms_median": round(arm_ms, 3),
                    "peak_rss_mib": round(max(arm_rss, trq_rss, roo_rss, pt_rss), 2),
                },
                "python_m5": {
                    "median_ms": round(py_arm_ms, 3),
                    "scale_ms_median": round(py_arm_ms, 3),
                    "peak_rss_mib": round(py_rss_mib, 2),
                },
            },
            "speedups": {
                "rust_vs_python": round(scale_speedup, 2),
                "rust_vs_python_full_suite": round(suite_speedup, 2),
            },
            "parity": {
                "max_abs_diff": float(f"{max_abs_diff:.3e}"),
                "max_rel_diff": float(f"{max_rel_diff:.3e}"),
                "trq_kkt_residual_max": float(f"{trq_max_kkt:.3e}"),
                "trq_vs_scipy_max_abs_diff": float(f"{max(trq_diffs):.3e}"),
                "multi_trq_kkt_residual_max": float(f"{float(mtrq_rust['max_kkt_residual']):.3e}"),
                "multi_trq_vs_scipy_max_abs_diff": float(f"{max(mtrq_diffs):.3e}"),
                "fill_rate_mle_vs_scipy_max_abs_diff": float(f"{max(fr_diffs):.3e}"),
                "roo_vs_scipy_max_abs_diff": float(f"{max(roo_diffs):.3e}"),
                "armington_market_clearing_residual_max": float(
                    f"{float(arm_rust['max_market_clearing_residual']):.3e}"
                ),
                "armington_ev_abs_diff": float(f"{arm_ev_diff:.3e}"),
                "armington_ev_rel_diff": float(f"{arm_ev_rel:.3e}"),
                "passthrough_vs_numpy_max_abs_diff": float(f"{max(pt_diffs):.3e}"),
                "passthrough_landed_identity_gap": float(
                    f"{float(pt_iv_rust['identity_gap_landed_vs_cif']):.3e}"
                ),
            },
            "breakdown_ms": {
                "trq_250_rust_ms": round(trq_ms, 3),
                "trq_250_python_ms": round(py_trq_ms, 3),
                "roo_250_rust_ms": round(roo_ms, 3),
                "roo_250_python_ms": round(py_roo_ms, 3),
                "armington_2000hs6_rust_ms": round(arm_ms, 3),
                "armington_2000hs6_python_ms": round(py_arm_ms, 3),
                "passthrough_ols_6000obs_rust_ms": round(pt_ols_ms, 3),
                "passthrough_iv_dom_6000obs_rust_ms": round(pt_iv_ms, 3),
                "passthrough_iv_dom_6000obs_python_ms": round(py_pt_ms, 3),
            },
        }

        if not args.check:
            out_path = args.out if args.out is not None else Path(__file__).resolve().parent / "results.json"
            out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2))

        # Enforce live parity bounds directly in --check and emission runs
        p = results["parity"]
        assert p["max_rel_diff"] <= 1e-8, p
        assert p["trq_kkt_residual_max"] <= 1e-8, p
        assert p["trq_vs_scipy_max_abs_diff"] <= 1e-8, p
        assert p["multi_trq_kkt_residual_max"] <= 1e-8, p
        assert p["multi_trq_vs_scipy_max_abs_diff"] <= 1e-6, p
        assert p["fill_rate_mle_vs_scipy_max_abs_diff"] <= 1e-3, p
        assert p["roo_vs_scipy_max_abs_diff"] <= 1e-10, p
        assert p["armington_market_clearing_residual_max"] <= 1e-8, p
        assert p["passthrough_vs_numpy_max_abs_diff"] <= 1e-10, p
        assert p["passthrough_landed_identity_gap"] <= 1e-12, p
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
