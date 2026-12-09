"""
CPU FNM-RSMA stress & baseline comparison for 33_J58_RSMA_FNM_QoS_Letter.
Evaluates 200 independent SISO RSMA FNM contexts (across Low-m, Nominal, High-m,
Q in {2,3,4,6,8,12}) comparing:
1) Exact Endpoint (Theorem 1, s_-) vs naive Midpoint-s and Upper-s_+ baselines
   (verifying true worst-case FNM outage probability across s in [s_-, s_+]).
2) Exact Endpoint vs Lipschitz Continuum Lower Envelope (Eq. 25, J in {8, 32, 128})
   in both low-outage (epsilon=0.05) and high-outage boundary regimes (epsilon in {0.20, 0.50}).
3) O(Q) Scalar Feasibility Oracle (Proposition 2) vs SciPy HiGHS LP parity & scaling
   across Q in {2, 4, 6, 8, 12}.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import gamma as gamma_fn
from scipy.special import gammainc

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"


def fnm_cdf(x: float, m: float, s: float, omega: float) -> float:
    if x <= 0.0:
        return 0.0
    z = (m * s * x) / ((s - 1.0) * omega)
    p1 = float(gammainc(m, z))
    if z <= 0.0:
        return 0.0
    # Compute z^{-s} * gamma(m+s, z) / Gamma(m) using log-gamma stability
    # gamma(a, z)/Gamma(a) = gammainc(a, z)
    log_ratio = (
        math.lgamma(m + s)
        - math.lgamma(m)
        - s * math.log(z)
    )
    val_p2 = float(gammainc(m + s, z))
    if val_p2 == 0.0:
        p2 = 0.0
    else:
        p2 = math.exp(log_ratio) * val_p2
    return float(max(0.0, min(1.0, p1 - p2)))


def fnm_lipschitz_Lm(m: float, ell: float) -> float:
    return (
        math.exp(m * math.log(m) - m - math.lgamma(m))
        * (1.0 / (ell * (ell - 1.0)) + 1.0 / (ell * ell))
    )


def worst_cdf_continuum_grid(x: float, m: float, s_lo: float, s_hi: float, omega: float) -> float:
    """True worst-case CDF over [s_lo, s_hi] via dense 65-point grid + endpoints."""
    grid = np.linspace(s_lo, s_hi, 65)
    return max(fnm_cdf(x, m, float(s), omega) for s in grid)


def lipschitz_lower_quantile(
    eps: float, m: float, s_lo: float, s_hi: float, omega: float, J: int
) -> Tuple[float, bool]:
    """Find largest x such that B_+(x) <= eps using J uniform subintervals."""
    edges = np.linspace(s_lo, s_hi, J + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    ells = edges[:-1]
    widths = edges[1:] - edges[:-1]
    lip_terms = np.array([0.5 * w * fnm_lipschitz_Lm(m, float(el)) for w, el in zip(widths, ells)])

    def b_plus(x: float) -> float:
        vals = [fnm_cdf(x, m, float(sm), omega) + float(lt) for sm, lt in zip(mids, lip_terms)]
        return float(min(1.0, max(vals)))

    # Lower quantile requires B_+(x) <= eps -> check x down to 1e-12
    x_tiny = 1e-12
    if b_plus(x_tiny) > eps:
        return 0.0, False  # unresolved under partition J (Lip penalty > eps)
    hi = omega * 20.0
    while b_plus(hi) <= eps and hi < 1e6:
        hi *= 2.0
    x_sol = float(brentq(lambda x: b_plus(x) - eps, x_tiny, hi, xtol=1e-9, rtol=1e-9))
    return x_sol, True


def exact_endpoint_quantile(eps: float, m: float, s: float, omega: float) -> float:
    hi = omega * 20.0
    while fnm_cdf(hi, m, s, omega) < eps:
        hi *= 2.0
    return float(brentq(lambda x: fnm_cdf(x, m, s, omega) - eps, 1e-12, hi, xtol=1e-10, rtol=1e-10))


def scalar_feasible(
    t: float,
    rho: float,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    beta_bar: np.ndarray,
    wc: float,
    wq: np.ndarray,
) -> Tuple[bool, np.ndarray]:
    Q = len(wq)
    if t <= 0.0:
        a = np.full(Q + 1, 1.0 / (Q + 1))
        return True, a
    if np.any(kappa_c <= 0.0) or np.any(kappa_p <= 0.0):
        return False, np.zeros(Q + 1)
    theta_c = 2.0 ** (wc * t) - 1.0
    theta_q = 2.0 ** (wq * t) - 1.0
    bc = theta_c / (1.0 + theta_c)
    bq = theta_q / (1.0 + theta_q)
    eta_c = 1.0 / (rho * kappa_c)
    eta_p = 1.0 / (rho * kappa_p)
    c_min = float(np.max(bc * (1.0 + eta_c)))
    B = float(np.sum(bq * (1.0 + eta_p)))
    D = float(1.0 - np.sum(bq * (1.0 - beta_bar)))
    if not (D > 0.0 and c_min <= 1.0 and B + D * c_min <= 1.0 + 1e-12):
        return False, np.zeros(Q + 1)
    ell = bq * (1.0 + eta_p - (1.0 - beta_bar) * c_min)
    rem = max(0.0, 1.0 - c_min - float(np.sum(ell)))
    a = np.zeros(Q + 1, dtype=float)
    a[0] = c_min
    a[1:] = ell + rem / Q
    return True, a


def lp_feasible(
    t: float,
    rho: float,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    beta_bar: np.ndarray,
    wc: float,
    wq: np.ndarray,
) -> bool:
    Q = len(wq)
    if t <= 0.0:
        return True
    theta_c = 2.0 ** (wc * t) - 1.0
    theta_q = 2.0 ** (wq * t) - 1.0
    # Variables x = [a_c, a_1, ..., a_Q] >= 0, sum(x) = 1
    # Constraints:
    # -a_c + theta_c * sum(a_j) <= -theta_c / (rho * kappa_c[q])
    # -a_q + theta_q * (sum_{j!=q} a_j + beta_bar[q] * a_c) <= -theta_q / (rho * kappa_p[q])
    A_ub = []
    b_ub = []
    for q in range(Q):
        row_c = np.full(Q + 1, theta_c, dtype=float)
        row_c[0] = -1.0
        A_ub.append(row_c)
        b_ub.append(-theta_c / (rho * kappa_c[q]))

        row_p = np.full(Q + 1, theta_q[q], dtype=float)
        row_p[0] = theta_q[q] * beta_bar[q]
        row_p[q + 1] = -1.0
        A_ub.append(row_p)
        b_ub.append(-theta_q[q] / (rho * kappa_p[q]))

    A_eq = np.ones((1, Q + 1), dtype=float)
    b_eq = np.array([1.0], dtype=float)
    res = linprog(
        c=np.zeros(Q + 1),
        A_ub=np.array(A_ub),
        b_ub=np.array(b_ub),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    return bool(res.success)


def solve_bisection(
    rho: float,
    kappa_c: np.ndarray,
    kappa_p: np.ndarray,
    beta_bar: np.ndarray,
    wc: float,
    wq: np.ndarray,
    use_lp: bool = False,
) -> Tuple[float, np.ndarray]:
    if np.any(kappa_c <= 0.0) or np.any(kappa_p <= 0.0):
        return 0.0, np.zeros(len(wq) + 1)
    lo, hi = 0.0, 1.0
    for _ in range(20):
        ok = lp_feasible(hi, rho, kappa_c, kappa_p, beta_bar, wc, wq) if use_lp else scalar_feasible(hi, rho, kappa_c, kappa_p, beta_bar, wc, wq)[0]
        if not ok:
            break
        hi *= 2.0
    for _ in range(38):
        mid = 0.5 * (lo + hi)
        ok = lp_feasible(mid, rho, kappa_c, kappa_p, beta_bar, wc, wq) if use_lp else scalar_feasible(mid, rho, kappa_c, kappa_p, beta_bar, wc, wq)[0]
        if ok:
            lo = mid
        else:
            hi = mid
    ok, a_sol = scalar_feasible(lo, rho, kappa_c, kappa_p, beta_bar, wc, wq)
    return float(lo), a_sol


def worst_realized_outage(
    t: float,
    a: np.ndarray,
    rho: float,
    m_arr: np.ndarray,
    s_lo: np.ndarray,
    s_hi: np.ndarray,
    omega: np.ndarray,
    beta_bar: np.ndarray,
    wc: float,
    wq: np.ndarray,
) -> float:
    if t <= 0.0:
        return 0.0
    Q = len(wq)
    theta_c = 2.0 ** (wc * t) - 1.0
    theta_q = 2.0 ** (wq * t) - 1.0
    ac = float(a[0])
    aq = a[1:]
    sum_priv = float(np.sum(aq))
    worst_p = 0.0
    for q in range(Q):
        dc = ac - theta_c * sum_priv
        dp = aq[q] - theta_q[q] * ((sum_priv - aq[q]) + beta_bar[q] * ac)
        xc = float("inf") if dc <= 0.0 else theta_c / (rho * dc)
        xp = float("inf") if dp <= 0.0 else theta_q[q] / (rho * dp)
        pc = 1.0 if not math.isfinite(xc) else worst_cdf_continuum_grid(xc, float(m_arr[q]), float(s_lo[q]), float(s_hi[q]), float(omega[q]))
        pp = 1.0 if not math.isfinite(xp) else worst_cdf_continuum_grid(xp, float(m_arr[q]), float(s_lo[q]), float(s_hi[q]), float(omega[q]))
        worst_p = max(worst_p, pc, pp)
    return float(worst_p)


def generate_contexts(rng: np.random.Generator, n_per_cell: int = 10) -> List[Dict[str, object]]:
    regimes = [
        ("low_m", (0.5, 1.0), (1.15, 2.2), (0.0, 14.0), (0.0, 0.05)),
        ("nominal", (1.0, 2.0), (1.2, 4.5), (8.0, 24.0), (0.01, 0.08)),
        ("high_m", (2.0, 4.0), (2.0, 12.0), (18.0, 35.0), (0.0, 0.12)),
    ]
    q_list = [2, 3, 4, 6, 8, 12]
    contexts: List[Dict[str, object]] = []
    cid = 0
    for r_name, m_rng, s_rng, snr_rng, b_rng in regimes:
        for Q in q_list:
            for _ in range(n_per_cell):
                m_val = float(rng.uniform(*m_rng))
                s_lo = float(rng.uniform(s_rng[0], s_rng[0] + 0.35 * (s_rng[1] - s_rng[0])))
                s_hi = float(rng.uniform(s_lo + 0.25 * (s_rng[1] - s_rng[0]), s_rng[1]))
                snr_db = float(rng.uniform(*snr_rng))
                rho = 10.0 ** (snr_db / 10.0)
                contexts.append(
                    {
                        "id": cid,
                        "regime": r_name,
                        "Q": Q,
                        "rho": rho,
                        "m": np.full(Q, m_val, dtype=float),
                        "s_lo": np.full(Q, s_lo, dtype=float),
                        "s_hi": np.full(Q, s_hi, dtype=float),
                        "omega": rng.uniform(0.7, 1.3, size=Q),
                        "beta_bar": rng.uniform(b_rng[0], b_rng[1], size=Q),
                        "wc": float(rng.uniform(0.9, 1.1)),
                        "wq": rng.uniform(0.7, 1.3, size=Q),
                    }
                )
                cid += 1
    return contexts


def main() -> None:
    rng = np.random.default_rng(52066)
    contexts = generate_contexts(rng, n_per_cell=11)  # 3*6*11 = 198 contexts; let's add 2 nominal Q=4 -> 200
    contexts.extend(generate_contexts(rng, n_per_cell=1)[:2])
    assert len(contexts) == 200

    # Part A: Baseline FNM parameter choice (Endpoint s_- vs Midpoint vs Upper s_+) at eps=0.05
    # plus Lipschitz continuum envelope J in {8, 32, 128}
    eps = 0.05
    rows_a: List[Dict[str, object]] = []
    t_exact_all = []

    methods = [
        "exact_endpoint_s_minus",
        "midpoint_s",
        "upper_s_plus",
        "lipschitz_J8",
        "lipschitz_J32",
        "lipschitz_J128",
    ]
    stats = {m: {"t": [], "worst_out": [], "viol_count": 0, "unresolved": 0, "ms": []} for m in methods}

    for ctx in contexts:
        Q = int(ctx["Q"])
        m_arr = ctx["m"]
        s_lo = ctx["s_lo"]
        s_hi = ctx["s_hi"]
        omega = ctx["omega"]
        rho = float(ctx["rho"])
        beta_bar = ctx["beta_bar"]
        wc = float(ctx["wc"])
        wq = ctx["wq"]

        # Exact endpoint (Theorem 1, since 0.05 <= 1/(m+1) for all m <= 4)
        t0 = time.perf_counter()
        k_exact = np.array([exact_endpoint_quantile(eps, float(m_arr[q]), float(s_lo[q]), float(omega[q])) for q in range(Q)])
        t_ex, a_ex = solve_bisection(rho, k_exact, k_exact, beta_bar, wc, wq)
        dt_ex = (time.perf_counter() - t0) * 1000.0
        wo_ex = worst_realized_outage(t_ex, a_ex, rho, m_arr, s_lo, s_hi, omega, beta_bar, wc, wq)
        stats["exact_endpoint_s_minus"]["t"].append(t_ex)
        stats["exact_endpoint_s_minus"]["worst_out"].append(wo_ex)
        stats["exact_endpoint_s_minus"]["viol_count"] += int(wo_ex > eps + 1e-4)
        stats["exact_endpoint_s_minus"]["ms"].append(dt_ex)

        # Midpoint s
        t0 = time.perf_counter()
        s_mid = 0.5 * (s_lo + s_hi)
        k_mid = np.array([exact_endpoint_quantile(eps, float(m_arr[q]), float(s_mid[q]), float(omega[q])) for q in range(Q)])
        t_mid, a_mid = solve_bisection(rho, k_mid, k_mid, beta_bar, wc, wq)
        dt_mid = (time.perf_counter() - t0) * 1000.0
        wo_mid = worst_realized_outage(t_mid, a_mid, rho, m_arr, s_lo, s_hi, omega, beta_bar, wc, wq)
        stats["midpoint_s"]["t"].append(t_mid)
        stats["midpoint_s"]["worst_out"].append(wo_mid)
        stats["midpoint_s"]["viol_count"] += int(wo_mid > eps + 1e-4)
        stats["midpoint_s"]["ms"].append(dt_mid)

        # Upper s_+
        t0 = time.perf_counter()
        k_up = np.array([exact_endpoint_quantile(eps, float(m_arr[q]), float(s_hi[q]), float(omega[q])) for q in range(Q)])
        t_up, a_up = solve_bisection(rho, k_up, k_up, beta_bar, wc, wq)
        dt_up = (time.perf_counter() - t0) * 1000.0
        wo_up = worst_realized_outage(t_up, a_up, rho, m_arr, s_lo, s_hi, omega, beta_bar, wc, wq)
        stats["upper_s_plus"]["t"].append(t_up)
        stats["upper_s_plus"]["worst_out"].append(wo_up)
        stats["upper_s_plus"]["viol_count"] += int(wo_up > eps + 1e-4)
        stats["upper_s_plus"]["ms"].append(dt_up)

        # Lipschitz J in {8, 32, 128}
        for J in (8, 32, 128):
            key = f"lipschitz_J{J}"
            t0 = time.perf_counter()
            k_lip = np.zeros(Q, dtype=float)
            resolved_all = True
            for q in range(Q):
                kv, ok_q = lipschitz_lower_quantile(eps, float(m_arr[q]), float(s_lo[q]), float(s_hi[q]), float(omega[q]), J)
                k_lip[q] = kv
                resolved_all = resolved_all and ok_q
            if resolved_all:
                t_l, a_l = solve_bisection(rho, k_lip, k_lip, beta_bar, wc, wq)
                wo_l = worst_realized_outage(t_l, a_l, rho, m_arr, s_lo, s_hi, omega, beta_bar, wc, wq)
            else:
                t_l = 0.0
                wo_l = 0.0
                stats[key]["unresolved"] += 1
            dt_l = (time.perf_counter() - t0) * 1000.0
            stats[key]["t"].append(t_l)
            stats[key]["worst_out"].append(wo_l)
            stats[key]["viol_count"] += int(wo_l > eps + 1e-4)
            stats[key]["ms"].append(dt_l)

    baseline_summary = []
    t_exact_arr = np.array(stats["exact_endpoint_s_minus"]["t"])
    for m in methods:
        t_arr = np.array(stats[m]["t"])
        wo_arr = np.array(stats[m]["worst_out"])
        ms_arr = np.array(stats[m]["ms"])
        baseline_summary.append(
            {
                "method": m,
                "n_contexts": len(contexts),
                "unresolved": stats[m]["unresolved"],
                "viol_count": stats[m]["viol_count"],
                "viol_rate": float(stats[m]["viol_count"] / len(contexts)),
                "mean_worst_outage": float(np.mean(wo_arr)),
                "max_worst_outage": float(np.max(wo_arr)),
                "mean_t": float(np.mean(t_arr)),
                "mean_t_gap_vs_exact": float(np.mean(t_arr - t_exact_arr)),
                "mean_total_ms": float(np.mean(ms_arr)),
            }
        )

    # Part B: High-outage boundary stress test (eps in {0.50, 0.85, 0.95} on m>=2, testing beyond Corollary 1 & Theorem 1)
    boundary_rows = []
    for eps_b in (0.50, 0.85, 0.95):
        hi_m_ctxs = [c for c in contexts if float(c["m"][0]) >= 2.0][:60]
        n_end_unsafe = 0
        n_lip_unresolved = 0
        max_end_out = 0.0
        for ctx in hi_m_ctxs:
            Q = int(ctx["Q"])
            k_end = np.array([exact_endpoint_quantile(eps_b, float(ctx["m"][q]), float(ctx["s_lo"][q]), float(ctx["omega"][q])) for q in range(Q)])
            t_e, a_e = solve_bisection(float(ctx["rho"]), k_end, k_end, ctx["beta_bar"], float(ctx["wc"]), ctx["wq"])
            wo_e = worst_realized_outage(t_e, a_e, float(ctx["rho"]), ctx["m"], ctx["s_lo"], ctx["s_hi"], ctx["omega"], ctx["beta_bar"], float(ctx["wc"]), ctx["wq"])
            if wo_e > eps_b + 1e-4:
                n_end_unsafe += 1
            max_end_out = max(max_end_out, wo_e)

            # Check Lipschitz J=64
            ok_all = True
            for q in range(Q):
                _, ok_q = lipschitz_lower_quantile(eps_b, float(ctx["m"][q]), float(ctx["s_lo"][q]), float(ctx["s_hi"][q]), float(ctx["omega"][q]), 64)
                ok_all = ok_all and ok_q
            if not ok_all:
                n_lip_unresolved += 1
        boundary_rows.append(
            {
                "epsilon": eps_b,
                "n_high_m": len(hi_m_ctxs),
                "endpoint_s_minus_breaches": n_end_unsafe,
                "endpoint_breach_rate": float(n_end_unsafe / len(hi_m_ctxs)),
                "endpoint_max_outage": float(max_end_out),
                "lipschitz_J64_unresolved": n_lip_unresolved,
            }
        )

    # Part C: O(Q) Scalar vs HiGHS LP scaling up to Q=12
    scaling_rows = []
    for Q in (2, 4, 6, 8, 12):
        sub = [c for c in contexts if int(c["Q"]) == Q][:20]
        sc_ms, lp_ms, diffs = [], [], []
        for ctx in sub:
            k_exact = np.array([exact_endpoint_quantile(0.05, float(ctx["m"][q]), float(ctx["s_lo"][q]), float(ctx["omega"][q])) for q in range(Q)])
            t0 = time.perf_counter()
            t_sc, _ = solve_bisection(float(ctx["rho"]), k_exact, k_exact, ctx["beta_bar"], float(ctx["wc"]), ctx["wq"], use_lp=False)
            sc_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            t_lp, _ = solve_bisection(float(ctx["rho"]), k_exact, k_exact, ctx["beta_bar"], float(ctx["wc"]), ctx["wq"], use_lp=True)
            lp_ms.append((time.perf_counter() - t0) * 1000.0)
            diffs.append(abs(t_sc - t_lp))
        scaling_rows.append(
            {
                "Q": Q,
                "n_contexts": len(sub),
                "scalar_mean_ms": float(np.mean(sc_ms)),
                "lp_mean_ms": float(np.mean(lp_ms)),
                "speedup": float(np.mean(lp_ms) / max(1e-9, np.mean(sc_ms))),
                "max_t_diff": float(np.max(diffs)),
            }
        )

    with open(RESULTS_DIR / "fnm_200ctx_baselines.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(baseline_summary[0].keys()))
        w.writeheader()
        w.writerows(baseline_summary)

    with open(RESULTS_DIR / "fnm_q_scaling.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scaling_rows[0].keys()))
        w.writeheader()
        w.writerows(scaling_rows)

    report = {
        "baseline_200ctx": baseline_summary,
        "boundary_high_eps": boundary_rows,
        "q_scaling_scalar_vs_lp": scaling_rows,
    }
    with open(RESULTS_DIR / "fnm_200ctx_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("BASELINE 200-CTX:")
    for r in baseline_summary:
        print(r)
    print("\nHIGH-OUTAGE BOUNDARY:")
    for r in boundary_rows:
        print(r)
    print("\nQ SCALING:")
    for r in scaling_rows:
        print(r)


if __name__ == "__main__":
    main()
