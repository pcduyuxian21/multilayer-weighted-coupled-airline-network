"""Permutation test: OURS vs FTOPSIS Kendall tau against true propagation sigma.

The original report's permutation line (OURS vs KS, delta=-0.037, p=1.000) referenced
KS, which has been removed. This recomputes an honest two-sided permutation test for
OURS vs the new best baseline (FTOPSIS) on the SI and SIR benchmarks.

Alignment is by airport code (the two source CSVs order airports differently).
"""
import csv
import numpy as np
from scipy.stats import kendalltau

RES = "E:/WorkBuddy/working/paper/paper_1/paper_output/results_real"

# --- Load rankings (airport -> method rank). Keep only OURS & FTOPSIS. ---
with open(f"{RES}/rankings_real.csv", encoding="utf-8-sig") as f:
    rdr = csv.reader(f)
    hdr = next(rdr)
    rows = list(rdr)
k_ours = hdr.index("OURS")
k_fto = hdr.index("FTOPSIS")
rank = {r[0]: (float(r[k_ours]), float(r[k_fto])) for r in rows}

# --- Load sigma (SI, SIR), keyed by airport code ---
with open(f"{RES}/sigma_real.csv", encoding="utf-8-sig") as f:
    rdr = csv.reader(f)
    shdr = next(rdr)
    srows = list(rdr)
si_idx = shdr.index("SI")
sir_idx = shdr.index("SIR")
sig = {r[0]: (float(r[si_idx]), float(r[sir_idx])) for r in srows}

# --- Intersection by airport code ---
common = sorted(set(rank) & set(sig))
assert common, "no common airports"
ours = np.array([rank[a][0] for a in common])
ftop = np.array([rank[a][1] for a in common])
sig_si = np.array([sig[a][0] for a in common])
sig_sir = np.array([sig[a][1] for a in common])
print(f"aligned airports: {len(common)}")


def delta_tau(rank_a, rank_b, sigma):
    ta = kendalltau(rank_a, sigma).correlation
    tb = kendalltau(rank_b, sigma).correlation
    return ta - tb, ta, tb


for name, s in [("SI", sig_si), ("SIR", sig_sir)]:
    obs_delta, ta, tb = delta_tau(ours, ftop, s)
    rng = np.random.default_rng(20260902)
    B = 2000
    n = len(s)
    count = 0
    for _ in range(B):
        perm = rng.permutation(n)
        s_p = s[perm]
        d, _, _ = delta_tau(ours, ftop, s_p)
        if abs(d) >= abs(obs_delta):
            count += 1
    p = (count + 1) / (B + 1)
    print(f"[{name}] tau_OURS={ta:.4f}  tau_FTOPSIS={tb:.4f}  delta={obs_delta:+.4f}  "
          f"perm(B={B}) p={p:.4f}")
