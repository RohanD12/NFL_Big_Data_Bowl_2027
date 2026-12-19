"""
Iteration 1 -- viability check for "Bend or Brake".

Run after result.py (Step 1) and step2_game_turns.py (Step 2). Answers:
  1. Is in-game turning style stable within a player? (split-half reliability)
  2. Is Combine turning style stable? (attempt 1 vs 2; arc drills vs plant drills)
  3. Does Combine style predict NFL style on the SAME route type? (the Step 3a test)
  4. Does that change after adjusting for entry speed?
  5. Does in-game speed retention relate to separation at all?

Results and interpretation: docs/iteration-1-bend-or-brake.md
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from result import OUT_DIR


def zin(df, col, by):
    """z-score of `col` within groups `by` (e.g. within drill, or within route type)."""
    g = df.groupby(by)[col]
    return (df[col] - g.transform("mean")) / g.transform("std")


def main():
    ct = pd.read_csv(OUT_DIR / "combine_turns.csv")
    gt = pd.read_csv(OUT_DIR / "game_turns.csv")
    ct = ct[ct["source"] == "wr_route"].dropna(subset=["nfl_route"]).copy()

    ct["z_ret"] = zin(ct, "speed_retention", ["drill_name", "turn_number"])
    ct["z_rad"] = zin(ct.assign(lr=np.log1p(ct["turn_radius"])), "lr", ["drill_name", "turn_number"])
    gt["z_ret"] = zin(gt, "speed_retention", "route_ran")
    gt["z_rad"] = zin(gt.assign(lr=np.log1p(gt["turn_radius"])), "lr", "route_ran")

    # 1) In-game split-half reliability (odd vs even routes), Spearman-Brown corrected
    print("1) In-game style reliability (odd vs even routes, players with >= 40 breaks)")
    gt = gt.sort_values(["nfl_id", "game_id", "play_id"])
    gt["half"] = gt.groupby("nfl_id").cumcount() % 2
    n = gt.groupby("nfl_id").size()
    for col, label in [("z_ret", "speed retention"), ("z_rad", "turn radius")]:
        h = gt.groupby(["nfl_id", "half"])[col].mean().unstack()
        h = h[n.reindex(h.index) >= 40].dropna()
        r = h[0].corr(h[1])
        print(f"   {label:15s} r={r:.2f}  corrected={2 * r / (1 + r):.2f}  n={len(h)}")
    for route in ["HITCH", "OUT", "IN", "SLANT", "CROSS"]:
        s = gt[gt["route_ran"] == route].copy()
        s["half"] = s.groupby("nfl_id").cumcount() % 2
        h = s.groupby(["nfl_id", "half"])["z_ret"].mean().unstack()
        cnt = s.groupby("nfl_id").size()
        h = h[cnt.reindex(h.index) >= 20].dropna()
        print(f"   retention on {route:6s} r={h[0].corr(h[1]):+.2f}  n={len(h)}")

    # 2) Combine reliability
    print("\n2) Combine style reliability")
    rep = ct.groupby(["nfl_id", "drill_name", "attempt"])["z_ret"].mean().reset_index()
    rep["k"] = rep.groupby(["nfl_id", "drill_name"]).cumcount()
    w = rep.pivot_table(index=["nfl_id", "drill_name"], columns="k", values="z_ret").dropna(subset=[0, 1])
    print(f"   attempt 1 vs attempt 2 (same drill): r={w[0].corr(w[1]):.2f}  n={len(w)}")
    arc = ct[ct["nfl_route"].isin(["OUT", "SLANT", "CORNER", "IN"])].groupby("nfl_id")["z_ret"].mean()
    plant = ct[ct["drill_name"].isin(["CURL_ROUTE_RIGHT", "COMEBACK_ROUTE_RIGHT"])].groupby("nfl_id")["z_ret"].mean()
    j = pd.concat([arc, plant], axis=1, keys=["arc", "plant"]).dropna()
    print(f"   arc drills vs plant drills:          r={j['arc'].corr(j['plant']):.2f}  n={len(j)}")

    # 3) Route-matched persistence (Combine drill -> NFL route of the same type)
    print("\n3) Combine style vs NFL style, same route type (>= 10 NFL breaks on that route)")
    cm = ct.groupby(["nfl_id", "nfl_route"])[["z_ret", "z_rad"]].mean()
    gm = gt.groupby(["nfl_id", "route_ran"]).agg(
        z_ret=("z_ret", "mean"), z_rad=("z_rad", "mean"), n=("z_ret", "size"))
    gm.index.names = ["nfl_id", "nfl_route"]
    m = cm.join(gm, lsuffix="_c", rsuffix="_g", how="inner")
    m = m[m["n"] >= 10]
    for route, d in m.groupby(level="nfl_route"):
        print(f"   {route:7s} n={len(d):3d}  retention r={d['z_ret_c'].corr(d['z_ret_g']):+.2f}"
              f"  radius r={d['z_rad_c'].corr(d['z_rad_g']):+.2f}")
    print(f"   POOLED  n={len(m):3d}  retention r={m['z_ret_c'].corr(m['z_ret_g']):+.2f}"
          f"  radius r={m['z_rad_c'].corr(m['z_rad_g']):+.2f}")

    # 4) Adjust for entry speed (retention is a ratio, so entry speed could drive it)
    print("\n4) Same test, retention adjusted for entry speed")
    ct["res"] = smf.ols("speed_retention ~ entry_speed * C(drill_name)", ct).fit().resid
    gt["res"] = smf.ols("speed_retention ~ entry_speed * C(route_ran)", gt).fit().resid
    cm2 = ct.groupby(["nfl_id", "nfl_route"]).agg(rc=("res", "mean"), ec=("entry_speed", "mean"))
    gm2 = gt.groupby(["nfl_id", "route_ran"]).agg(
        rg=("res", "mean"), eg=("entry_speed", "mean"), n=("res", "size"))
    gm2.index.names = ["nfl_id", "nfl_route"]
    m2 = cm2.join(gm2, how="inner")
    m2 = m2[m2["n"] >= 10]
    print(f"   pooled (player-route pairs): r={m2['rc'].corr(m2['rg']):+.2f}  n={len(m2)}")
    for route, d in m2.groupby(level="nfl_route"):
        print(f"     {route:7s} r={d['rc'].corr(d['rg']):+.2f}")
    p = m2.groupby(level="nfl_id")[["rc", "rg"]].mean()
    print(f"   per player: r={p['rc'].corr(p['rg']):+.2f}  n={len(p)}"
          f"  (|r| > {1.96 / np.sqrt(len(p)):.2f} needed for p < .05)")
    print(f"   control -- Combine vs NFL entry speed: r={m2['ec'].corr(m2['eg']):+.2f}")

    # 5) Does in-game retention relate to separation?
    print("\n5) In-game speed retention vs separation_at_pass_forward (per route)")
    s = gt.dropna(subset=["separation_at_pass_forward"])
    print(f"   all routes: r={s['z_ret'].corr(s['separation_at_pass_forward']):+.3f}  n={len(s)}")
    for route, d in s.groupby("route_ran"):
        if len(d) > 500:
            print(f"   {route:7s} r={d['z_ret'].corr(d['separation_at_pass_forward']):+.3f}  n={len(d)}")


if __name__ == "__main__":
    main()
