"""
Bend or Brake -- Step 1: build a "Turn Signature" for each prospect from Combine tracking.

For every cut a player makes in a Combine drill we measure:
  * speed_retention : speed at the apex of the turn / speed going into it   (main number)
  * turn_radius     : speed / turning rate at the apex, in yards (small = sharp plant)
  * recovery_time   : seconds from the apex until speed is back to 90% of entry speed

Then we average those per player. High retention + big radius + fast recovery = "Bender";
low retention + tiny radius = "Planter".

Sources of turns:
  * WR route drills (curl, slant, speed out, ...) -- the main signal, ~100 WRs.
  * 3-cone and short shuttle -- secondary, all positions, split into ~90 deg vs ~180 deg turns.

Outputs (in outputs/):
  combine_turns.csv              one row per detected turn
  turn_signature_combine.csv     one row per player
  figures/check_*.png            paths of a few players, to eyeball that detection works
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "nfl-big-data-bowl-2027" / "nfl-big-data-bowl-2027"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

HZ = 10                 # tracking is 10 frames per second
HALF_WINDOW = {         # frames: compare heading this far before vs after each frame
    "wr_route": 8,      # 0.8 s -- route breaks (slant, post) are gentle and spread out
    "agility": 5,       # 0.5 s -- 3-cone/shuttle turns come ~1 s apart, so keep it short
}
TURN_THRESHOLD = 45     # degrees of heading change that count as a turn
                        # (45 rather than 60 so slants, ~55 deg, are included;
                        #  turn_angle is saved so you can filter later)
MIN_ENTRY_SPEED = 2.5   # yd/s -- ignore "turns" while barely moving (e.g. out of the stance)
MIN_HEADING_SPEED = 1.5 # yd/s -- heading is only trusted when moving at least this fast
                        # at BOTH ends of the window (a full plant in the middle is fine)
MIN_GAP_S = 0.6         # two apexes closer than this are the same turn
RECOVERY_FRAC = 0.9     # recovery = back to 90% of entry speed

# WR route drills with a real cut, and how many breaks each route has.
# Anything after the last break is catch/run-after-catch and is ignored.
# nfl_route is the closest NFL `route_ran` label, for Step 2 (verify the SLOT_* ones on video/plots).
WR_DRILLS = {
    "CURL_ROUTE_RIGHT":        {"breaks": 1, "nfl_route": "HITCH"},
    "COMEBACK_ROUTE_RIGHT":    {"breaks": 1, "nfl_route": "HITCH"},
    "SLANT_ROUTE_LEFT":        {"breaks": 1, "nfl_route": "SLANT"},
    "SPEED_OUT_LEFT":          {"breaks": 1, "nfl_route": "OUT"},
    "SPEED_OUT_ROUTE_LEFT":    {"breaks": 1, "nfl_route": "OUT"},
    "DAGGER_ROUTE_LEFT":       {"breaks": 1, "nfl_route": "IN"},
    "SLOT_SAIL_ROUTE_RIGHT":   {"breaks": 1, "nfl_route": "CORNER"},
    # ~147 deg break: a whip/return-style route, no clean NFL equivalent
    "SLOT_STRIKE_ROUTE_LEFT":  {"breaks": 1, "nfl_route": None},
    # The post stem is often a gentle (<45 deg) lean that isn't detected, so "turn 1"
    # would sometimes be the post and sometimes the corner. Keep only the largest
    # turn (= the corner break) so the same cut is always compared.
    "POST_CORNER_ROUTE_LEFT":  {"breaks": 1, "nfl_route": "CORNER", "keep": "largest"},
    "POST_CORNER_ROUTE_RIGHT": {"breaks": 1, "nfl_route": "CORNER", "keep": "largest"},
}
AGILITY_DRILLS = ["THREE_CONE_DRILL", "SHORT_SHUTTLE"]  # keep every turn in these


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_data():
    """Read the files Step 1 needs. Only player rows (not the ball) from the drills we use."""
    ct = pd.read_csv(DATA_DIR / "combine_tracking.csv")
    ct = ct[(ct["entity_type"] == "PLAYER")
            & ct["drill_name"].isin(list(WR_DRILLS) + AGILITY_DRILLS)]
    ct["time"] = pd.to_datetime(ct["time"])

    players = pd.read_csv(DATA_DIR / "players.csv")
    combine = pd.read_csv(DATA_DIR / "combine_results.csv")
    return ct, players, combine


# ---------------------------------------------------------------------------
# Turn detection for one rep (one player, one drill, one attempt)
# ---------------------------------------------------------------------------
def smooth_kinematics(rep):
    """
    Smooth x/y and get velocity from them. At 10 Hz a cut is only 3-5 frames,
    so raw frame-to-frame differences are noisy. Savitzky-Golay fits a small
    polynomial in a sliding window, which smooths but keeps the shape of the turn.
    """
    x, y = rep["x"].to_numpy(), rep["y"].to_numpy()
    win = 7 if len(x) >= 7 else (len(x) // 2) * 2 - 1   # window must be odd and <= length
    dt = 1 / HZ
    vx = savgol_filter(x, win, 2, deriv=1, delta=dt)
    vy = savgol_filter(y, win, 2, deriv=1, delta=dt)
    speed = np.hypot(vx, vy)
    # NFL convention: 0 deg = +y, 90 deg = +x (same as the `dir` column).
    # unwrap removes the jump from 359 -> 0 so heading changes are continuous.
    heading = np.unwrap(np.arctan2(vx, vy))
    turn_rate = np.gradient(heading, dt)                 # rad/s
    return speed, heading, turn_rate


def find_turns(rep, max_turns=None, W=5):
    """Return a list of dicts, one per turn, for a single rep sorted by time.
    W = half-window in frames for measuring heading change."""
    n = len(rep)
    if n < 2 * W + 3:
        return []

    speed, heading, turn_rate = smooth_kinematics(rep)
    t = (rep["time"] - rep["time"].iloc[0]).dt.total_seconds().to_numpy()

    # Heading change across a 1-second window centred on each frame.
    delta = np.full(n, np.nan)
    delta[W:n - W] = np.degrees(heading[2 * W:] - heading[:n - 2 * W])
    # When a player is nearly still (stance, pre-snap), "heading" is just jitter and
    # can swing 180 deg. Only trust a heading change if he's moving at both ends.
    ends_moving = np.zeros(n, dtype=bool)
    ends_moving[W:n - W] = (speed[2 * W:] >= MIN_HEADING_SPEED) & (speed[:n - 2 * W] >= MIN_HEADING_SPEED)
    is_turning = (np.abs(delta) > TURN_THRESHOLD) & ends_moving

    # Group consecutive "turning" frames into candidate turns.
    turns = []
    i = 0
    while i < n:
        if not is_turning[i]:
            i += 1
            continue
        # Extend while still turning in the SAME direction, so a post (left)
        # followed by a corner (right) becomes two turns, not one.
        j = i
        while j + 1 < n and is_turning[j + 1] and np.sign(delta[j + 1]) == np.sign(delta[i]):
            j += 1
        region = np.arange(i, j + 1)

        # Apex = frame where the player has completed HALF of the heading change.
        # Works for both styles: a planter's heading flips at the plant, so half-way
        # is the plant; a bender's heading changes gradually, so half-way is mid-arc.
        # (Using "slowest frame" fails on arcs: speed never dips, so the slowest frame
        # lands at the edge of the window while the player is still accelerating.)
        # Measured over the turn region itself: reaching further back can hit the
        # stance, where heading is noisy because the player is barely moving.
        h_in, h_out = heading[i], heading[j]
        span = region
        progress = (heading[span] - h_in) / (h_out - h_in) if h_out != h_in else np.zeros(len(span))
        apex = span[np.argmax(progress >= 0.5)]
        near = np.arange(max(0, apex - 2), min(n, apex + 3))
        slowest = near[np.argmin(speed[near])]
        apex_speed = speed[slowest]      # lowest speed within 0.2 s of the apex

        # Entry speed = fastest speed in the second before the apex
        # (skipping the last 0.2 s, which is already the turn).
        pre = np.arange(max(0, apex - 10), max(1, apex - 2))
        entry_speed = speed[pre].max() if len(pre) else np.nan

        if entry_speed >= MIN_ENTRY_SPEED and (not turns or t[apex] - turns[-1]["t_apex"] >= MIN_GAP_S):
            # Turn radius r = v / omega, averaged over the apex and its neighbours.
            nb = np.arange(max(0, apex - 1), min(n, apex + 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                radius = np.nanmedian(speed[nb] / np.abs(turn_rate[nb]))
            radius = float(np.clip(radius, 0, 30))   # cap straight-line "infinite" radii

            # Recovery: time from the slowest point until speed is back to 90% of entry.
            # (NaN if the rep/route window ends first.)
            after = np.where(speed[slowest:] >= RECOVERY_FRAC * entry_speed)[0]
            recovery = t[slowest + after[0]] - t[slowest] if len(after) else np.nan

            k = int(np.nanargmax(np.abs(delta[region])))
            turns.append({
                "t_apex": t[apex],
                "apex_frame": int(apex),
                "turn_angle": float(abs(delta[region][k])),
                "turn_dir": "left" if delta[region][k] < 0 else "right",
                "entry_speed": float(entry_speed),
                "apex_speed": float(apex_speed),
                "speed_retention": float(apex_speed / entry_speed),
                "turn_radius": radius,
                "recovery_time": recovery,
                "apex_x": float(rep["x"].iloc[apex]),
                "apex_y": float(rep["y"].iloc[apex]),
            })
        i = j + 1

    return turns[:max_turns] if max_turns else turns


# ---------------------------------------------------------------------------
# Run detection over every rep
# ---------------------------------------------------------------------------
def detect_all_turns(ct):
    rows = []
    keys = ["nfl_id", "drill_type", "drill_name", "event_id", "attempt"]
    for (nfl_id, drill_type, drill, event_id, attempt), rep in ct.groupby(keys, sort=False):
        rep = rep.sort_values("time")
        if drill in WR_DRILLS:
            cfg = WR_DRILLS[drill]
            found = find_turns(rep, None, HALF_WINDOW["wr_route"])
            if cfg.get("keep") == "largest":
                found = sorted(found, key=lambda d: d["turn_angle"], reverse=True)
            found = found[:cfg["breaks"]]
        else:
            found = find_turns(rep, None, HALF_WINDOW["agility"])
        for k, turn in enumerate(found, start=1):
            rows.append({"nfl_id": nfl_id, "drill_type": drill_type, "drill_name": drill,
                         "event_id": event_id, "attempt": attempt, "turn_number": k, **turn})

    turns = pd.DataFrame(rows)
    turns["source"] = np.where(turns["drill_name"].isin(WR_DRILLS), "wr_route", "agility")
    turns["nfl_route"] = turns["drill_name"].map({d: v["nfl_route"] for d, v in WR_DRILLS.items()})
    # 3-cone has ~90 deg turns (you can arc) and ~180 deg turns (everyone must plant).
    turns["angle_bucket"] = pd.cut(turns["turn_angle"], [0, 120, 360], labels=["~90", "~180"])
    return turns


# ---------------------------------------------------------------------------
# Per-player Turn Signature
# ---------------------------------------------------------------------------
def build_signature(turns, players, combine):
    def summarize(df, prefix):
        g = df.groupby("nfl_id")
        return pd.DataFrame({
            f"{prefix}_n_turns": g.size(),
            f"{prefix}_retention": g["speed_retention"].mean(),
            f"{prefix}_radius": g["turn_radius"].median(),     # median: radius is skewed
            f"{prefix}_recovery": g["recovery_time"].mean(),
            f"{prefix}_entry_speed": g["entry_speed"].mean(),
        })

    wr = turns[turns["source"] == "wr_route"]
    ag = turns[turns["source"] == "agility"]
    sig = pd.concat([
        summarize(wr, "route"),
        summarize(ag[ag["angle_bucket"] == "~90"], "agil90"),
        summarize(ag[ag["angle_bucket"] == "~180"], "agil180"),
    ], axis=1)

    # Bend score: one number, Bender (+) vs Planter (-), from the route-drill turns.
    # A curl forces a plant and a slant doesn't, so each turn is first compared only
    # with the same break of the same drill (z-score within drill_name + turn_number).
    # Then the three z-scores are averaged per turn (recovery flipped: faster = more
    # "bender") and per player. That way a WR isn't a "planter" just for running more curls.
    wr = wr.copy()
    wr["log_radius"] = np.log1p(wr["turn_radius"])
    wr["recovery_filled"] = wr["recovery_time"].fillna(
        wr.groupby(["drill_name", "turn_number"])["recovery_time"].transform("max"))
    grp = wr.groupby(["drill_name", "turn_number"])

    def z(col):
        return (wr[col] - grp[col].transform("mean")) / grp[col].transform("std")
    wr["turn_bend"] = (z("speed_retention") + z("log_radius") - z("recovery_filled")) / 3
    sig["bend_score"] = wr.groupby("nfl_id")["turn_bend"].mean()

    sig = sig.reset_index().merge(
        players[["nfl_id", "display_name", "nfl_position", "draft_year", "draft_overall_pick"]],
        on="nfl_id", how="left",
    ).merge(
        combine[["nfl_id", "forty", "three_cone", "short_shuttle", "ngs_athleticism_score"]],
        on="nfl_id", how="left",
    )
    lead = ["nfl_id", "display_name", "nfl_position", "draft_year", "bend_score"]
    return sig[lead + [c for c in sig.columns if c not in lead]].sort_values("bend_score", ascending=False)


# ---------------------------------------------------------------------------
# Sanity-check plots: does the apex land where the cut really is?
# ---------------------------------------------------------------------------
def plot_checks(ct, turns, sig, drill="CURL_ROUTE_RIGHT", n=3):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ran_drill = turns.loc[turns["drill_name"] == drill, "nfl_id"].unique()
    ranked = sig[sig["nfl_id"].isin(ran_drill)].dropna(subset=["bend_score"])
    picks = {"Bender": ranked.head(n)["nfl_id"], "Planter": ranked.tail(n)["nfl_id"]}

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), constrained_layout=True)
    for row, (label, ids) in enumerate(picks.items()):
        for col, nfl_id in enumerate(ids):
            ax = axes[row, col]
            rep = ct[(ct["nfl_id"] == nfl_id) & (ct["drill_name"] == drill)]
            if rep.empty:
                ax.set_title(f"{label}: no {drill}")
                ax.axis("off")
                continue
            rep = rep[rep["attempt"] == rep["attempt"].min()].sort_values("time")
            sc = ax.scatter(rep["x"], rep["y"], c=rep["s"], cmap="viridis", s=12)
            tt = turns[(turns["nfl_id"] == nfl_id) & (turns["drill_name"] == drill)
                       & (turns["attempt"] == rep["attempt"].iloc[0])]
            ax.scatter(tt["apex_x"], tt["apex_y"], marker="x", c="red", s=80, label="apex")
            name = sig.loc[sig["nfl_id"] == nfl_id, "display_name"].iloc[0]
            ret = tt["speed_retention"].iloc[0] if len(tt) else np.nan
            ax.set_title(f"{label}: {name}\nretention {ret:.2f}", fontsize=10)
            ax.set_aspect("equal")
            fig.colorbar(sc, ax=ax, label="speed (yd/s)", shrink=0.7)
    fig.suptitle(f"{drill}: top/bottom bend_score (red x = detected apex)")
    fig.savefig(FIG_DIR / f"check_{drill.lower()}.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(exist_ok=True)
    ct, players, combine = load_data()
    print(f"Loaded {len(ct):,} tracking rows from {ct['nfl_id'].nunique()} players")

    turns = detect_all_turns(ct)
    turns.to_csv(OUT_DIR / "combine_turns.csv", index=False)
    print(f"Detected {len(turns):,} turns")
    print(turns.groupby(["source", "angle_bucket"], observed=True)[
        ["speed_retention", "turn_radius", "recovery_time"]].median().round(2))

    # How many reps produced the expected number of breaks? (low % = detector needs tuning)
    reps = ct[ct["drill_name"].isin(WR_DRILLS)].groupby(["nfl_id", "drill_name", "attempt"]).size()
    found = turns[turns["source"] == "wr_route"].groupby(["nfl_id", "drill_name", "attempt"]).size()
    hit = found.reindex(reps.index).fillna(0)
    expected = reps.index.get_level_values("drill_name").map(lambda d: WR_DRILLS[d]["breaks"])
    print(f"\nWR reps with all breaks detected: {(hit.to_numpy() >= expected).mean():.0%} of {len(reps)}")
    print("by drill:", (hit >= expected.to_numpy()).groupby(level="drill_name").mean().round(2).to_dict())

    sig = build_signature(turns, players, combine)
    sig.to_csv(OUT_DIR / "turn_signature_combine.csv", index=False)
    wr_sig = sig[sig["route_n_turns"].notna()]
    print(f"\nTurn Signatures: {len(sig)} players ({len(wr_sig)} with route-drill turns)")
    print(wr_sig[["display_name", "nfl_position", "bend_score", "route_retention",
                  "route_radius", "route_recovery", "three_cone"]].head(5).round(2).to_string(index=False))
    print("...")
    print(wr_sig[["display_name", "nfl_position", "bend_score", "route_retention",
                  "route_radius", "route_recovery", "three_cone"]].tail(5).round(2).to_string(index=False))

    # Quick preview of Step 3b's question: is bending just the 3-cone in disguise?
    both = wr_sig.dropna(subset=["bend_score", "three_cone"])
    if len(both) > 10:
        r = both["bend_score"].corr(both["three_cone"])
        print(f"\ncorr(bend_score, 3-cone time) = {r:.2f}  (n={len(both)})")

    plot_checks(ct, turns, sig, "CURL_ROUTE_RIGHT")
    plot_checks(ct, turns, sig, "SPEED_OUT_ROUTE_LEFT")
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
