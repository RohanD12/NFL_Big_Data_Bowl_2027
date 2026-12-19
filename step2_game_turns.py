"""
Bend or Brake -- Step 2: find the same turns in NFL games.

For every route run by a WR who has a Combine Turn Signature (Step 1, result.py):
  1. Cut the tracking to the route window: ball snap -> ball arrives
     (or 1 s after the throw / 4 s after the snap if there's no arrival).
     After the catch, turns are run-after-catch, not the route.
  2. Detect turns with the SAME find_turns() used on the Combine drills.
  3. Keep the largest turn as the route break. (In games the first turn can be a
     release move off the line; the break is the biggest heading change.)
  4. Average per player into an in-game Turn Signature, with the bend score built the
     same way as Step 1 but comparing turns within the same NFL route type.

Note: game tracking only includes the 510 prospects, not defenders, so separation
can't be computed from positions here -- Step 3 uses player_play's
separation_at_pass_forward column.

Outputs (in outputs/):
  cache/wr_route_tracking.parquet   filtered tracking (so re-runs skip the 2 GB read)
  game_turns.csv                    one row per route with a detected break
  turn_signature_game.csv           one row per player
  figures/check_game_*.png          sample routes with the detected apex
"""

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse Step 1's settings and detector so both sides are measured identically.
from result import DATA_DIR, FIG_DIR, HALF_WINDOW, OUT_DIR, find_turns

CACHE = OUT_DIR / "cache" / "wr_route_tracking.parquet"
SEASONS = [2023, 2024, 2025]

# Routes with a real break. GO (no break) and SCREEN (behind the line) are skipped.
BREAK_ROUTES = ["HITCH", "OUT", "IN", "SLANT", "CROSS", "POST", "CORNER", "FLAT", "WHEEL", "ANGLE"]

# Where the route window ends, in order of preference.
END_EVENTS = ["pass_arrived"]
THROW_EVENTS = ["pass_forward"]
STOP_EVENTS = ["qb_sack", "qb_strip_sack", "run", "autoevent_passinterrupted", "handoff"]
AFTER_THROW_FRAMES = 10    # 1.0 s after the throw if no arrival event
MAX_ROUTE_FRAMES = 40      # 4.0 s after the snap if nothing else ends it
MIN_BREAKS_PER_PLAYER = 20 # players with fewer detected breaks get no game bend score
# No extra filter is needed for turns right at the snap or the window's end:
# find_turns needs HALF_WINDOW (0.8 s) of data on both sides, so it can't find them.


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_routes():
    """Routes from player_play for the WRs who have a Combine signature."""
    sig = pd.read_csv(OUT_DIR / "turn_signature_combine.csv")
    wr_ids = set(sig.loc[sig["route_n_turns"].notna(), "nfl_id"])

    pp = pd.read_csv(DATA_DIR / "player_play.csv", usecols=[
        "game_id", "play_id", "nfl_id", "route_ran", "play_nullified_by_penalty",
        "pass_result", "target", "separation_at_pass_forward", "pass_length",
        "yards_gained", "expected_points_added", "team_coverage_man_zone",
    ])
    routes = pp[pp["nfl_id"].isin(wr_ids)
                & pp["route_ran"].isin(BREAK_ROUTES)
                & (pp["play_nullified_by_penalty"] != "Y")]
    return routes.drop(columns="play_nullified_by_penalty")


def load_tracking(routes):
    """
    Read the three game tracking files (~2 GB) and keep only the rows for these
    routes. The result is cached as parquet, which loads in seconds next time.
    """
    if CACHE.exists():
        print(f"Using cached tracking: {CACHE}")
        return pd.read_parquet(CACHE)

    keys = routes[["game_id", "play_id", "nfl_id"]].drop_duplicates()
    ids = set(keys["nfl_id"])
    parts = []
    for season in SEASONS:
        t0 = time.time()
        # engine="pyarrow" reads CSVs in parallel -- several times faster for big files
        g = pd.read_csv(DATA_DIR / f"game_tracking_{season}.csv", engine="pyarrow",
                        usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "event"])
        g = g[g["nfl_id"].isin(ids)]                       # cheap filter first
        g = g.merge(keys, on=["game_id", "play_id", "nfl_id"])   # then exact routes
        parts.append(g[["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "event"]])
        print(f"  {season}: kept {len(g):,} rows in {time.time() - t0:.0f}s")

    trk = pd.concat(parts, ignore_index=True)
    trk["time"] = pd.to_datetime(trk["time"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    trk.to_parquet(CACHE, index=False)
    return trk


# ---------------------------------------------------------------------------
# Route window + break detection for one route
# ---------------------------------------------------------------------------
def first_index(events, names, start=0):
    """Index of the first frame at or after `start` whose event is in `names`, else None."""
    hits = np.flatnonzero(np.isin(events[start:], names))
    return start + hits[0] if len(hits) else None


def route_window(play):
    """Slice the play from the snap to when the route is over."""
    ev = play["event"].to_numpy()
    snap = first_index(ev, ["ball_snap"])
    if snap is None:
        return None
    end = first_index(ev, END_EVENTS, snap)
    if end is None:
        throw = first_index(ev, THROW_EVENTS, snap)
        end = throw + AFTER_THROW_FRAMES if throw is not None else first_index(ev, STOP_EVENTS, snap)
    if end is None:
        end = snap + MAX_ROUTE_FRAMES
    return play.iloc[snap:min(end + 1, len(play))]


def detect_game_turns(trk, routes):
    rows = []
    W = HALF_WINDOW["wr_route"]
    info = routes.set_index(["game_id", "play_id", "nfl_id"])
    t0 = time.time()
    for i, (key, play) in enumerate(trk.groupby(["game_id", "play_id", "nfl_id"], sort=False)):
        win = route_window(play.sort_values("time"))
        if win is None:
            continue
        found = find_turns(win, None, W)
        if not found:
            continue
        brk = max(found, key=lambda d: d["turn_angle"])    # the route break
        rows.append({"game_id": key[0], "play_id": key[1], "nfl_id": key[2],
                     "n_turns_in_route": len(found), **brk})
        if (i + 1) % 10000 == 0:
            print(f"  {i + 1:,} routes processed ({time.time() - t0:.0f}s)")

    turns = pd.DataFrame(rows).merge(routes, on=["game_id", "play_id", "nfl_id"], how="left")
    return turns


# ---------------------------------------------------------------------------
# Per-player in-game signature (mirrors Step 1)
# ---------------------------------------------------------------------------
def build_game_signature(turns):
    t = turns.copy()
    t["log_radius"] = np.log1p(t["turn_radius"])
    grp = t.groupby("route_ran")
    t["recovery_filled"] = t["recovery_time"].fillna(grp["recovery_time"].transform("max"))

    def z(col):
        return (t[col] - grp[col].transform("mean")) / grp[col].transform("std")
    # Same recipe as Step 1, but "same drill" becomes "same NFL route type".
    t["turn_bend"] = (z("speed_retention") + z("log_radius") - z("recovery_filled")) / 3

    g = t.groupby("nfl_id")
    sig = pd.DataFrame({
        "game_n_breaks": g.size(),
        "game_retention": g["speed_retention"].mean(),
        "game_radius": g["turn_radius"].median(),
        "game_recovery": g["recovery_time"].mean(),
        "game_entry_speed": g["entry_speed"].mean(),
        "game_bend_score": g["turn_bend"].mean(),
    })
    sig.loc[sig["game_n_breaks"] < MIN_BREAKS_PER_PLAYER, "game_bend_score"] = np.nan
    return sig.reset_index(), t


# ---------------------------------------------------------------------------
# Sanity-check plot: a few routes of each type with the detected apex
# ---------------------------------------------------------------------------
def plot_game_checks(trk, turns, n=4, seed=0):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    show = ["HITCH", "OUT", "SLANT", "CROSS", "POST", "CORNER"]
    fig, axes = plt.subplots(len(show), n, figsize=(3.2 * n, 3 * len(show)), constrained_layout=True)
    by_key = trk.set_index(["game_id", "play_id", "nfl_id"]).sort_index()
    for r, route in enumerate(show):
        sample = turns[turns["route_ran"] == route].sample(n, random_state=seed)
        for c, (_, tr) in enumerate(sample.iterrows()):
            ax = axes[r, c]
            play = by_key.loc[(tr.game_id, tr.play_id, tr.nfl_id)].sort_values("time")
            win = route_window(play.reset_index())
            ax.plot(play["x"], play["y"], color="lightgray", lw=1)          # whole play
            sc = ax.scatter(win["x"], win["y"], c=win["s"], cmap="viridis", s=8, vmin=0, vmax=9)
            ax.scatter(tr.apex_x, tr.apex_y, marker="x", c="red", s=60)
            ax.set_title(f"{route}  ret {tr.speed_retention:.2f}  {tr.turn_angle:.0f}°", fontsize=9)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
    fig.colorbar(sc, ax=axes, label="speed (yd/s)", shrink=0.5)
    fig.suptitle("Game routes: gray = whole play, colored = route window, red x = detected break")
    fig.savefig(FIG_DIR / "check_game_routes.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    routes = load_routes()
    print(f"{len(routes):,} break routes from {routes['nfl_id'].nunique()} WRs")

    trk = load_tracking(routes)
    print(f"Tracking rows for those routes: {len(trk):,}")

    turns = detect_game_turns(trk, routes)
    turns.to_csv(OUT_DIR / "game_turns.csv", index=False)
    n_routes = trk.groupby(["game_id", "play_id", "nfl_id"]).ngroups
    print(f"\nBreak detected on {len(turns):,} of {n_routes:,} tracked routes ({len(turns) / n_routes:.0%})")
    rate = (turns.groupby("route_ran").size()
            / routes[routes.set_index(["game_id", "play_id", "nfl_id"]).index.isin(
                trk.set_index(["game_id", "play_id", "nfl_id"]).index.unique())]
            .groupby("route_ran").size())
    summary = turns.groupby("route_ran")[["turn_angle", "speed_retention", "turn_radius",
                                          "recovery_time"]].median()
    summary.insert(0, "detect_rate", rate)
    print(summary.round(2).sort_values("turn_angle").to_string())

    sig, turns_z = build_game_signature(turns)
    sig.to_csv(OUT_DIR / "turn_signature_game.csv", index=False)
    print(f"\nIn-game signatures: {sig['game_bend_score'].notna().sum()} WRs "
          f"with >= {MIN_BREAKS_PER_PLAYER} breaks")

    # ---- Quick preview of Step 3a (does the style persist?) -------------------
    comb = pd.read_csv(OUT_DIR / "turn_signature_combine.csv")
    both = comb.merge(sig, on="nfl_id").dropna(subset=["bend_score", "game_bend_score"])
    r = both["bend_score"].corr(both["game_bend_score"])
    rs = both["bend_score"].corr(both["game_bend_score"], method="spearman")
    print(f"\nPreview 3a: corr(Combine bend_score, game bend_score) = {r:.2f} "
          f"(Spearman {rs:.2f}), n = {len(both)} WRs")

    plot_game_checks(trk, turns)
    print(f"Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
