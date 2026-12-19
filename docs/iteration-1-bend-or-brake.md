# Iteration 1: Bend or Brake

**Status:** Stopped after Step 2 and a viability check. The main hypothesis did not hold.
**Branch:** `iteration-1/bend-or-brake` · **Tag:** `iteration-1-bend-or-brake`
**Data:** NFL Big Data Bowl 2027 (Kaggle), 2023–2025 draft classes

## The idea

Do some receivers keep their speed through a cut by bending around it ("Benders"), while others stop and redirect ("Planters")? If so, does the style a prospect shows at the Combine carry over to NFL routes, and does each style win on different routes? We guessed that Benders would win on crossers, posts and corners, and Planters on hitches, comebacks and outs.

The plan had three steps:

1. Build a Turn Signature from Combine tracking.
2. Find the same turns in NFL games.
3. Test three questions: does the style persist from Combine to NFL (3a), does it explain separation beyond 3-cone time (3b), and does style interact with route type (3c)?

Steps 3b and 3c both depend on 3a. If Combine style doesn't predict NFL style, there is nothing for a scout to act on.

## What we built

| File | What it does |
|---|---|
| `result.py` | **Step 1.** Detects turns in Combine drills and builds a Turn Signature for each player. |
| `step2_game_turns.py` | **Step 2.** Detects the route break in NFL games using the same detector. |
| `iteration1_viability_check.py` | Runs the reliability and persistence tests that ended this iteration. |

### How a turn is measured
- **Smoothing:** x/y positions are smoothed with a Savitzky–Golay filter (7 frames, 2nd order). Heading comes from the smoothed velocity, using the NFL convention of 0° = +y.
- **What counts as a turn:** the heading changes more than **45°** between 0.8 s before and 0.8 s after a frame (0.5 s for the 3-cone and shuttle). The player must be moving at least **1.5 yd/s at both ends** of that window, and entry speed must be at least **2.5 yd/s**.
- **Apex:** the frame where half of the heading change is complete.
- **Speed retention:** the lowest speed within 0.2 s of the apex, divided by the top speed in the second before it. This is the main number.
- **Turn radius:** speed divided by turn rate at the apex, in yards, capped at 30.
- **Recovery time:** seconds from the slowest point until speed is back to 90% of entry speed.
- **Bend score:** z-scores of retention, log(radius) and −recovery, averaged. Each z-score is computed **within the same drill and break** (Combine) or **within the same route type** (NFL), so running more curls doesn't make a player look like a Planter.

### Combine side (Step 1)
- **Drills used:** WR position drills with a real cut. These were curl, comeback, slant, speed out, dagger, slot sail, slot strike and post-corner, which cover about 100 WRs. The 3-cone and short shuttle cover only 38 WRs, so they serve as a secondary signal.
- **Detection:** 92% of 967 WR drill reps had their expected break detected.
- **Post-corner:** only the largest turn (the corner break) is kept, because the post stem is often too gentle to detect.

### NFL side (Step 2)
- **Routes:** 33,496 tracked routes by the 106 WRs who have a Combine signature. GO and SCREEN routes are excluded.
- **Route window:** snap → `pass_arrived`, or 1 s after `pass_forward`, or a sack, run or handoff, or else 4 s after the snap. The **largest** turn in the window is taken as the break.
- **Detection:** a break was found on 64% of routes. By route: outs and ins about 92%, slants 69%, hitches 62%, posts, crosses and corners 42–52%.
- **Coverage:** 90 WRs have at least 20 detected breaks.

### Bugs found by plotting (and fixed)
| Problem | Cause | Fix |
|---|---|---|
| Slants almost never detected (8%) | The apex was set to the slowest frame. On an arc speed never dips, so the apex landed at the start, during acceleration. | Apex = the half-heading-change point. |
| Combine score mixed drills | Curls force everyone to plant, so players who ran more curls looked like Planters. | z-scores within drill and break. |
| Fake 170–220° "breaks" right after the snap | Heading is just jitter while the player is nearly still. | Require at least 1.5 yd/s at both ends of the window. |
| Recovery time always 0 | It was measured from the apex, which can come before the speed dip. | Measure from the slowest frame. |
| Post and corner turns ambiguous | The gentle post stem was sometimes turn 1. | Keep only the largest turn. |

## Results

From `iteration1_viability_check.py`. "r" is a Pearson correlation.

**1. Is in-game style stable within a player?** Somewhat. Comparing odd-numbered routes with even-numbered ones gives r = 0.31 for retention, or **0.48** after Spearman–Brown correction (77 WRs). Radius gives **0.51**.

**2. Is Combine style stable?** Within a drill, somewhat: attempt 1 vs attempt 2 gives r = **0.52** (66 player-drills). Across drills, no: a player's retention on arc drills (slant, out, corner, dagger) vs plant drills (curl, comeback) gives r = **0.11**. Bending is drill-specific, not one general trait.

**3. Does Combine style predict NFL style on the same route? No.**

| Route | Player-routes | Retention r | Radius r |
|---|---|---|---|
| CORNER | 55 | −0.10 | −0.15 |
| HITCH | 70 | −0.14 | −0.16 |
| IN | 76 | −0.17 | −0.06 |
| OUT | 67 | −0.13 | −0.09 |
| SLANT | 46 | −0.17 | +0.07 |
| **Pooled** | **314** | **−0.15** | **−0.07** |

Adjusting retention for entry speed changes little: pooled r = −0.14. With one row per player it's r = **−0.09** (n = 78), which isn't significant (p < .05 would need |r| > 0.22).

**Control:** Combine entry speed vs NFL entry speed gives r = **+0.78**, using the same players, routes and pipeline. The matching and tracking work, so the null result is not a bug.

**5. Does in-game retention relate to separation?** Only weakly. Against `separation_at_pass_forward`, r = 0.05 across 18,263 routes. The largest value is on outs (r = 0.135), and hitches are next (0.087).

## Conclusion

Both measures are reliable enough (about 0.5) that a true connection of about 0.3 should have shown up. It didn't: the sign is negative on every route, and at the player level it is indistinguishable from zero. **A prospect's turning style at the Combine does not predict his turning style on NFL routes.** Because Steps 3b and 3c rest on that link, we stopped here instead of building them.

### Caveats
- **Sampling rate:** tracking is recorded 10 times a second, so a sharp cut is only 3–5 frames.
- **Few reps:** most players ran each Combine drill once.
- **Hitches:** hitches where the WR stops dead have no heading change while moving, so they aren't measured. Only hitches where he works back toward the ball are.
- **Deep routes:** posts and corners are often cut short when the ball goes elsewhere, which likely leans the sample toward routes on which the receiver was targeted.
- **Separation timing:** it's measured at the throw, which on timing routes can come before the break.

## What carries forward
- **The pipeline:** turn detection, route windows, and the matching from Combine drill to NFL route are tested and reusable.
- **A real finding:** raw speed carries over (0.78) while turning style does not. This becomes one row of the next iteration's scorecard.
- **Next iteration, the "drill translation scorecard":** run the same persistence test on several movement traits from the same turns. Candidates are entry speed, deceleration into the break, acceleration out of it, turn radius and retention. The result reports which Combine traits scouts can trust and which they can't.

## How to reproduce

Python 3.14 with pandas, numpy, scipy, statsmodels, matplotlib and pyarrow. Put the Kaggle data in `data/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/`, then run:

```powershell
$py = "C:\Users\user1\AppData\Local\Python\pythoncore-3.14-64\python.exe"
& $py result.py                       # Step 1, ~1 min
& $py step2_game_turns.py             # Step 2, ~1 min after the first run (it caches tracking)
& $py iteration1_viability_check.py   # the numbers above
```

Outputs go to `outputs/`. The CSVs and cache are git-ignored because they are built from Kaggle data; the check plots in `outputs/figures/` are committed.
