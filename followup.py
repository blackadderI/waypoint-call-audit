"""Additional matched conditions, seed-26 replicates and saved-command replay controls."""

from collections import Counter
from math import dist, sqrt
from statistics import mean, stdev
from analyze import group, load, save, summarize, total

KEY = "split task seed model arm"
MODES = ("holdout", "single_depth")
REPEATS = {"holdout": 1, "repeat2": 2, "repeat3": 3}


def paired(block, fields, u, v, name):
    """Each episode appears once within a contrast. Explicitly retain unpaired outcomes."""
    cells = group([e for e in block if e["arm"] in (u, v)], fields)
    a, b = [], []
    for values in cells.values():
        arm = {e["arm"]: e for e in values}
        assert len(values) == 2 and set(arm) == {u, v}
        a.append(arm[u])
        b.append(arm[v])
    diffs = [
        x["calls"] - y["calls"] for x, y in zip(a, b) if x["success"] and y["success"]
    ]
    p, q = total(a, "success"), total(b, "success")
    x, y = total(a, "calls"), total(b, "calls")
    return dict(
        group=name,
        change=u + v,
        n=len(a),
        success_from=p,
        success_to=q,
        calls_from=x,
        calls_to=y,
        per_success_from=round(x / p, 4) if p else "",
        per_success_to=round(y / q, 4) if q else "",
        per_success_saved_pct=round(100 * (1 - (y / q) / (x / p)), 3)
        if p and q
        else "",
        both=len(diffs),
        fewer=sum(d > 0 for d in diffs),
        ties=diffs.count(0),
        more=sum(d < 0 for d in diffs),
        saved_jointly_solved=sum(diffs),
        mean_saved_jointly_solved=round(mean(diffs), 4) if diffs else "",
        by10_from=sum(e["success"] and e["calls"] <= 10 for e in a),
        by10_to=sum(e["success"] and e["calls"] <= 10 for e in b),
    )


def evaluate(episodes, calls):
    grid = [e for e in episodes if e["split"] in MODES]
    assert len(grid) == 72
    matched = group(grid, "task seed model")
    assert len(matched) == 18 and all(
        sorted(e["arm"] for e in g) == list("BCDE") for g in matched.values()
    )
    repeated = [
        dict(e, repeat=REPEATS[e["split"]])
        for e in episodes
        if e["split"] in REPEATS and e["seed"] == 26 and e["arm"] in ("D", "E")
    ]
    assert len(repeated) == 36
    both_new = [e for e in repeated if e["repeat"] > 1]
    by_arm = []
    for name, rows in (
        ("grid", grid),
        ("repeat_all", repeated),
        ("repeat_new", both_new),
    ):
        for (a,), v in sorted(group(rows, "arm").items()):
            by_arm.append(summarize(v, name, a))
    for rep in (1, 2, 3):
        for a in "DE":
            entries = [e for e in repeated if e["repeat"] == rep and e["arm"] == a]
            assert len(entries) == 6
            by_arm.append(summarize(entries, f"r{rep}", a))
    save("followup_summary", by_arm)
    comparisons = [
        paired(grid, "task seed model", u, v, "grid")
        for u, v in ("BC", "BD", "DE", "CE", "BE")
    ]
    for name, rows in (("seed26_all", repeated), ("seed26_new", both_new)):
        comparisons.append(paired(rows, "task model repeat", "D", "E", name))
    for rep in (1, 2, 3):
        comparisons.append(
            paired(
                [e for e in repeated if e["repeat"] == rep],
                "task model repeat",
                "D",
                "E",
                f"r{rep}",
            )
        )
    save("followup_contrasts", comparisons)
    factorial = []
    for (t, s, m), v in sorted(matched.items()):
        by = {e["arm"]: e for e in v}
        complete = all(e["success"] for e in v)
        bc = by["B"]["calls"] - by["C"]["calls"]
        de = by["D"]["calls"] - by["E"]["calls"]
        factorial.append(
            dict(
                task=t,
                seed=s,
                model=m,
                **{k: row["calls"] for k, row in sorted(by.items())},
                all_succeed=int(complete),
                rgb_single_minus_depth_single=bc if complete else "",
                rgb_batch_minus_depth_batch=de if complete else "",
                depth_saving_difference=bc - de if complete else "",
            )
        )
    save("factorial", factorial)
    cells = []
    for (t, m, a), v in sorted(group(repeated, "task model arm").items()):
        v = sorted(v, key=lambda x: x["repeat"])
        assert [r["repeat"] for r in v] == [1, 2, 3]
        c = [r["calls"] for r in v]
        cells.append(
            dict(
                task=t,
                model=m,
                arm=a,
                success=total(v, "success"),
                **{f"r{r['repeat']}": r["calls"] for r in v},
                **{f"s{r['repeat']}": r["success"] for r in v},
                mean=round(mean(c), 4),
                sample_sd=round(stdev(c), 4),
                call_range=max(c) - min(c),
            )
        )
    save("repeat_cells", cells)
    variation = []
    for a in "DE":
        within = [
            v for (_, _, k), v in group(repeated, "task model arm").items() if k == a
        ]
        assert len(within) == 6
        sdev = [stdev(e["calls"] for e in v) for v in within]
        variation.append(
            dict(
                arm=a,
                n_cells=len(sdev),
                pooled_within_sd=round(sqrt(mean(x * x for x in sdev)), 4),
                min_sd=round(min(sdev), 4),
                max_sd=round(max(sdev), 4),
            )
        )
    save("repeat_variation", variation)
    check_trace(episodes, calls)
    check_order_and_influence(episodes)
    cutoff_cost(episodes)


def check_trace(episodes, calls):
    traces = group(load("followup_poses"), KEY)
    requests = group(calls, KEY)
    followup = [
        r for r in episodes if r["split"] in ("single_depth", "repeat2", "repeat3")
    ]
    assert len(followup) == 42
    results = []
    for row in followup:
        key = tuple(row[k] for k in KEY.split())
        event = requests[key]
        poses = traces.get(key, [])
        assert len(poses) == row["waypoints"]
        assert Counter(r["call"] for r in poses) == {
            r["call"]: r["executed"] for r in event if r["executed"]
        }
        assert total(poses, "ticks") == total(event, "ticks")
        assert any(v["stable_steps"] >= 10 for v in poses) == bool(row["success"])
        closed = False
        closes = []
        lift = None
        for j, v in enumerate(poses, 1):
            assert j == v["j"]
            d = dist(
                [v["actual_" + k] for k in "xyz"], [v["target_" + k] for k in "xyz"]
            )
            assert abs(d - v["error_mm"]) < 1e-4
            if v["closed"] and not closed:
                closes.append(v["call"])
            closed = v["closed"]
            if lift is None and closed and v["bowl_dz_mm"] >= 30:
                lift = v["call"]
        results.append(
            dict(
                **dict(zip(KEY.split(), key)),
                success=row["success"],
                termination=row["stop"],
                calls=row["calls"],
                targets=row["waypoints"],
                first_close=closes[0] if closes else "",
                lift=lift or "",
                first_attempt_lift=int(
                    lift is not None and (len(closes) < 2 or lift < closes[1])
                ),
                extra_closes=max(len(closes) - 1, 0),
                over20=sum(r["error_mm"] > 20 for r in poses),
                **{
                    k: round(total(event, k), 4)
                    for k in ("request_s", "wait_s", "motion_s", "settle_s")
                },
                wall_s=round(row["wall_seconds"], 4),
                sim_s=row["sim_seconds"],
                tokens=row["total_tokens"],
            )
        )
    save("followup_episodes", results)
    phase_summary(results, requests)
    checks = load("replay_audit")
    assert len(checks) == 2
    for r in checks:
        (expected,) = [
            e
            for e in episodes
            if e["split"] in MODES
            and all(r[k] == e[k] for k in ("task", "seed", "arm", "model"))
        ]
        assert all(r[k] == expected[k] for k in ("stop", "calls", "waypoints"))
        assert r["success"] == str(bool(expected["success"]))
        assert all(r[k] == "True" for k in ("same_rgb", "same_state", "match_streaks"))
        assert r["steps"] == round(20 * expected["sim_seconds"])
        assert r["max_eef_mm"] == r["max_bowl_mm"] == 0


def check_order_and_influence(episodes):
    order = load("collection_order")
    assert [r["position"] for r in order] == list(range(1, 37))
    eligible = [
        r
        for r in episodes
        if r["split"] in ("repeat2", "repeat3")
        or (r["split"] == "single_depth" and r["seed"] != 26)
    ]
    assert Counter(tuple(r[k] for k in KEY.split()) for r in order) == Counter(
        tuple(r[k] for k in KEY.split()) for r in eligible
    )
    fingerprints = {(r["task"], r["seed"]): r["marked"] for r in load("checksums")}
    for r in order:
        assert r["marked"] == fingerprints[r["task"], r["seed"]]
    repeats = [r for r in eligible if r["seed"] == 26]
    for v in group([r for r in order if r["seed"] == 26], "task model").values():
        assert [r["arm"] for r in v] in (list("DEED"), list("EDDE"))
    influence = []
    for label in ("task", "task model", "task model split"):
        for omitted in sorted(group(repeats, label)):
            keep = [r for r in repeats if tuple(r[k] for k in label.split()) != omitted]
            influence.append(
                paired(
                    keep,
                    "task model split",
                    "D",
                    "E",
                    "omit_" + "_".join(map(str, omitted)),
                )
            )
    save("repeat_sensitivity", influence)


def phase_summary(results, requests):
    """Assign the whole lifting decision to approach, as in the primary analysis."""
    repeated = [r for r in results if r["split"] in ("repeat2", "repeat3")]
    pairs = group(repeated, "task model split")
    assert len(pairs) == 12 and all(len(v) == 2 for v in pairs.values())
    joint = [r for v in pairs.values() if all(e["success"] for e in v) for r in v]
    rows = []
    for name, block in (("all", repeated), ("joint", joint)):
        for arm in "DE":
            es = [r for r in block if r["arm"] == arm]
            for phase in ("through_lift", "after_lift"):
                events = [
                    c
                    for r in es
                    for c in requests[tuple(r[k] for k in KEY.split())]
                    if (c["call"] <= (r["lift"] or r["calls"]))
                    == (phase == "through_lift")
                ]
                w = total(events, "executed")
                g = sum(max(c["executed"] - 1, 0) for c in events)
                z = sum(c["executed"] == 0 for c in events)
                assert w - g + z == len(events)
                rows.append(
                    dict(
                        sample=name,
                        arm=arm,
                        phase=phase,
                        episodes=len(es),
                        without_lift=sum(not r["lift"] for r in es),
                        calls=len(events),
                        W=w,
                        G=g,
                        Z=z,
                        wait_s=round(total(events, "wait_s"), 3),
                        tokens=total(events, "totalTokens"),
                    )
                )
            assert rows[-1]["calls"] + rows[-2]["calls"] == total(es, "calls")
    save("repeat_phases", rows)


def cutoff_cost(episodes):
    """Retrospective completion curves, and a common penalty for unfinished tasks."""
    rows = []
    for arm in "DE":
        runs = [
            r
            for r in episodes
            if r["split"] in ("repeat2", "repeat3") and r["arm"] == arm
        ]
        assert len(runs) == 12
        for b in range(1, 36):
            done = [r for r in runs if r["success"] and r["calls"] <= b]
            unresolved = len(runs) - len(done)
            rows.append(
                dict(
                    arm=arm,
                    budget=b,
                    n=len(runs),
                    solved=len(done),
                    observed_calls=sum(min(b, r["calls"]) for r in runs),
                    solved_cost=total(done, "calls"),
                    unsolved_cost=b * unresolved,
                    capped_cost=total(done, "calls") + b * unresolved,
                )
            )
    save("repeat_cutoffs", rows)
    return rows
