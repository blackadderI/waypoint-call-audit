"""Recompute the paper's numerical results from logged data. Python 3.9+, standard library."""

import csv
from collections import Counter, defaultdict
from itertools import combinations, product
from math import ceil, dist
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
ARMS = "BDE"
TASKS = (2, 6, 8)


def load(name):
    def parse(x):
        if x is None or len(x) > 30:
            return x
        try:
            return int(x)
        except ValueError:
            try:
                return float(x)
            except ValueError:
                return x

    with (BASE / "data" / (name + ".csv")).open(encoding="utf-8-sig") as file:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(file)]


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name + ".csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys.split())].append(r)
    return out


def total(rows, key):
    return sum(r[key] for r in rows)


def quantile(xs, p):
    """Nearest-rank quantile of a nonempty collection."""
    return sorted(xs)[ceil(p * len(xs)) - 1]


def validate():
    episodes = load("episodes")
    calls = load("calls")
    keys = "split task seed model arm"
    batches = group(calls, keys)
    assert len(episodes) == len(batches) == len(group(episodes, keys)) == 145
    assert len(calls) == total(episodes, "calls")
    assert Counter(e["split"] for e in episodes) == dict(
        development=36,
        holdout=54,
        single_depth=18,
        goal_probe=13,
        repeat2=12,
        repeat3=12,
    )
    states = {}
    for e in episodes:
        state = (e["initial_state_sha"], e["initial_rgb_sha"])
        assert states.setdefault((e["task"], e["seed"]), state) == state
        batch = batches[tuple(e[k] for k in keys.split())]
        assert [c["call"] for c in batch] == list(range(1, e["calls"] + 1))
        assert e["calls"] <= (10 if e["split"] == "goal_probe" else 35)
        assert e["waypoints"] == total(batch, "executed")
        assert e["success"] == int(any(c["stable"] >= 10 for c in batch))
        assert abs(20 * e["sim_seconds"] - total(batch, "ticks")) < 1e-5
        assert e["total_tokens"] == total(batch, "totalTokens")
        for c in batch:
            assert c["totalTokens"] == c["inputTokens"] + c["outputTokens"]
            assert c["cachedInputTokens"] <= c["inputTokens"]
            assert c["reasoningOutputTokens"] <= c["outputTokens"]
            assert (
                0 <= c["executed"] <= c["requested"] <= (1 if e["arm"] in "BC" else 3)
            )
        e["G"] = sum(max(0, c["executed"] - 1) for c in batch)
        e["Z"] = sum(c["executed"] == 0 for c in batch)
        assert e["calls"] == e["waypoints"] - e["G"] + e["Z"]
    hold = [e for e in episodes if e["split"] == "holdout"]
    paired = group(hold, "task seed model")
    assert len(paired) == 18 and all(
        sorted(e["arm"] for e in v) == list(ARMS) for v in paired.values()
    )
    hashes = group(load("checksums"), "task seed")
    assert len(hashes) == 9
    for rows in hashes.values():
        assert len(rows) == 6
        for field in ("initial", "main", "wrist", "marked"):
            assert len({r[field] for r in rows}) == 1
        for r in rows:
            assert (r["depth_files"] > 0) == (r["arm"] == "E")
    return episodes, calls


def summarize(es, label, arm):
    n = len(es)
    wins = total(es, "success")
    calls = total(es, "calls")
    return dict(
        sample=label,
        arm=arm,
        n=n,
        success=wins,
        calls=calls,
        per_success=round(calls / wins, 4) if wins else "",
        per_episode=round(calls / n, 4),
        **{
            "by_" + str(b): sum(e["success"] and e["calls"] <= b for e in es)
            if b <= (10 if es[0]["split"] == "goal_probe" else 35)
            else ""
            for b in (5, 10, 15, 20, 35)
        },
        waypoints=total(es, "waypoints"),
        G=total(es, "G"),
        Z=total(es, "Z"),
        wall_s=round(mean(e["wall_seconds"] for e in es), 3),
        sim_s=round(mean(e["sim_seconds"] for e in es), 3),
        tokens=total(es, "total_tokens"),
    )


def tables(es, calls):
    summaries = [
        summarize(v, s, a) for (s, a), v in sorted(group(es, "split arm").items())
    ]
    hold = [e for e in es if e["split"] == "holdout"]
    for key in ("model", "task"):
        for (s, a), v in sorted(group(hold, key + " arm").items()):
            summaries.append(summarize(v, str(s), a))
    for (a,), v in sorted(
        group(
            [
                e
                for e in es
                if e["seed"] == 26 and e["split"] in ("holdout", "single_depth")
            ],
            "arm",
        ).items()
    ):
        summaries.append(summarize(v, "seed26", a))
    save("summary", summaries)
    resources = []
    for (a,), rows in sorted(
        group([c for c in calls if c["split"] == "holdout"], "arm").items()
    ):
        values = [r["request_s"] for r in rows]
        assert all(r["stable"] >= 10 for r in rows if r["requested"] != r["executed"])
        fields = ["wait_s", "request_s", "motion_s", "settle_s"]
        tokens = [
            "inputTokens",
            "cachedInputTokens",
            "cacheWriteInputTokens",
            "outputTokens",
            "reasoningOutputTokens",
            "totalTokens",
            "retries",
        ]
        resources.append(
            dict(
                arm=a,
                calls=len(rows),
                requested=total(rows, "requested"),
                executed=total(rows, "executed"),
                truncated=sum(r["requested"] != r["executed"] for r in rows),
                **{k: round(total(rows, k) / 18, 3) for k in fields},
                median_s=round(median(values), 3),
                p90_s=round(quantile(values, 0.90), 3),
                **{k: total(rows, k) for k in tokens},
                **{
                    "size_" + str(i): sum(r["executed"] == i for r in rows)
                    for i in range(4)
                },
            )
        )
    save("resources", resources)
    return hold


def paired_analysis(hold):
    pairs = group(hold, "task seed model")
    assert all(e["success"] for e in hold)
    by_start = {
        (t, s, a): total(rows, "calls")
        for (t, s, a), rows in group(hold, "task seed arm").items()
    }
    # Enumerate ordered draws within each layout, keeping both models and all arms together.
    choices = list(product((26, 27, 28), repeat=3))
    draws = []
    for draw in product(choices, repeat=3):
        draws.append(
            {
                a: sum(
                    by_start[t, s, a]
                    for t, samples in zip(TASKS, draw)
                    for s in samples
                )
                for a in ARMS
            }
        )
    assert len(draws) == 19683
    rows = []
    for u, v in ("BD", "DE", "BE"):
        prev, new = [[e for e in hold if e["arm"] == a] for a in (u, v)]
        diffs = []
        for g in pairs.values():
            d = {e["arm"]: e["calls"] for e in g}
            diffs.append(d[u] - d[v])
        delta_w = total(prev, "waypoints") - total(new, "waypoints")
        delta_g = total(new, "G") - total(prev, "G")
        delta_z = total(prev, "Z") - total(new, "Z")
        assert sum(diffs) == delta_w + delta_g + delta_z
        pct = [100 * (1 - d[v] / d[u]) for d in draws]

        def reduction(skip):
            x, y = (
                total([e for e in rows if e["task"] != skip], "calls")
                for rows in (prev, new)
            )
            return round(100 * (1 - y / x), 3)

        rows.append(
            dict(
                change=u + v,
                saved=sum(diffs),
                delta_w=delta_w,
                delta_g=delta_g,
                delta_z=delta_z,
                fewer=sum(x > 0 for x in diffs),
                equal=diffs.count(0),
                more=sum(x < 0 for x in diffs),
                median_saved=median(diffs),
                pct=reduction(None),
                lo=round(quantile(pct, 0.025), 3),
                hi=round(quantile(pct, 0.975), 3),
                **{"omit_" + str(t): reduction(t) for t in TASKS},
            )
        )
    save("comparisons", rows)


def inspect_trajectories(hold, calls):
    keys = "task seed model arm"
    cmd = group(load("commands"), keys)
    track = group(load("tracking"), keys)
    decisions = group([r for r in calls if r["split"] == "holdout"], keys)
    lift_checks = []
    for z in (20, 30, 40):
        for a in ARMS:
            indices = []
            for key, seq in cmd.items():
                if key[-1] == a:
                    reached = [
                        v["call"] for v in seq if v["closed"] and v["bowl_dz_mm"] >= z
                    ]
                    if reached:
                        indices.append(min(reached))
            lift_checks.append(
                dict(
                    threshold_mm=z,
                    arm=a,
                    reached=len(indices),
                    calls_for_reached=sum(indices),
                )
            )
    save("threshold", lift_checks)
    assert len(track) == len(cmd) == len(decisions) == len(hold) == 54
    results = []
    for e in hold:
        index = (e["task"], e["seed"], e["model"], e["arm"])
        commands, poses = cmd[index], track[index]
        assert len(commands) == len(poses) == e["waypoints"]
        assert [r["j"] for r in commands] == list(range(1, len(commands) + 1))
        assert Counter(r["call"] for r in commands) == {
            r["call"]: r["executed"] for r in decisions[index]
        }
        closed, close_calls, lift = False, [], None
        for r, v in zip(commands, poses):
            assert (r["j"], r["call"], r["k"]) == (v["j"], v["call"], v["k"])
            assert (
                abs(
                    dist(
                        [v["target_" + a] for a in "xyz"],
                        [v["actual_" + a] for a in "xyz"],
                    )
                    - v["err"]
                )
                < 0.001
            )
            if r["closed"] and not closed:
                close_calls.append(r["call"])
            closed = r["closed"]
            if closed and lift is None and r["bowl_dz_mm"] >= 30:
                lift = r["call"]
        assert lift is not None and close_calls and commands[-1]["stable_steps"] >= 10
        pre = sum(v["call"] <= lift for v in poses)
        success_first = len(close_calls) == 1 or lift < close_calls[1]
        results.append(
            dict(
                task=e["task"],
                seed=e["seed"],
                model=e["model"],
                arm=e["arm"],
                calls=e["calls"],
                targets=e["waypoints"],
                close=close_calls[0],
                through_lift=lift,
                later=e["calls"] - lift,
                targets_through=pre,
                targets_later=len(commands) - pre,
                first=int(success_first),
                extra_closes=len(close_calls) - 1,
                tracking_over20=sum(v["err"] > 20 for v in poses),
                target_mm=round(total(poses, "length"), 3),
                seconds=round(e["wall_seconds"], 3),
            )
        )
    save("pairs", sorted(results, key=lambda e: tuple(e[k] for k in keys.split())))
    rows = []
    for field in (None, "task", "model"):
        for (a, *label), block in sorted(
            group(results, "arm" + (" " + field if field else "")).items()
        ):
            rows.append(
                dict(
                    sample=label[0] if label else "all",
                    arm=a,
                    **{
                        key: round(total(block, key), 3) for key in list(block[0])[4:-1]
                    },
                )
            )
    save("phases", rows)
    for (t,), block in sorted(group(load("starts"), "task").items()):
        bowls = [[r["bowl_" + k] for k in "xyz"] for r in block]
        separation = [
            dist([r["bowl_" + k] for k in "xy"], [r["plate_" + k] for k in "xy"])
            for r in block
        ]
        print(
            "Layout",
            t,
            "max shift and horizontal separations (mm)",
            round(max(dist(a, b) for a, b in combinations(bowls, 2)), 2),
            [round(v, 2) for v in separation],
        )
    rows = []
    for (a, model), block in sorted(group(load("tracking"), "arm model").items()):
        x = [r["err"] for r in block]
        rows.append(
            dict(
                arm=a,
                model=model,
                n=len(x),
                mean=round(mean(x), 3),
                median=round(median(x), 3),
                p95=round(quantile(x, 0.95), 3),
                peak=round(max(x), 3),
                gt20=sum(v > 20 for v in x),
            )
        )
    save("tracking", rows)
    cabinet = load("cabinet")
    for e in cabinet:
        poses = track[6, e["seed"], e["model"], "B"]
        first = next(v for v in poses if v["err"] > 50)
        assert first["j"] == e["step"] and abs(first["err"] - e["original"]) < 0.01
    print(
        "Selected cabinet replay means (mm)",
        {
            key: round(mean(r[key] for r in cabinet), 2)
            for key in ["original", "plus_1s", "no_cabinet_collision_plus_1s"]
        },
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the audit checks are enabled.")
    episodes, calls = validate()
    hold = tables(episodes, calls)
    paired_analysis(hold)
    inspect_trajectories(hold, calls)
    from followup import evaluate

    evaluate(episodes, calls)
    print("Validated", len(episodes), "episodes,", len(calls), "decisions.")
    print(
        "Matched subset:",
        len(hold),
        "episodes,",
        total(hold, "calls"),
        "decisions,",
        total(hold, "waypoints"),
        "executed waypoints.",
    )
    for r in csv.DictReader((OUT / "comparisons.csv").open()):
        print(r["change"], r["saved"], "calls saved,", r["pct"], "%")
    print("Recomputed tables in results/.")


if __name__ == "__main__":
    main()
