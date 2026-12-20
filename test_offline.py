"""Small regression suite for the public numerical archive."""

from collections import Counter
import json
import unittest
from math import hypot
from analyze import BASE, load, validate, group, total


class OfflineData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes, cls.calls = validate()

    def test_requested_stream(self):
        keys = "split task seed model arm"
        logs = group(self.calls, keys)
        with (BASE / "data/decisions.jsonl").open() as f:
            for row in map(json.loads, f):
                match = logs.pop(tuple(row[k] for k in keys.split()))
                self.assertEqual(len(match), len(row["decisions"]))
                for r, cmd in zip(match, row["decisions"]):
                    self.assertEqual(
                        (r["action"], r["requested"]), (cmd["name"], len(cmd["moves"]))
                    )
        self.assertEqual(len(logs), 0)

    def test_cutoff_cost(self):
        from followup import cutoff_cost

        checks = cutoff_cost(self.episodes)
        for arm, expected in [
            ("D", (7, 11, 11, 144, 112, 147)),
            ("E", (9, 10, 11, 110, 101, 136)),
        ]:
            trace = [row for row in checks if row["arm"] == arm]
            last = trace[-1]
            self.assertEqual(
                tuple(trace[b - 1]["solved"] for b in (10, 15, 35))
                + (last["observed_calls"], last["solved_cost"], last["capped_cost"]),
                expected,
            )
            area = 0
            remaining = 12
            for r in trace:
                area += remaining
                self.assertEqual(area, r["capped_cost"])
                remaining = r["n"] - r["solved"]

    def test_primary(self):
        rows = [r for r in self.episodes if r["split"] == "holdout"]
        self.assertEqual(
            (len(rows), total(rows, "calls"), total(rows, "waypoints")), (54, 600, 695)
        )
        self.assertEqual(len({r["initial_state_sha"] for r in rows}), 9)
        for arm, truth in zip(
            "BDE", [(267, 267, 0, 5), (181, 234, 53, 12), (152, 194, 42, 16)]
        ):
            es = [r for r in rows if r["arm"] == arm]
            self.assertEqual(
                tuple(total(es, k) for k in ("calls", "waypoints", "G"))
                + (sum(r["calls"] <= 10 for r in es),),
                truth,
            )
            self.assertEqual(total(es, "success"), 18)

    def test_negative_results(self):
        failed = Counter(e["split"] for e in self.episodes if not e["success"])
        self.assertEqual(failed["development"], 3)
        self.assertEqual(failed["goal_probe"], 7)
        self.assertGreaterEqual(failed["single_depth"], 1)
        adverse = [
            e
            for e in self.episodes
            if e["task"] == 8
            and e["seed"] == 26
            and e["model"] == "sol"
            and e["arm"] == "C"
        ]
        self.assertEqual(
            [(r["success"], r["calls"], r["stop"]) for r in adverse], [(0, 10, "done")]
        )

    def test_grid_and_repetitions(self):
        primary = [
            e for e in self.episodes if e["split"] in ("holdout", "single_depth")
        ]
        self.assertEqual(len(primary), 72)
        for block in group(primary, "task seed model").values():
            self.assertEqual(sorted(r["arm"] for r in block), list("BCDE"))
        repeat = [e for e in self.episodes if e["seed"] == 26 and e["arm"] in "DE"]
        self.assertEqual(len(repeat), 36)
        for block in group(repeat, "task model arm").values():
            self.assertEqual(
                sorted(r["split"] for r in block), ["holdout", "repeat2", "repeat3"]
            )
        self.assertEqual(len(self.episodes), 145)

    def test_added_commands(self):
        ks = "split task seed model arm"
        poses = group(load("followup_poses"), ks)
        with (BASE / "data/decisions.jsonl").open() as file:
            for row in map(json.loads, file):
                if row["split"] not in ("repeat2", "repeat3", "single_depth"):
                    continue
                key = tuple(row[k] for k in ks.split())
                for v in poses.pop(key, []):
                    target = row["decisions"][v["call"] - 1]["moves"][v["k"] - 1]
                    for axis in "xyz":
                        if axis in target:
                            self.assertAlmostEqual(
                                v["target_" + axis], 1000 * target[axis], places=5
                            )
        self.assertFalse(poses)

    def test_endpoint_diagnostics(self):
        endpoints = load("placement")
        key = "split task seed model arm"
        grid = group(
            [
                e
                for e in self.episodes
                if e["split"] not in ("development", "goal_probe")
            ],
            key,
        )
        self.assertEqual(len(endpoints), 96)
        for r in endpoints:
            k = tuple(r[f] for f in key.split())
            (e,) = grid.pop(k)
            self.assertEqual(e["success"], int(r["max_streak"] >= 10))
            self.assertAlmostEqual(
                r["final_xy_mm"],
                hypot(
                    r["final_bowl_x_mm"] - r["final_plate_x_mm"],
                    r["final_bowl_y_mm"] - r["final_plate_y_mm"],
                ),
                places=4,
            )
        self.assertFalse(grid)
        self.assertEqual(
            [
                round(r["final_xy_mm"], 1)
                for r in sorted(endpoints, key=lambda x: x["seed"])
                if r["arm"] == "C"
                and r["model"] == "sol"
                and r["task"] == 8
                and r["seed"] in (26, 28)
            ],
            [43.8, 66.4],
        )

    def test_accounting_boundary(self):
        extra = [
            r
            for r in self.episodes
            if r["split"] in ("repeat2", "repeat3")
            or (r["split"] == "single_depth" and r["seed"] != 26)
        ]
        self.assertEqual(len(extra), 36)
        rows = {r["scope"]: r for r in load("followup_usage")}
        self.assertEqual(rows["complete"]["received"], total(extra, "calls"))
        self.assertEqual(rows["complete"]["known_tokens"], total(extra, "total_tokens"))
        self.assertGreaterEqual(
            rows["interrupted"]["sent"], rows["interrupted"]["received"]
        )

    def test_executed_commands(self):
        command = {
            (r["task"], r["seed"], r["model"], r["arm"], r["call"], r["k"]): r
            for r in load("commands")
        }
        with (BASE / "data/decisions.jsonl").open() as file:
            for r in map(json.loads, file):
                if r["split"] != "holdout":
                    continue
                for i, decision in enumerate(r["decisions"], 1):
                    for k, pt in enumerate(decision["moves"], 1):
                        key = (r["task"], r["seed"], r["model"], r["arm"], i, k)
                        if key in command:
                            actual = command.pop(key)
                            for field, value in pt.items():
                                self.assertEqual(actual[field], value)
        self.assertFalse(command)


if __name__ == "__main__":
    unittest.main()
