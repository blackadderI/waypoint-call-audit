"""Pass a single stored action stream to the optional LIBERO worker. No model requests."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import subprocess
import sys
from prompt import compose

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data"


def get_records(args):
    def match(row):
        replicate = {"repeat2": 2, "repeat3": 3}.get(row["split"], 1)
        return replicate == args.repeat and (
            int(row["task"]),
            int(row["seed"]),
            row["model"],
            row["arm"],
        ) == (
            args.task,
            args.seed,
            args.model,
            args.arm,
        )

    with (DATA / "decisions.jsonl").open() as file:
        (trace,) = [r for r in map(json.loads, file) if match(r)]
    with (DATA / "episodes.csv").open() as file:
        (episode,) = [r for r in csv.DictReader(file) if match(r)]
    return trace, episode


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", choices=("sol", "astra"), required=True)
    parser.add_argument("--repeat", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--arm", choices=list("BCDEGH"), required=True)
    parser.add_argument("--output", type=Path, default=Path("replays"))
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Requires the original simulator dependencies",
    )
    args = parser.parse_args()
    trace, episode = get_records(args)
    if not args.simulate:
        for i, decision in enumerate(trace["decisions"], 1):
            print(i, json.dumps(decision))
        print(
            "Recorded outcome",
            episode["stop"],
            "with",
            episode["waypoints"],
            "executed waypoints.",
        )
        return
    suite = "libero_goal" if trace["split"] == "goal_probe" else "libero_spatial"
    dest = (
        args.output.resolve()
        / f"t{args.task}-s{args.seed}-{args.model}-r{args.repeat}-{args.arm}"
    )
    if dest.exists():
        raise FileExistsError(dest)
    command = [
        sys.executable,
        "-u",
        str(BASE / "control.py"),
        str(dest),
        str(args.task),
        str(args.seed),
        "replay-" + args.model,
        suite,
    ]
    with subprocess.Popen(
        command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        try:
            for line in worker.stdout:
                if not line.startswith("WIRE"):
                    continue
                event = json.loads(line[4:])
                if "reason" in event:
                    assert event["success"] == bool(int(episode["success"]))
                    assert event["calls"] == int(episode["calls"])
                    assert len(event["evals"]) == int(episode["waypoints"])
                    print(
                        "Matched final decision count, waypoint count and outcome.",
                        dest,
                    )
                    return
                assert event["init"]["sha"] == episode["initial_state_sha"], (
                    "Simulator start mismatch"
                )
                if event["init"]["rgb"] != episode["initial_rgb_sha"]:
                    print(
                        "Warning: initial image hash differs. Check renderer versions.",
                        file=sys.stderr,
                    )
                i = event["i"]
                _, cap = compose(event, args.arm, dest)
                decision = trace["decisions"][i - 1]
                assert len(decision["moves"]) <= cap
                print(
                    json.dumps(dict(**decision, note="stored decision")),
                    file=worker.stdin,
                    flush=True,
                )
            raise RuntimeError("Simulator ended without a summary. See sim.log.")
        finally:
            worker.stdin.close()


if __name__ == "__main__":
    main()
