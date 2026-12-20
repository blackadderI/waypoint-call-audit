"""Render the supplemental result rows as LaTeX from recomputed CSVs."""

import csv
from analyze import BASE, OUT, ARMS, group, load

folder = BASE / "tables"
folder.mkdir(exist_ok=True)


def rows(name):
    with (OUT / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def emit(name, lines):
    (folder / (name + ".tex")).write_text("\n".join(lines) + "\n")


def line(items):
    return " & ".join(map(str, items)) + r" \\"


table = []
sections = [
    ("development", "Spatial development", 23),
    ("holdout", "Spatial main", r"26--28"),
    ("single_depth", "Spatial depth", r"26--28"),
    ("repeat2", "Spatial repeat 2", 26),
    ("repeat3", "Spatial repeat 3", 26),
    ("goal_probe", "Goal probe", 29),
]
for split, label, seed in sections:
    if table:
        table.append(r"\midrule")
    for j, r in enumerate(row for row in rows("summary") if row["sample"] == split):
        s = r["success"] + "/" + r["n"]
        ratio = f"{float(r['per_success']):.2f}" if r["per_success"] else "--"
        table.append(
            line(
                [
                    label if j == 0 else "",
                    seed if j == 0 else "",
                    r["arm"],
                    s,
                    r["by_10"],
                    r["calls"],
                    ratio,
                    r["waypoints"],
                    r["G"],
                    r["Z"],
                    f"{float(r['wall_s']):.1f}",
                    f"{float(r['sim_s']):.1f}",
                    f"{int(r['tokens']):,}",
                ]
            )
        )
emit("summary", table)
table = []
for j, ((t, s, m), v) in enumerate(
    sorted(group(rows("pairs"), "task seed model").items())
):
    if j in (6, 12):
        table.append(r"\midrule")
    by_arm = {r["arm"]: r for r in v}

    def joined(key):
        return " / ".join(by_arm[a][key] for a in ARMS)

    seconds = " / ".join(f"{float(by_arm[a]['seconds']):.1f}" for a in ARMS)
    table.append(
        line(
            [
                t,
                s,
                m.title(),
                joined("calls"),
                joined("targets"),
                joined("through_lift"),
                joined("tracking_over20"),
                seconds,
            ]
        )
    )
emit("pairs", table)
table = []
for r in rows("tracking"):
    table.append(
        line(
            [r["arm"], r["model"].title(), r["n"]]
            + [f"{float(r[k]):.2f}" for k in ("mean", "median", "p95", "peak")]
            + [r["gt20"]]
        )
    )
emit("errors", table)
table = []
for (t, m), block in sorted(
    group(
        [r for r in load("episodes") if r["split"] == "development"], "task model"
    ).items()
):
    by_arm = {r["arm"]: r for r in block}
    table.append(
        line(
            [t, m.title()]
            + [
                str(by_arm[a]["calls"]) + ("" if by_arm[a]["success"] else r"$^\ast$")
                for a in "BCDEGH"
            ]
        )
    )
emit("dev", table)

table = []
probe = [r for r in load("episodes") if r["split"] == "goal_probe"]
for task, name in [(0, "Drawer"), (7, "Stove"), (5, "Plate")]:
    for model in ("astra", "sol"):
        by_arm = {
            r["arm"]: r for r in probe if r["model"] == model and r["task"] == task
        }

        def cell(a):
            if a not in by_arm:
                return "--"
            r = by_arm[a]
            return f"{r['calls']}/{r['waypoints']}" + (
                "" if r["success"] else r"$^\ast$"
            )

        table.append(
            line(
                [name if model == "astra" else "", model.title()]
                + [cell(a) for a in ARMS]
            )
        )
emit("goals", table)

table = []
cabinet = load("cabinet")
fields = ["original", "plus_1s", "no_cabinet_collision_plus_1s"]
for r in cabinet:
    table.append(
        line(
            [r["model"].title(), r["seed"], r["step"]] + [f"{r[k]:.2f}" for k in fields]
        )
    )
table.append(r"\midrule")
table.append(
    line(
        ["Mean", "", ""]
        + [f"{sum(r[k] for r in cabinet) / len(cabinet):.2f}" for k in fields]
    )
)
emit("cabinet", table)

res = rows("resources")
table = []
for label, key in [
    ("Input", "inputTokens"),
    ("Cached", "cachedInputTokens"),
    ("Uncached", "uncached"),
    ("Output", "outputTokens"),
    ("Reasoning", "reasoningOutputTokens"),
]:

    def num(row):
        if key == "uncached":
            return int(row["inputTokens"]) - int(row["cachedInputTokens"])
        return int(row[key])

    table.append(line([label] + [f"{num(r):,}" for r in res]))
emit("usage", table)

table = []
for r in rows("repeat_cells"):
    marks = [
        r["r" + str(j)] + (r"$^\ast$" if r["s" + str(j)] == "0" else "")
        for j in (1, 2, 3)
    ]
    table.append(
        line(
            [
                r["task"],
                r["model"].title(),
                r["arm"],
                *marks,
                r["success"] + "/3",
                f"{float(r['mean']):.2f}",
                f"{float(r['sample_sd']):.2f}",
            ]
        )
    )
emit("repeat", table)
table = []
single = [r for r in rows("followup_episodes") if r["arm"] == "C"]
for j, r in enumerate(sorted(single, key=lambda r: (r["task"], r["seed"], r["model"]))):
    if j in (6, 12):
        table.append(r"\midrule")
    table.append(
        line(
            [
                r["task"],
                r["seed"],
                r["model"].title(),
                r["calls"] + (r"$^\ast$" if r["success"] == "0" else ""),
                r["targets"],
                r["first_close"] or "--",
                r["lift"] or "--",
                r["extra_closes"],
                r["over20"],
                f"{float(r['wait_s']):.1f}",
                f"{float(r['wall_s']):.1f}",
                f"{int(r['tokens']):,}",
            ]
        )
    )
emit("single", table)
table = []
for r in rows("followup_summary"):
    if r["sample"] != "grid":
        continue
    table.append(
        line(
            [
                r["arm"],
                r["success"] + "/18",
                r["by_10"],
                r["calls"],
                f"{float(r['per_success']):.2f}" if r["per_success"] else "--",
                r["waypoints"],
            ]
        )
    )
emit("grid", table)
table = []
for r in rows("followup_summary"):
    if r["sample"] not in ("r1", "r2", "r3", "repeat_all", "repeat_new"):
        continue
    if r["sample"] in ("r1", "repeat_new") and r["arm"] == "D":
        table.append(r"\midrule")
    label = {
        "repeat_all": "All three",
        "repeat_new": "New only",
        "r1": "1",
        "r2": "2",
        "r3": "3",
    }[r["sample"]]
    table.append(
        line(
            [
                label,
                r["arm"],
                r["success"] + "/" + r["n"],
                r["calls"],
                f"{float(r['per_success']):.2f}" if r["per_success"] else "--",
                r["by_10"],
            ]
        )
    )
emit("rep_summary", table)

table = []
phase_rows = rows("repeat_phases")
for block, label in (("all", "All"), ("joint", "Solved")):
    if table:
        table.append(r"\midrule")
    for phase, desc in (("through_lift", "Through lift"), ("after_lift", "After lift")):
        pair = {
            r["arm"]: r
            for r in phase_rows
            if r["sample"] == block and r["phase"] == phase
        }
        table.append(
            line(
                [label if phase == "through_lift" else "", desc]
                + [pair["D"][k] + " / " + pair["E"][k] for k in ("calls", "W", "G")]
            )
        )
emit("repeat_phases", table)
