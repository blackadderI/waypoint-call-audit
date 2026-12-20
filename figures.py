"""Create the manuscript's vector figures with ReportLab. No simulator required."""

import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from analyze import BASE, ARMS, TASKS, load

OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, LIGHT = "#142937", "#435c6b", "#d7e0e5"
COL = dict(B="#405679", D="#B9571D", E="#00796D")

FONT, BOLD = "Vera", "VeraBd"
for name in (FONT, BOLD):
    pdfmetrics.registerFont(
        TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / (name + ".ttf")))
    )


def page(name, w, h):
    c = canvas.Canvas(
        str(OUT / (name + ".pdf")), pagesize=(w, h), invariant=1, initialFontName=FONT
    )
    c.setTitle(name.title())
    c.setAuthor("Xiangyi Wang")
    return c


def text(c, x, y, s, size=8, color=INK, bold=False, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(BOLD if bold else FONT, size)
    {"left": c.drawString, "middle": c.drawCentredString, "right": c.drawRightString}[
        align
    ](x, y, str(s))


def line(c, x, y, xx, yy, color=LIGHT, width=0.5):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, y, xx, yy)


def rect(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, stroke=0, fill=1)


def layouts(episodes):
    c = page("layouts", 500, 272)
    counts = {
        (e["task"], e["seed"], e["model"], e["arm"]): e["calls"] for e in episodes
    }
    for panel, (t, label) in enumerate(
        zip(TASKS, ("Table center", "Beside the cookie box", "Beside the plate"))
    ):
        left = 171 * panel
        text(c, left, 262, label, 9.8, INK, True)
        text(c, left + 157, 262, "ID " + str(t), 8, MUTED, False, "right")
        c.drawImage(
            ImageReader(str(BASE / "data" / f"scene{t}.png")), left, 99, 157, 157
        )
        text(c, left + 1, 87.5, "Model / seed", 7.6, MUTED)
        for j, a in enumerate(ARMS):
            x = left + 48 + 38 * j
            text(c, x + 16, 87.5, a, 8.6, COL[a], True, "middle")
        line(c, left, 84.5, left + 157, 84.5, INK, 0.6)
        for i, (m, s) in enumerate(
            [(m, s) for m in ("sol", "astra") for s in (26, 27, 28)]
        ):
            y = 73.5 - i * 11.5
            if i == 3:
                line(c, left, y + 9.5, left + 157, y + 9.5)
            if i % 3 == 0:
                text(c, left + 1, y, m.title(), 8, INK, True)
            text(c, left + 42, y, s, 8, MUTED, False, "right")
            for j, a in enumerate(ARMS):
                x = left + 48 + 38 * j
                n = counts[t, s, m, a]
                rect(c, x, y + 0.1, 20 * n / 30, 5.7, COL[a])
                text(c, x + 32, y, n, 8.2, INK, False, "right")
        line(c, left, 12, left + 157, 12, INK, 0.6)
        text(c, left + 1, 2, "Total calls", 8, INK, True)
        for j, a in enumerate(ARMS):
            text(
                c,
                left + 80 + 38 * j,
                2,
                sum(v for k, v in counts.items() if k[0] == t and k[-1] == a),
                8.6,
                COL[a],
                True,
                "right",
            )
    c.save()


def completion(episodes):
    c = page("completion", 240, 148)

    def X(n):
        return 17 + n * 6.09

    def Y(s):
        return 22 + s * 5.35

    text(c, 0, 139, "Stable placements  /  18", 8.4, INK, True)
    for j, a in enumerate(ARMS):
        x = 145 + 31 * j
        c.setDash({"E": [], "D": [4, 1.5], "B": [1.7, 1.2]}[a])
        line(c, x, 141.5, x + 11, 141.5, COL[a], 1.8)
        c.setDash()
        text(c, x + 14, 138.8, a, 8.6, COL[a], True)
    for n in (0, 3, 6, 9, 12, 15, 18):
        line(c, X(0), Y(n), X(35), Y(n))
        text(c, 12, Y(n) - 2.7, n, 7.5, MUTED, False, "right")
    for b in range(0, 36, 5):
        text(c, X(b), 10, b, 7.6, MUTED, False, "middle")
    text(c, 125, 0.8, "Decision cutoff", 8, INK, True, "middle")
    c.setDash(2, 2)
    line(c, X(10), Y(0), X(10), Y(18) + 10, MUTED, 0.7)
    c.setDash()
    text(c, X(10), Y(18) + 6, "10 calls", 7.8, INK, True, "middle")
    for a, pattern in zip("EDB", ([], [4, 1.5], [1.7, 1.2])):
        runs = [e for e in episodes if e["arm"] == a]
        p = c.beginPath()
        last = 0
        p.moveTo(X(0), Y(0))
        for n in range(1, 36):
            pct = sum(e["calls"] <= n and e["success"] for e in runs)
            if pct != last:
                p.lineTo(X(n), Y(last))
                p.lineTo(X(n), Y(pct))
            if n == 10:
                c.setFillColor(HexColor(COL[a]))
                c.circle(X(n), Y(pct), 2.25, stroke=0, fill=1)
                text(c, X(n) - 5, Y(pct) + 1.5, pct, 8.0, COL[a], True, "right")
            last = pct
        p.lineTo(X(35), Y(last))
        c.setDash(pattern)
        c.setStrokeColor(HexColor(COL[a]))
        c.setLineWidth(1.55)
        c.drawPath(p)
        c.setDash()
    c.save()


def timeline():
    c = page("timeline", 500, 143)

    def selected(v):
        return v["task"] == 6 and v["seed"] == 26 and v["model"] == "astra"

    cmds = [v for v in load("commands") if selected(v)]
    errors = {(v["arm"], v["j"]): v["err"] for v in load("tracking") if selected(v)}

    def X(n):
        return 22 + (n - 1) * 14.7

    text(c, 0, 134, "Astra   /   Cookie box   /   Seed 26", 9.2, INK, True)
    for j, (k, label) in enumerate(
        [
            ("#8EA2BB", "Approach"),
            ("#CB762B", "Closed"),
            ("#008072", "Lifted"),
            ("#344359", "Release"),
        ]
    ):
        u = 187 + 62 * j
        rect(c, u, 134, 7, 6, k)
        text(c, u + 10, 134, label, 7.8, INK)
    text(c, 435, 134, ">20 mm error", 7.8, "#AD2336", True)
    for j, arm in enumerate(ARMS):
        y = 97 - 35 * j
        subset = [v for v in cmds if v["arm"] == arm]
        lift = min(r["call"] for r in subset if r["closed"] and r["bowl_dz_mm"] >= 30)
        n = max(r["call"] for r in subset)
        text(c, 1, y + 3, arm, 10, INK, True)
        for i in range(1, n + 1):
            batch = [r for r in subset if r["call"] == i]
            width = 12.5 / len(batch)
            for r in batch:
                u = X(i) + (r["k"] - 1) * width
                k = (
                    ("#008072" if i >= lift else "#CB762B")
                    if r["closed"]
                    else ("#344359" if i >= lift else "#8EA2BB")
                )
                rect(c, u, y, width - 0.6, 12, k)
                if errors[arm, r["j"]] > 20:
                    rect(c, u, y - 3, width - 0.6, 1.7, "#AD2336")
        text(
            c,
            X(lift) + 6,
            y + 15.5,
            "Lift " + str(lift),
            7.5,
            "#00645B",
            True,
            "middle",
        )
        text(c, X(n) + 15, y + 3.5, f"{n} calls", 7.7, INK, True)
    for i in [1, 5, 10, 15, 20, 25, 30]:
        text(c, X(i) + 6, 11, i, 7.5, MUTED, False, "middle")
    line(c, 22, 21, X(30) + 13, 21, MUTED, 0.5)
    text(c, 240, 1, "Decision index", 8, INK, True, "middle")
    c.save()


if __name__ == "__main__":
    es = [e for e in load("episodes") if e["split"] == "holdout"]
    layouts(es)
    completion(es)
    timeline()


def replication():
    """Three trials within each model and layout. Each panel shares a call axis."""
    import csv
    from analyze import OUT as results

    with (results / "repeat_cells.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    data = {(int(r["task"]), r["model"], r["arm"]): r for r in rows}
    assert len(data) == 12
    lo = 0
    hi = max(int(r[f"r{rep}"]) for rep in range(1, 4) for r in rows)
    step = 5 if hi > 20 else 4 if hi > 15 else 3
    hi = step * ((hi + step - 1) // step)
    c = page("replication", 500, 166)
    text(c, 0, 156, "Calls by trial on seed 26", 9.5, INK, True)
    for j, s in enumerate(["D   RGB batch", "E   Depth batch"]):
        x = 172 + 88 * j
        a = s[0]
        col = COL[a]
        c.setFillColor(HexColor(col))
        if a == "D":
            c.circle(x, 159, 2.6, stroke=0, fill=1)
        else:
            rect(c, x - 2.6, 156.4, 5.2, 5.2, col)
        text(c, x + 6.5, 156.2, s, 7.8, col, True)
    text(
        c,
        355,
        156.2,
        "Cross = failed trial"
        if any(r["success"] != "3" for r in rows)
        else "All trials reached stable placement",
        7.4,
        MUTED,
    )
    for panel, (t, title) in enumerate(
        zip(TASKS, ["Table center", "Cookie box", "Plate"])
    ):
        x0 = panel * 170
        text(c, x0, 136, title, 9, INK, True)

        def axis(value):
            return x0 + 36 + (value - lo) / (hi - lo) * 116

        for tick in range(0, hi + 1, step):
            line(c, axis(tick), 15, axis(tick), 128, LIGHT, 0.5)
            text(c, axis(tick), 4, tick, 7.2, MUTED, False, "middle")
        for j, m in enumerate(("sol", "astra")):
            if j:
                line(c, x0, 71, x0 + 158, 71, LIGHT, 0.55)
            for i in (1, 2, 3):
                y = 121 - 16 * (i - 1) - 58 * j
                if i == 2:
                    text(c, x0, y - 2.6, m.title(), 7.5, INK, True)
                text(c, x0 + 30, y - 2.6, i, 7.3, MUTED, False, "right")
                d, e = (int(data[t, m, a][f"r{i}"]) for a in "DE")
                x1, x2 = axis(d), axis(e)
                y1, y2 = y + 2.35, y - 2.35
                if d != e:
                    line(c, x1, y1, x2, y2, "#8596a3", 1.0)
                for a, x, yy in [("D", x1, y1), ("E", x2, y2)]:
                    ok = int(data[t, m, a][f"s{i}"])
                    col = COL[a]
                    if not ok:
                        line(c, x - 2.6, yy - 2.6, x + 2.6, yy + 2.6, col, 1.6)
                        line(c, x - 2.6, yy + 2.6, x + 2.6, yy - 2.6, col, 1.6)
                    elif a == "D":
                        c.setFillColor(HexColor(col))
                        c.circle(x, yy, 2.35, fill=1, stroke=0)
                    else:
                        rect(c, x - 2.15, yy - 2.15, 4.3, 4.3, col)
        line(c, axis(lo), 15, axis(hi), 15, MUTED, 0.5)
    c.save()


if __name__ == "__main__":
    replication()
