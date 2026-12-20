import cv2 as cv
import numpy as np

cv.setNumThreads(1)


def proposals(rgb):
    gray = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), (5, 5), 1)
    cs, _ = cv.findContours(cv.Canny(gray, 24, 55), cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
    items = []
    for c in cs:
        if len(c) < 36:
            continue
        (x, y), (a, b), angle = cv.fitEllipse(c)
        if 12 < a <= b < 82 and a / b > 0.46 and cv.contourArea(c) > 0.54 * a * b:
            items.append((0, x, y))
    circles = cv.HoughCircles(
        gray, cv.HOUGH_GRADIENT, 1, 20, param1=55, param2=15, minRadius=10, maxRadius=30
    )
    if circles is not None:
        for x, y, r in circles[0]:
            items.append((1, x, y))
    pts = []
    for _, x, y in sorted(items, key=lambda r: r[0]):
        u, v = round(float(x)), round(float(y))
        if (
            4 <= u < 250
            and 9 <= v < 252
            and all((u - i) ** 2 + (v - j) ** 2 >= 18**2 for i, j in pts)
        ):
            pts.append((u, v))
        if len(pts) >= 14:
            break
    return sorted(pts, key=lambda p: (p[1], p[0]))


def locate(rgb, cal, depth):
    out = rgb.copy()
    rows = []
    for j, (u, v) in enumerate(proposals(rgb)):
        name = chr(65 + j)
        for color, th in [((0, 0, 0), 3), ((0, 255, 255), 1)]:
            cv.circle(out, (u, v), 2, color, th)
            cv.putText(
                out,
                name,
                (min(246, u + 3), v - 3),
                cv.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                th,
                cv.LINE_AA,
            )
        row = [name, u, v]
        if depth is not None:
            ds = depth[v - 1 : v + 2, u - 1 : u + 2].ravel()
            ds = ds[np.isfinite(ds) & (ds > 0) & (ds < cal["far"] * 0.995)]
            if len(ds) >= 7 and np.ptp(ds) < 0.035:
                z = float(np.median(ds))
                ray = np.array([(127.5 - u) / cal["f"], (127.5 - v) / cal["f"], -1])
                xyz = np.array(cal["cam"]) + np.array(cal["R"]) @ ray * z
                row += [
                    round(z, 4),
                    *xyz.round(4).tolist(),
                    "high" if np.ptp(ds) < 0.012 else "medium",
                ]
            else:
                row += ["missing"]
        rows.append(row)
    return out, rows
