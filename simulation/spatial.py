import json


def enrich(w, g, arm):
    cal = g["cal"]
    assert all((len(r) == 3 if arm == "B" else len(r) in (4, 8)) for r in g["rows"])
    w["frames"][0] = g["marked"]
    text = ""
    if w["i"] == 1:
        text += "Fixed agentview camera calibration: at constant height near the table center, positive world X projects down in the first image, and positive world Y projects left. This mapping does not describe the wrist image. Pixels u right, v down from top left. World point in meters = cam + axial_depth * R @ [(127.5-u)/f,(127.5-v)/f,-1]. "
        text += json.dumps(
            dict(
                cam=[round(k, 5) for k in cal["cam"]],
                R=[[round(k, 5) for k in r] for r in cal["R"]],
                f=round(cal["f"], 5),
            )
        )
        text += " Cyan marks in the first image are automatic unlabeled RGB features, possibly on any object, robot or background. Letters are reassigned every frame. "
        if arm == "C":
            text += "Depth is a local 3x3 median. Confidence indicates surface consistency only. The measured surface can differ from the object center or a usable grasp point. "
    text += (
        "Current image [letter,u,v"
        + (
            ",axial_depth_m,world_x_m,world_y_m,world_z_m,confidence"
            if arm == "C"
            else ""
        )
        + "] "
        + json.dumps(g["rows"], separators=(",", ":"))
    )
    w["prompt"] += "\n" + text
    return w
