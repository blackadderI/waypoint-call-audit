import hashlib
import math
import json
import sys
import os
import time
import subprocess
import io
import base64
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from inspect_robots_agent._tools import build_toolset
from inspect_robots_agent._llm import ToolCall
from inspect_robots_agent.policy import _SYSTEM_TEMPLATE
from inspect_robots_libero.embodiment import LiberoEmbodiment, BASE_DOCS

e = LiberoEmbodiment()
tools = build_toolset(e.info.action_space, e.info.observation_space, control_hz=20)
suite = sys.argv[5]
assert suite in ("libero_spatial", "libero_goal")
budget = 35 if suite == "libero_spatial" else 10
prompt = (
    _SYSTEM_TEMPLATE.format(name=suite, budget=budget)
    + "\nEmbodiment notes: "
    + BASE_DOCS
)
script = Path(__file__).resolve().parent
root = Path(sys.argv[1])
assert root.name[-1] in "BCDEGH"
root.mkdir(parents=True, exist_ok=False)
for name in ["geometry.py", "sim.py", "control.py"]:
    shutil.copy(script / name, root)


def log(obj):
    with (root / "calls.jsonl").open("a") as f:
        print(json.dumps(obj), file=f)


def emit(obj):
    print("WIRE" + json.dumps(obj), flush=True)


p = subprocess.Popen(
    [
        os.getenv("LIBERO_PYTHON", sys.executable),
        "-u",
        str(script / "sim.py"),
        str(root),
        sys.argv[2],
        sys.argv[3],
        suite,
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=(root / "sim.log").open("w"),
    text=True,
    env=os.environ.copy(),
)


def read():
    d = json.loads(p.stdout.readline())
    frames = d.pop("images")
    e.instruction = d["task"]
    obs = e._observation(
        dict(
            **d,
            images={
                k: np.asarray(Image.open(io.BytesIO(base64.b64decode(s))))
                for k, s in zip(["agentview_image", "robot0_eye_in_hand_image"], frames)
            },
        )
    )
    return d, frames, obs


def send(obj):
    print(json.dumps(obj), file=p.stdin, flush=True)


def save(i, frames):
    for n, s in zip(["main", "wrist"], frames):
        (root / f"{i:02}_{n}.png").write_bytes(base64.b64decode(s))


arm = root.name[-1]
cap = 1 if arm in "BC" else 3


def lines(n):
    path = root / n
    return (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )


def grip(d):
    return abs(d["gripper_qpos"][0] - d["gripper_qpos"][1])


def guard(d, goal, prior):
    if arm != "G":
        return ""
    if math.dist(d["eef_state"][:3], goal[:3]) > 0.012:
        return "tracking"
    if goal[-1] < 0.5 and prior["eef_state"][-1] > 0.5:
        return "released"
    if goal[-1] > 0.5:
        if prior["eef_state"][-1] > 0.5 and abs(grip(d) - grip(prior)) > 0.006:
            return "grip_change"
        if goal[2] - prior["eef_state"][2] >= 0.025:
            return "check_lift"
    return ""


reason = "budget"
num = j = 0
hist = []
try:
    d, frames, obs = read()
    save(0, frames)
    init = dict(
        sha=json.loads((root / "layout.json").read_text())["sha"],
        rgb=hashlib.sha256("".join(frames).encode()).hexdigest(),
    )
    start = time.monotonic()
    initial_geo = d["geom"]["perception"]
    for i in range(1, budget + 1):
        t = time.monotonic()
        emit(
            dict(
                i=i,
                init=init,
                geom=d["geom"],
                prompt=prompt,
                goal=e.instruction,
                frames=frames,
                state=obs.state["eef_state"].round(6).tolist(),
                fingers=obs.state["gripper_qpos"].round(6).tolist(),
                history=hist[-5:],
            )
        )
        reply = json.loads(input())
        wait = time.monotonic() - t
        if "error" in reply:
            reason = "bridge_error"
            log(dict(i=i, error=reply["error"], wait=wait))
            break
        name = reply["name"]
        seq = reply["moves"]
        assert name in ["move_to", "done", "give_up"]
        num = i
        row = dict(
            i=i,
            name=name,
            requested=seq,
            wait=wait,
            stats=reply.get("stats", {}),
            moves=[],
            note=reply["note"],
        )
        if name != "move_to":
            reason = name
            log(row)
            break
        if not seq:
            row["invalid"] = "empty"
            hist.append(dict(i=i, error="empty move_to"))
            log(row)
            continue
        for k, pt in enumerate(seq[:cap]):
            targets = {a: float(v) for a, v in pt.items() if v is not None}
            assert set(targets) <= set(
                "x y z r00 r10 r20 r01 r11 r21 gripper".split()
            ) and all(math.isfinite(v) for v in targets.values())
            args = {"targets": targets, "note": reply["note"] or "move"}
            prior = d
            r = tools.execute(
                ToolCall(id=f"{i}-{k}", name=name, arguments=json.dumps(args)), obs
            )
            actions = (
                []
                if r.error
                else [np.asarray(a.data).tolist() for a in r.chunk.actions]
            )
            for a in actions:
                assert (
                    np.isfinite(a).all()
                    and np.linalg.norm(a[3:6]) > 1e-6
                    and np.linalg.norm(np.cross(a[3:6], a[6:9])) > 1e-5
                )
            item = dict(
                i=i, k=k + 1, targets=targets, error=r.error, steps=len(actions)
            )
            if actions:
                j += 1
                send(dict(actions=actions))
                d, frames, obs = read()
                save(j, frames)
                item.update(
                    j=j,
                    actual=np.round(d["eef_state"][:3], 5).tolist(),
                    width_mm=round(grip(d) * 1000, 2),
                )
                if k + 1 < min(len(seq), cap):
                    item["interrupt"] = guard(d, actions[-1], prior)
            row["moves"].append(item)
            hist.append(item)
            if d.get("ok") or not actions or item.get("interrupt"):
                break
        log(row)
        if d.get("ok"):
            reason = "stable_success"
            break
    if p.poll() is None and not d.get("ok"):
        send({"stop": 1})
    elapsed = time.monotonic() - start + initial_geo
    p.stdin.close()
    p.wait(timeout=40)
    assert p.returncode == 0
    result = dict(
        **init,
        task=int(sys.argv[2]),
        seed=int(sys.argv[3]),
        arm=arm,
        success=reason == "stable_success",
        reason=reason,
        calls=num,
        seconds=elapsed,
        steps=d["steps"],
        sim_s=d["steps"] / 20,
        suite=suite,
        model=sys.argv[4],
        protocol="paused20",
    )
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    emit(
        dict(
            **result,
            layout=json.loads((root / "layout.json").read_text()),
            evals=lines("eval.jsonl"),
            requests=lines("calls.jsonl"),
        )
    )
finally:
    p.stdin.close()
    p.wait(timeout=40)
