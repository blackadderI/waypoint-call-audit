# Redirect simulator startup output before importing its dependencies.
# ruff: noqa: E402
import sys
import json
import time
import hashlib
import io
import base64
import select
from pathlib import Path

wire = sys.stdout
sys.stdout = sys.stderr
import numpy as np
import imageio.v2 as imageio
from PIL import Image
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.libero.registry import LiberoSuiteRegistry
import robosuite.utils.transform_utils as T

root = Path(sys.argv[1])
reg = LiberoSuiteRegistry()
task, seed = map(int, sys.argv[2:4])
suite = sys.argv[4]
assert suite in ("libero_goal", "libero_spatial")
meta = reg.resolve(suite, task)
ad = LiberoAdapter(
    registry=reg, init_mode="seeded", camera_width=256, camera_height=256
)
first = ad.reset(meta, seed)
env = ad.native_env
state = np.asarray(env.get_sim_state(), dtype="<f8")
sha = hashlib.sha256(state.tobytes()).hexdigest()
print(sha, meta.language, flush=True)
if suite == "libero_spatial" and (task, seed) == (8, 23):
    assert sha == "3f7c75ef1c6353737e42d01ceb3553f2bbd8468c8568ba3dc25eece0c0f21016"
np.save(root / "initial-state.npy", state)
from libero.envs import OffScreenRenderEnv

pos, quat = env.sim.model.body_pos.copy(), env.sim.model.body_quat.copy()
qpos = env.sim.data.qpos.copy()
ad.close()
env = OffScreenRenderEnv(
    bddl_file_name=str(meta.bddl_path),
    camera_heights=256,
    camera_widths=256,
    controller="OSC_POSE",
    control_freq=20,
    horizon=100000,
)
env.seed(seed)
env.reset()
env.sim.model.body_pos[:] = pos
env.sim.model.body_quat[:] = quat
obs = env.set_init_state(state)
assert np.max(abs(env.sim.data.qpos - qpos)) < 1e-7
print("restored", env.env.action_dim, flush=True)
robot = env.env.robots[0]
c = robot.controller
c.use_delta = False
robot.gripper.current_action = np.array([1.0, -1.0])


def eef():
    return np.r_[
        c.ee_pos,
        c.ee_ori_mat[:, :2].T.reshape(-1),
        np.clip((robot.gripper.current_action[-1] + 1) / 2, 0, 1),
    ]


def png(img):
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def frames():
    return [obs["agentview_image"][::-1, ::-1], obs["robot0_eye_in_hand_image"]]


def truth():
    if suite == "libero_goal":
        return {}
    return {
        k: env.sim.data.body_xpos[env.env.obj_body_id[k]].tolist()
        for k in ["akita_black_bowl_1", "plate_1"]
    }


from geometry import locate

isC = root.name[-1] in "CEGH"


def spatial():
    t = time.monotonic()
    model = env.sim.model
    ci = model.camera_name2id("agentview")
    near = float(model.vis.map.znear * model.stat.extent)
    far = float(model.vis.map.zfar * model.stat.extent)
    cal = dict(
        cam=env.sim.data.cam_xpos[ci].tolist(),
        R=env.sim.data.cam_xmat[ci].reshape(3, 3).tolist(),
        f=128 / np.tan(np.deg2rad(model.cam_fovy[ci]) / 2),
        near=near,
        far=far,
    )
    rgb = frames()[0]
    depth = None
    if isC:
        render, z = env.sim.render(
            camera_name="agentview", width=256, height=256, depth=True
        )
        diff = np.abs(render[::-1, ::-1].astype(float) - rgb)
        if steps == 0:
            print("rgb render difference", diff.mean(), diff.max(), flush=True)
        assert diff.mean() < 1.0, diff.mean()
        depth = near / (1.0 - z[::-1, ::-1].astype(float) * (1.0 - near / far))
        np.save(root / f"{steps}-depth.npy", depth.astype("f"))
    marked, rows = locate(rgb, cal, depth)
    img = png(marked)
    (root / f"{steps}-marked.png").write_bytes(base64.b64decode(img))
    geo = dict(cal=cal, rows=rows, steps=steps, perception=time.monotonic() - t)
    with (root / "geometry.jsonl").open("a") as f:
        print(json.dumps(geo), file=f)
    return dict(**geo, marked=img)


def snap():
    return dict(
        geom=spatial(),
        eef_state=eef().tolist(),
        gripper_qpos=obs["robot0_gripper_qpos"].tolist(),
        images=list(map(png, frames())),
        steps=steps,
        task=meta.language,
    )


video = imageio.get_writer(root / "episode.mp4", fps=20, macro_block_size=1)
steps = stable = 0
closed = released = False
target = eef()
target[-1] = 0
clock = time.monotonic()


def tick():
    global steps, obs, stable, clock
    a, b = target[3:6], target[6:9]
    a = a / np.linalg.norm(a)
    b = b - np.dot(a, b) * a
    b = b / np.linalg.norm(b)
    rot = np.stack([a, b, np.cross(a, b)], axis=1)
    obs, _, _, _ = env.step(
        np.r_[target[:3], T.quat2axisangle(T.mat2quat(rot)), 2 * target[-1] - 1]
    )
    steps += 1
    stable = (
        stable + 1
        if (suite == "libero_goal" or released) and env.check_success()
        else 0
    )
    video.append_data(np.concatenate(frames(), axis=1))
    clock = max(clock + 0.05, time.monotonic() - 0.05)
    time.sleep(max(0, clock - time.monotonic()))


def send(obj):
    print(json.dumps(obj), file=wire, flush=True)


try:
    initial = snap()
    if suite == "libero_goal":
        assert not env.check_success()
    ci = env.sim.model.camera_name2id("agentview")
    focal = 128 / np.tan(np.deg2rad(env.sim.model.cam_fovy[ci]) / 2)

    def project(xyz):
        x, y, z = env.sim.data.cam_xmat[ci].reshape(3, 3).T @ (
            np.array(xyz) - env.sim.data.cam_xpos[ci]
        )
        return np.array([128 + focal * x / z, 128 + focal * y / z])

    origin = np.array([0.0, 0.0, 0.9])
    calib = {
        k: (project(origin + v) - project(origin)).tolist()
        for k, v in [("dx", [0.1, 0.0, 0.0]), ("dy", [0.0, 0.1, 0.0])]
    }
    (root / "calib.json").write_text(json.dumps(calib))
    (root / "layout.json").write_text(
        json.dumps(
            dict(sha=sha, xyz=truth(), eef=initial["eef_state"], task=meta.language)
        )
    )
    print("start", truth(), eef(), flush=True)
    send(initial)
    start = clock = time.monotonic()
    for i in range(1, 120):
        wait = time.monotonic()
        frozen = env.sim.data.time
        if not select.select([sys.stdin], [], [], 600)[0]:
            raise TimeoutError("bridge")
        assert env.sim.data.time == frozen
        line = sys.stdin.readline()
        if not line:
            break
        req = json.loads(line)
        if "stop" in req:
            break
        pre = steps
        t0 = clock = time.monotonic()
        for arr in req["actions"]:
            target = np.array(arr)
            if target[-1] > 0.5:
                closed = True
                released = False
            if closed and target[-1] < 0.5:
                released = True
            tick()
        t1 = time.monotonic()
        for _ in range(10):
            tick()
        delta = float(env.sim.data.time - frozen)
        assert steps - pre == len(req["actions"]) + 10
        assert abs(delta - (steps - pre) / 20) < 1e-6, delta
        info = dict(
            i=i,
            protocol="paused20",
            sim_elapsed_s=steps / 20,
            sim_delta_s=delta,
            wait_wall_s=t0 - wait,
            wait_sim_s=0.0,
            fingers=obs["robot0_gripper_qpos"].tolist(),
            motion_s=t1 - t0,
            settle_s=time.monotonic() - t1,
            steps=steps,
            hold=pre,
            stable=stable,
            raw=bool(env.check_success()),
            xyz=truth(),
            eef=eef().tolist(),
            elapsed=time.monotonic() - start,
        )
        with (root / "eval.jsonl").open("a") as f:
            print(json.dumps(info), file=f)
        send(dict(**snap(), ok=stable >= 10))
        if stable >= 10:
            break
finally:
    video.close()
    env.close()
