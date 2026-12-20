import base64
import json
from spatial import enrich


def obj(**p):
    return dict(
        type="object", properties=p, required=list(p), additionalProperties=False
    )


def schema(cap):
    point = obj(
        **{
            k: dict(type=["number", "null"])
            for k in "x y z r00 r10 r20 r01 r11 r21 gripper".split()
        }
    )
    return obj(
        name=dict(type="string", enum=["move_to", "done", "give_up"]),
        moves=dict(type="array", items=point, maxItems=cap),
        note=dict(type="string"),
    )


def compose(d, arm, folder):
    i = d["i"]
    g = d.pop("geom")
    d.pop("init")
    cap = 1 if arm in "BC" else 3
    if i > 1:
        d["prompt"] = ""
    d = enrich(d, g, "C" if arm in "CEGH" else "B")
    prompt = d.pop("prompt")
    if i == 1:
        prompt = (
            prompt.replace("through tool calls", "in simulation")
            .replace(
                "Respond with exactly one tool call per turn.",
                "Respond with one structured decision per turn.",
            )
            .replace(
                "re-check the observation after every motion",
                "re-check the observation after each decision",
            )
        )
        prompt += "\nOnly structured targets. move_to has a moves array. Each element is one absolute pose target with any unchanged fields null. State order: x y z r00 r10 r20 r01 r11 r21 gripper. First image marked fixed view, second wrist. note is a short observation/action description. done and give_up require empty moves. No code. "
        if cap == 1:
            prompt += "Provide exactly one target for move_to."
        else:
            prompt += "Provide one to three ordered targets per move_to. Combine predictable consecutive motions when possible to minimize calls. Each target is linearly interpolated from the last measured pose then settled. You receive a new observation after the batch. Shorten the batch when uncertain. The execution log shows completed targets and interruptions."
        if arm == "H":
            prompt += " Reserve new views for transitions where contact changes the next decision. Aim for a wrist view before final alignment. Once aligned, plan descent, closure and a short vertical test lift as distinct targets in one decision when appropriate. Inspect before carrying. Estimate the horizontal offset between your held object and gripper to compensate at placement. Combine transfer, lowering and release only when alignment is reliable."
    frames = d.pop("frames")
    txt = prompt + "\n" + json.dumps(d, separators=(",", ":"))
    (folder / f"{i}.txt").write_text(txt, encoding="utf8")
    content = []
    for k, b in enumerate(frames):
        f = folder / f"{i}-{k}.png"
        f.write_bytes(base64.b64decode(b))
        content.append(dict(type="localImage", path=str(f.resolve())))
    content.append(dict(type="text", text=txt))
    return content, cap
