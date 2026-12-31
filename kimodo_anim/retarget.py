"""Copy the animation of a Kimodo SOMA rig onto a character.

Three kinds of character work:
  * a plain Mixamo skeleton (mixamorig:Hips, ...);
  * the control rig made by the Mixamo Rig add-on (Ctrl_...);
  * a Rigify human rig, for example one made from a Character Creator character.
On the control rigs, arms and legs can be keyed on their FK or their IK controls.

Everything is computed in "character space": +X is the character's left, +Z is up and it faces -Y.
SOMA rigs already use it; for a character it is read from the skeleton, so imported FBX files that
are Y-up and in centimeters work too. With B the rest matrix of a control, M its motion since rest
and P the motion of what it hangs on, the pose-bone basis is B^-1 * P^-1 * M * B (see motion.py).

Copying rotations alone lets planted feet slide, since the proportions differ. While the ball of a
foot is on the ground, the thigh and shin are adjusted so that it follows the source.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .motion import _new_action, _write_curve
from .nla import all_strips

SIDES = ("Left", "Right")
LINEAR = 1  # Keyframe.interpolation as stored

# The parts of a character are called after the Mixamo bones. Part -> SOMA bone:
SOURCE = {"Hips": "Hips", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Chest", "Neck": "Neck1", "Head": "Head"}
for _s in SIDES:
    SOURCE.update({
        f"{_s}Shoulder": f"{_s}Shoulder", f"{_s}Arm": f"{_s}Arm", f"{_s}ForeArm": f"{_s}ForeArm",
        f"{_s}Hand": f"{_s}Hand", f"{_s}UpLeg": f"{_s}Leg", f"{_s}Leg": f"{_s}Shin",
        f"{_s}Foot": f"{_s}Foot", f"{_s}ToeBase": f"{_s}ToeBase",
    })
    for _i in (1, 2, 3):
        SOURCE[f"{_s}HandThumb{_i}"] = f"{_s}HandThumb{_i}"
        for _f in ("Index", "Middle", "Ring", "Pinky"):
            # SOMA's first finger bone is inside the palm; Mixamo starts at the knuckle.
            SOURCE[f"{_s}Hand{_f}{_i}"] = f"{_s}Hand{_f}{_i + 1}"

REQUIRED = ["Hips", "Head"] + [s + b for s in SIDES
                               for b in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")]


def _above(part):
    """The part that this one is attached to."""
    spine = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
    if part in spine:
        return spine[spine.index(part) - 1] if part != "Hips" else None
    side = next(s for s in SIDES if part.startswith(s))
    name = part[len(side):]
    if name.startswith("Hand") and name != "Hand":
        return f"{side}Hand" if name.endswith("1") else part[:-1] + str(int(part[-1]) - 1)
    chain = {"Shoulder": "Spine2", "UpLeg": "Hips"}
    return chain.get(name) or side + {"Arm": "Shoulder", "ForeArm": "Arm", "Hand": "ForeArm",
                                      "Leg": "UpLeg", "Foot": "Leg", "ToeBase": "Foot"}[name]


ABOVE = {n: _above(n) for n in SOURCE}


class RetargetError(RuntimeError):
    pass


@dataclass
class Control:
    """A bone to key. `part` is what it moves with; `parent` the part it hangs on (None: the character's root)."""
    bone: str
    part: str
    parent: str | None
    moves: bool = False  # key its location too
    pole: bool = False   # an elbow or knee target: only its location counts


@dataclass
class Layout:
    """How the parts of one character map to its bones."""
    kind: str
    joints: dict                                  # part -> bone whose head is that joint
    controls: list = field(default_factory=list)
    props: list = field(default_factory=list)     # (bone, custom property, value) to key
    reset: list = field(default_factory=list)     # controls that would disturb the result if posed
    stiff: list = field(default_factory=list)     # IK bones that must keep their length


# ---------------------------------------------------------------------------
# Recognising the character
# ---------------------------------------------------------------------------

def _prefix(obj):
    """What stands before Mixamo bone names ("mixamorig:", "mixamorig1:" or ""), or None if it is no Mixamo rig."""
    bones = obj.data.bones
    for bone in bones:
        found = re.fullmatch(r"(mixamorig\d*[:_]|.*:)?Hips", bone.name)
        if found:
            prefix = found.group(1) or ""
            if all(prefix + n in bones for n in REQUIRED):
                return prefix
    return None


def _rigify_joint(part):
    """Name of the Rigify FK control for a part."""
    center = {"Hips": "torso", "Spine1": "spine_fk.002", "Spine2": "spine_fk.003", "Neck": "neck", "Head": "head"}
    side = next((s for s in SIDES if part.startswith(s)), None)
    if side is None:
        return center.get(part)
    name = part[len(side):]
    limb = {"Shoulder": "shoulder", "Arm": "upper_arm_fk", "ForeArm": "forearm_fk", "Hand": "hand_fk",
            "UpLeg": "thigh_fk", "Leg": "shin_fk", "Foot": "foot_fk", "ToeBase": "toe_fk"}.get(name)
    if limb is None:
        finger, number = name[4:-1].lower(), name[-1]
        limb = f"{'thumb' if finger == 'thumb' else 'f_' + finger}.0{number}"
    return f"{limb}.{side[0]}"


def kind_of(obj):
    """'MIXAMO' (plain skeleton), 'MIXAMO_RIG', 'RIGIFY', or None if this is no known character."""
    if obj is None or obj.type != 'ARMATURE':
        return None
    bones = obj.data.bones
    if "torso" in bones and "upper_arm_parent.L" in bones and all(_rigify_joint(n) in bones for n in REQUIRED):
        return 'RIGIFY'
    if _prefix(obj) is None:
        return None
    return 'MIXAMO_RIG' if "Ctrl_Hips" in bones and "Ctrl_UpLeg_FK_Left" in bones else 'MIXAMO'


def find_character(context):
    """The active object if it is a character, otherwise the only character in the scene."""
    if kind_of(context.object):
        return context.object
    found = [o for o in context.scene.objects if kind_of(o)]
    return found[0] if len(found) == 1 else None


# ---------------------------------------------------------------------------
# Layouts
# ---------------------------------------------------------------------------

def _mixamo_control(name):
    """Name of the Mixamo Rig control for a part."""
    side = next((s for s in SIDES if name.startswith(s)), None)
    if side is None:
        return f"Ctrl_{name}"
    part = name[len(side):]
    if part.startswith("Hand") and part != "Hand":
        return f"Ctrl_{part[4:]}_{side}"
    if part == "Shoulder":
        return f"Ctrl_Shoulder_{side}"
    return f"Ctrl_{'Toe' if part == 'ToeBase' else part}_FK_{side}"


def _on_ik(part, ik):
    """Whether IK controls take over this part."""
    limb = {"arms": ("Arm", "ForeArm", "Hand"), "legs": ("UpLeg", "Leg", "Foot", "ToeBase")}
    return any(part == s + n for key in ik for n in limb[key] for s in SIDES)


def _mixamo_layout(obj, ik):
    prefix, bones = _prefix(obj), obj.data.bones
    controls = kind_of(obj) == 'MIXAMO_RIG'
    parts = {n: _mixamo_control(n) if controls else prefix + n for n in SOURCE}
    parts = {n: b for n, b in parts.items() if b in bones}
    layout = Layout('MIXAMO_RIG' if controls else 'MIXAMO', {n: prefix + n for n in parts if prefix + n in bones})
    layout.joints["Hips"] = parts.get("Hips", prefix + "Hips")
    role = {b: n for n, b in parts.items()}
    if controls:  # finger controls hang on the skeleton's hand, which follows the hand control
        role.update({prefix + n: n for n in parts})
    for n, b in parts.items():
        if controls and _on_ik(n, ik):
            continue
        above = bones[b].parent
        while above is not None and above.name not in role:
            above = above.parent
        layout.controls.append(Control(b, n, role[above.name] if above is not None else None, moves=n == "Hips"))
    if not controls:
        return layout
    layout.reset.append("Ctrl_Hips_Free")
    for s in SIDES:
        layout.props += [(f"Ctrl_Hand_IK_{s}", "ik_fk_switch", 0.0 if "arms" in ik else 1.0),
                         (f"Ctrl_Foot_IK_{s}", "ik_fk_switch", 0.0 if "legs" in ik else 1.0)]
        if "arms" in ik:
            layout.controls += [Control(f"Ctrl_Hand_IK_{s}", f"{s}Hand", None, moves=True),
                                Control(f"Ctrl_ArmPole_IK_{s}", f"{s}ForeArm", "Hips", pole=True)]
        if "legs" in ik:
            layout.controls += [Control(f"Ctrl_Foot_IK_{s}", f"{s}Foot", None, moves=True),
                                Control(f"Ctrl_Toe_IK_{s}", f"{s}ToeBase", f"{s}Foot"),
                                Control(f"Ctrl_LegPole_IK_{s}", f"{s}Leg", f"{s}Foot", pole=True)]
            layout.reset += [f"Ctrl_FootRoll_Cursor_{s}", f"Ctrl_Foot_01_{s}"]
    return layout


def _rigify_layout(obj, ik):
    bones = obj.data.bones
    parts = {n: _rigify_joint(n) for n in SOURCE}
    parts = {n: b for n, b in parts.items() if b is not None and b in bones}
    layout = Layout('RIGIFY', dict(parts))
    for n, b in parts.items():
        if _on_ik(n, ik):
            continue
        above = ABOVE[n]
        while above is not None and above not in parts:
            above = ABOVE[above]
        layout.controls.append(Control(b, n, above, moves=n == "Hips"))
    # With hips and chest at rest, the spine is a plain FK chain that starts at the torso.
    layout.reset += ["hips", "chest", "spine_fk", "spine_fk.001"]
    layout.reset += [b.name for b in bones if re.fullmatch(r"(f_\w+|thumb)\.01_master\.[LR]", b.name)]
    layout.props += [("torso", "torso_parent", 1), ("torso", "neck_follow", 1.0), ("torso", "head_follow", 1.0)]
    for s in SIDES:
        x = s[0]
        for key, parent in (("arms", f"upper_arm_parent.{x}"), ("legs", f"thigh_parent.{x}")):
            if key in ik:  # 1 = the root bone
                layout.props += [(parent, "IK_FK", 0.0), (parent, "IK_parent", 1),
                                 (parent, "pole_vector", 1), (parent, "pole_parent", 1)]
            else:
                layout.props += [(parent, "IK_FK", 1.0), (parent, "FK_limb_follow", 0.0)]
        if "arms" in ik:
            layout.controls += [Control(f"hand_ik.{x}", f"{s}Hand", None, moves=True),
                                Control(f"upper_arm_ik_target.{x}", f"{s}ForeArm", None, pole=True)]
            layout.reset.append(f"upper_arm_ik.{x}")
        if "legs" in ik:
            layout.controls += [Control(f"foot_ik.{x}", f"{s}Foot", None, moves=True),
                                Control(f"toe_ik.{x}", f"{s}ToeBase", f"{s}Foot"),
                                Control(f"thigh_ik_target.{x}", f"{s}Leg", None, pole=True)]
            layout.reset += [f"thigh_ik.{x}", f"foot_spin_ik.{x}", f"foot_heel_ik.{x}"]
    # Any IK stretch makes Blender's solver shorten both bones instead of bending the limb fully.
    poles = {c.bone for c in layout.controls if c.pole}
    for bone in obj.pose.bones:
        if any(c.type == 'IK' and c.pole_subtarget in poles for c in bone.constraints):
            layout.stiff += [bone.name, bone.parent.name]
    return layout


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------

def _character_axes(points):
    """Rotation from character space to the armature's space, from the rest positions of the joints."""
    def snap(v):
        i = max(range(3), key=lambda k: abs(v[k]))
        if abs(v[i]) < 0.9:
            return v
        out = Vector((0.0, 0.0, 0.0))
        out[i] = math.copysign(1.0, v[i])
        return out
    left = snap((points["LeftUpLeg"] - points["RightUpLeg"]).normalized())
    up = points["Head"] - points["Hips"]
    up = snap((up - left * up.dot(left)).normalized())
    back = up.cross(left)
    return Matrix((left, back, up)).transposed().to_quaternion()


def _solve_leg(hip, ankle, thigh, shin, v1, v2):
    """Turn the leg so that it reaches from hip to ankle, bending the knee in the same plane.

    thigh and shin are rotations since rest, v1 and v2 the rest vectors of the two bones.
    """
    to = ankle - hip
    l1, l2 = v1.length, v2.length
    a = thigh @ v1
    # Straightening the knee more than a little past the source looks like a pop.
    least = max(math.radians(1.5), a.angle(shin @ v2) - math.radians(4.0))
    longest = math.sqrt(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(least))
    dist = min(max(to.length, abs(l1 - l2) * 1.001 + 1e-3 * l1), longest)
    bend = math.acos(max(-1.0, min(1.0, (dist * dist - l1 * l1 - l2 * l2) / (2.0 * l1 * l2))))
    axis = thigh @ Vector((1.0, 0.0, 0.0))
    axis = (axis - a * (axis.dot(a) / a.length_squared)).normalized()
    for _ in range(6):  # the shin may also point a little sideways, so one step is not exact
        b = shin @ v2
        now = a.angle(b)
        if a.cross(b).dot(axis) < 0.0:
            now = -now
        shin = Quaternion(axis, bend - now) @ shin
    swing = (a + shin @ v2).rotation_difference(to)
    return swing @ thigh, swing @ shin


def _contact(balls, rest_height, fps):
    """Per frame: 1 while the ball of the foot is planted, 0 in the air, with short fades between."""
    def fade(value, low, high):
        x = max(0.0, min(1.0, (high - value) / (high - low)))
        return x * x * (3.0 - 2.0 * x)
    n = len(balls)
    steps = [(b - a).length * fps for a, b in zip(balls, balls[1:])] or [0.0]
    # The slower side counts, so the first and last planted frames do too.
    raw = [fade(min(steps[max(0, i - 1):i + 1]), 0.3, 1.2) * fade(balls[i].z - rest_height, 0.03, 0.08)
           for i in range(n)]
    kernel = ((-2, 1), (-1, 4), (0, 6), (1, 4), (2, 1))
    # Never below the raw value: running steps are only a few frames long.
    return [max(raw[i], sum(w * raw[max(0, min(n - 1, i + o))] for o, w in kernel) / 16.0) for i in range(n)]


# ---------------------------------------------------------------------------
# Reading the source
# ---------------------------------------------------------------------------

def source_range(rig):
    """(first, last) frame of everything that plays on the rig, or None."""
    ad = rig.animation_data
    if ad is None:
        return None
    spans = [(s.frame_start, s.frame_end) for track, s in all_strips(rig) if not track.mute and not s.mute]
    if ad.action is not None and ad.action.frame_range[1] > ad.action.frame_range[0]:
        spans.append(tuple(ad.action.frame_range))
    if not spans:
        return None
    first, last = min(s[0] for s in spans), max(s[1] for s in spans)
    return int(math.floor(first + 1e-3)), int(math.floor(last + 1e-3))


def _sample(scene, rig, frames, pairs):
    """Rotations since rest, middle between the hip joints and balls of the feet at every frame."""
    rest = {n: rig.data.bones[src].matrix_local.to_quaternion().inverted() for n, src in pairs.items()}
    out = []
    frame, subframe = scene.frame_current, scene.frame_subframe
    wm = bpy.context.window_manager
    wm.progress_begin(0, len(frames))
    try:
        for i, f in enumerate(frames):
            scene.frame_set(f)
            bones = rig.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones
            out.append((
                {n: bones[src].matrix.to_quaternion() @ rest[n] for n, src in pairs.items()},
                (bones["LeftLeg"].head + bones["RightLeg"].head) / 2.0,
                {s: bones[f"{s}ToeBase"].head.copy() for s in SIDES},
            ))
            wm.progress_update(i)
    finally:
        wm.progress_end()
        scene.frame_set(frame, subframe=subframe)
    return out


# ---------------------------------------------------------------------------
# Retargeting
# ---------------------------------------------------------------------------

def _pole(root, joint, end, facing, distance):
    """Where the elbow or knee target goes. `facing` is where it is while the limb is straight."""
    line = (end - root).normalized()
    out = (joint - root) - line * (joint - root).dot(line)
    aside = facing - line * facing.dot(line)
    aside = aside.normalized() if aside.length > 1e-6 else line.orthogonal().normalized()
    # A nearly straight limb has no clear bend direction, and following one that is slightly bent the
    # wrong way (an overstretched knee) would spin the whole limb around.
    bend = out.length / max((joint - root).length, 1e-9)
    x = max(0.0, min(1.0, (bend - 0.03) / 0.12))
    x *= max(0.0, min(1.0, max(2.0 * out.normalized().dot(aside), (bend - 0.12) / 0.15)))
    way = out.normalized() * x + aside * (1.0 - x)
    return joint + (way.normalized() if way.length > 1e-3 else aside) * distance


def retarget(scene, rig, character, ik=()):
    """Bake what plays on the Kimodo rig into a new Action on the character.

    ik: which limbs to key on IK controls, any of "arms" and "legs". Ignored on a plain skeleton.
    """
    kind = kind_of(character)
    if kind is None:
        raise RetargetError(f"'{character.name}' is not a Mixamo or Rigify character: its bones have other names")
    s_bones, d_bones = rig.data.bones, character.data.bones
    if any(SOURCE[n] not in s_bones for n in REQUIRED):
        raise RetargetError("Only SOMA rigs can be retargeted")
    for obj in (rig, character):
        if obj.name not in scene.objects:
            raise RetargetError(f"'{obj.name}' is not in this scene")
        if obj.data.pose_position == 'REST':
            raise RetargetError(f"'{obj.name}' is set to Rest Position. Switch it to Pose Position")
    ad = character.animation_data
    if ad is not None and ad.use_tweak_mode:
        raise RetargetError(f"Leave tweak mode in the NLA of '{character.name}' first")
    span = source_range(rig)
    if span is None:
        raise RetargetError(f"'{rig.name}' has no animation yet. Generate a clip first")

    layout = (_rigify_layout if kind == 'RIGIFY' else _mixamo_layout)(character, set(ik))
    parts = [n for n in SOURCE if n in layout.joints and SOURCE[n] in s_bones]
    controls = [c for c in layout.controls if c.part in parts]
    lost = [n for n in REQUIRED if n not in parts] + [c.bone for c in controls if c.bone not in d_bones]
    if lost:
        raise RetargetError(f"'{character.name}' has no bone for {', '.join(lost)}")
    above = {}
    for n in parts:
        above[n] = ABOVE[n]
        while above[n] is not None and above[n] not in parts:
            above[n] = ABOVE[above[n]]
    for c in controls:
        while c.parent is not None and c.parent not in parts:
            c.parent = ABOVE[c.parent]

    # The character's rest pose in character space, in its own units
    points = {n: d_bones[layout.joints[n]].head_local.copy() for n in parts}
    inv = _character_axes(points).inverted()
    points = {n: inv @ p for n, p in points.items()}
    rest = {c.bone: (inv @ d_bones[c.bone].matrix_local.to_quaternion(), inv @ d_bones[c.bone].head_local)
            for c in controls}
    # Without Local Location (Rigify's IK controls), a bone's location is along the armature's axes.
    slide = {n: (b if d_bones[n].use_local_location else inv).inverted() for n, (b, _) in rest.items()}
    s_points = {n: s_bones[SOURCE[n]].head_local.copy() for n in REQUIRED}

    # Line up the arms if the character does not rest in a T-pose. Hands and fingers go along.
    fix = {}
    for s in SIDES:
        for bone, child in (("Arm", "ForeArm"), ("ForeArm", "Hand")):
            a, b = s + bone, s + child
            fix[a] = (points[b] - points[a]).rotation_difference(s_points[b] - s_points[a])
        fix.update({n: fix[f"{s}ForeArm"] for n in parts if n.startswith(f"{s}Hand")})

    def leg_length(p):
        return ((p["LeftLeg"] - p["LeftUpLeg"]).length + (p["LeftFoot"] - p["LeftLeg"]).length)
    scale = leg_length(points) / leg_length(s_points)
    middle = (points["LeftUpLeg"] + points["RightUpLeg"]) / 2.0
    s_middle = (s_points["LeftUpLeg"] + s_points["RightUpLeg"]) / 2.0

    frames = list(range(span[0], span[1] + 1))
    samples = _sample(scene, rig, frames, {n: SOURCE[n] for n in parts})
    fps = scene.render.fps / scene.render.fps_base
    planted = {s: _contact([x[2][s] for x in samples], s_points[f"{s}ToeBase"].z, fps) for s in SIDES}

    keys = {c.bone: ([], []) for c in controls}  # rotations, locations
    still = (Quaternion(), Vector(), Vector())
    for i, (turn, mid, balls) in enumerate(samples):
        for n, q in fix.items():
            turn[n] = turn[n] @ q
        # Match the middle between the hip joints: the pelvis bones start at different heights.
        mid = middle + (mid - s_middle) * scale
        for s in SIDES:
            weight = planted[s][i]
            if weight < 1e-3:
                continue
            up, low, foot, ball = (s + b for b in ("UpLeg", "Leg", "Foot", "ToeBase"))
            v1, v2 = points[low] - points[up], points[foot] - points[low]
            hip = mid + turn["Hips"] @ (points[up] - middle)
            copied = hip + turn[up] @ v1 + turn[low] @ v2
            goal = points[ball] + (balls[s] - s_points[ball]) * scale
            goal = goal - turn[foot] @ (points[ball] - points[foot])
            turn[up], turn[low] = _solve_leg(hip, copied.lerp(goal, weight), turn[up], turn[low], v1, v2)

        place = {"Hips": mid - turn["Hips"] @ (middle - points["Hips"])}
        for n in parts:
            if n != "Hips":
                place[n] = place[above[n]] + turn[above[n]] @ (points[n] - points[above[n]])
        for c in controls:
            b, head = rest[c.bone]
            p_turn, p_rest, p_place = (turn[c.parent], points[c.parent], place[c.parent]) if c.parent else still
            rotations, locations = keys[c.bone]
            if c.pole:
                root, end = above[c.part], next(n for n in parts if above[n] == c.part)
                offset = head - points[c.part]
                spot = _pole(place[root], place[c.part], place[end], turn[root] @ offset, offset.length)
            else:
                rotations.append(b.inverted() @ p_turn.inverted() @ turn[c.part] @ b)
                spot = place[c.part] + turn[c.part] @ (head - points[c.part])
            if c.moves or c.pole:
                locations.append(slide[c.bone] @ (p_turn.inverted() @ (spot - p_place) + p_rest - head))

    return _write(rig, character, layout, controls, frames, keys)


def _write(rig, character, layout, controls, frames, keys):
    strips = [s for track, s in all_strips(rig) if not track.mute and not s.mute]
    active = rig.animation_data.action
    clip = active.name if active and not strips else strips[0].name if len(strips) == 1 and not active else rig.name
    action, slot, fcurves = _new_action(f"{'Rigify' if layout.kind == 'RIGIFY' else 'Mixamo'} - {clip}")
    action.use_fake_user = True

    def write(path, index, group, at, values):
        curve = _write_curve(fcurves, path, index, group, at, values)
        curve.keyframe_points.foreach_set("interpolation", np.full(len(at), LINEAR, dtype=np.int32))
        curve.update()

    bones = character.pose.bones
    for name in layout.reset:
        if name in bones:
            bones[name].matrix_basis = Matrix.Identity(4)
    for c in controls:
        bone = bones[c.bone]
        rotations, locations = keys[c.bone]
        # Clear what the clip does not key, or it would be added to every frame.
        bone.location, bone.scale = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        path = f'pose.bones["{bpy.utils.escape_identifier(bone.name)}"]'
        if rotations:
            if bone.rotation_mode == 'AXIS_ANGLE':
                bone.rotation_mode = 'QUATERNION'
            mode = bone.rotation_mode
            values, last = [], None
            for q in rotations:
                if mode == 'QUATERNION':
                    if last is not None and last.dot(q) < 0.0:
                        q.negate()
                    last = q
                else:
                    last = q.to_euler(mode, last) if last is not None else q.to_euler(mode)
                values.append(tuple(last))
            prop = "rotation_quaternion" if mode == 'QUATERNION' else "rotation_euler"
            for i, column in enumerate(np.array(values).T):
                write(f"{path}.{prop}", i, bone.name, frames, column)
        if locations:
            for i, column in enumerate(np.array(locations).T):
                write(f"{path}.location", i, bone.name, frames, column)
    for name, prop, value in layout.props:
        if name in bones and prop in bones[name]:
            write(f'pose.bones["{name}"]["{prop}"]', 0, name, frames[:1], [float(value)])

    for name in layout.stiff:
        write(f'pose.bones["{bpy.utils.escape_identifier(name)}"].ik_stretch', 0, name, frames[:1], [0.0])

    ad = character.animation_data or character.animation_data_create()
    if ad.action is not None:
        ad.action.use_fake_user = True  # keep the one this replaces
    ad.action = action
    if slot is not None:
        ad.action_slot = slot
    return action
