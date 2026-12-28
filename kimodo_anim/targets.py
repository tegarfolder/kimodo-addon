"""Pose keyframes and hand/foot targets.

A target is a ghost: a copy of the rig, sharing its bones, that stands where the character has
to be at one frame. Handles shape it: belts for the hips, chest and head, a ball or box for each hand
and foot, and small balls that the elbows and knees point to.
Kimodo needs to know where the hips are even for a single hand, so limb targets are whole
ghosts too; only the chosen hands and feet, the hips and the facing are used, so they have no other handles.
"""

from __future__ import annotations

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from .body import BODY_FLAG, find_body
from .bvh import AXIS_BVH_TO_BLENDER, matrices_to_quaternions

COLLECTION = "Kimodo Targets"
HANDLE_FLAG = "kimodo_handle"
HANDLE_SIZE = 0.07  # meters from the middle to the side
BEND_SIZE = 0.04
BEND_DISTANCE = 0.2  # from the elbow or knee to its ball
LIMB_ITEMS = [
    ('LeftHand', "L Hand", "Left hand", 1),
    ('RightHand', "R Hand", "Right hand", 2),
    ('LeftFoot', "L Foot", "Left foot", 4),
    ('RightFoot', "R Foot", "Right foot", 8),
]
LIMBS = [i[0] for i in LIMB_ITEMS]
BENDS = ['LeftElbow', 'RightElbow', 'LeftKnee', 'RightKnee']  # in the order of LIMBS
PARTS = ['Hips', 'Chest', 'Head', *LIMBS]
_BONES = {  # SOMA (and mock) name, SMPL-X name
    'LeftHand': ("LeftHand", "left_wrist"), 'RightHand': ("RightHand", "right_wrist"),
    'LeftFoot': ("LeftFoot", "left_ankle"), 'RightFoot': ("RightFoot", "right_ankle"),
    'Hips': ("Hips", "pelvis"), 'Chest': ("Chest", "spine3"), 'Head': ("Head", "head"),
}
MAX_TARGETS = 20
FLOOR_HIPS = 0.4  # hips lower than this part of their standing height: the character is on the floor


class TargetError(RuntimeError):
    pass


def part_bone(rig, part):
    return next((n for n in _BONES[part] if n in rig.data.bones), None)


def is_target(obj):
    return obj is not None and obj.type == 'ARMATURE' and obj.kimodo_target.rig is not None


def all_targets(scene, rig):
    """The rig's targets in this scene, by frame."""
    found = [o for o in scene.objects if o.type == 'ARMATURE' and o.kimodo_target.rig == rig and rig is not None]
    return sorted(found, key=lambda o: (o.kimodo_target.frame, o.name))


def handles(ghost):
    return {o[HANDLE_FLAG]: o for o in ghost.children_recursive if HANDLE_FLAG in o}


def label(ghost):
    t = ghost.kimodo_target
    if t.kind == 'POSE':
        return "Pose"
    return " + ".join(i[1] for i in LIMB_ITEMS if i[0] in t.limbs) or "Nothing selected"


def show_handles(ghost):
    """Limb targets show only the hands and feet that count. A hidden ghost hides its handles and body."""
    t = ghost.kimodo_target
    for o in ghost.children_recursive:
        part = o.get(HANDLE_FLAG)
        o.hide_viewport = ghost.hide_viewport or (t.kind == 'LIMBS' and part in LIMBS and part not in t.limbs)


def _collection(scene):
    col = scene.collection.children.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
        scene.collection.children.link(col)
    col.hide_render = True
    return col


def _material(kind):
    name, color = (("Kimodo Pose Target", (1.0, 0.45, 0.1, 0.35)) if kind == 'POSE'
                   else ("Kimodo Limb Target", (0.15, 0.7, 1.0, 0.3)))
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = color
    return mat


def _ring(bm, half_width, half_depth, height=0.045, wall=0.012, steps=40):
    """A flat belt around the vertical axis."""
    rows = []
    for i in range(steps):
        c, s = np.cos(2 * np.pi * i / steps), np.sin(2 * np.pi * i / steps)
        rows.append([bm.verts.new((c * (half_width + w), s * (half_depth + w), z))
                     for w, z in ((0, -height / 2), (wall, -height / 2), (wall, height / 2), (0, height / 2))])
    for p, q in zip(rows, rows[1:] + rows[:1]):
        for k in range(4):
            bm.faces.new((p[k], q[k], q[(k + 1) % 4], p[(k + 1) % 4]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


# Belts around the body: (half width, half depth, center from the bone's start in the rest pose), in meters.
# The hips bone copies its belt, so that one has no offset.
_RINGS = {'Hips': (0.20, 0.16, (0.0, 0.0, 0.0)), 'Chest': (0.19, 0.16, (0.0, 0.0, 0.07)),
          'Head': (0.11, 0.13, (0.0, -0.01, 0.12))}


def _handle_mesh(part, rig):
    """A solid shape: an Empty is only its outline, so clicks inside it would hit the bones behind."""
    if part in _RINGS:  # drawn upright in the rest pose, whatever way this rig's bone points
        name = f"Kimodo {part} Handle {rig.data.name}"
    else:
        name = f"Kimodo {'Bend' if part in BENDS else 'Foot' if 'Foot' in part else 'Hand'} Handle"
    mesh = bpy.data.meshes.get(name)
    if mesh is None or not mesh.polygons:
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        if part in _RINGS:
            _ring(bm, *_RINGS[part][:2])
            rest = rig.data.bones[part_bone(rig, part)].matrix_local.to_3x3()
            bmesh.ops.rotate(bm, verts=bm.verts[:], cent=(0, 0, 0), matrix=rest.inverted())
        elif 'Foot' in part:
            bmesh.ops.create_cube(bm, size=2 * HANDLE_SIZE)
        else:
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=BEND_SIZE if part in BENDS else HANDLE_SIZE)
            for face in bm.faces:
                face.smooth = True
        bm.to_mesh(mesh)
        bm.free()
        # opaque, so what you see is what you click
        mat_name, color = (("Kimodo Bend Handle", (0.1, 0.8, 0.35, 1.0)) if part in BENDS
                           else ("Kimodo Handle", (1.0, 0.7, 0.05, 1.0)))
        mat = bpy.data.materials.get(mat_name)
        if mat is None:
            mat = bpy.data.materials.new(mat_name)
            mat.diffuse_color = color
        mesh.materials.append(mat)
    return mesh


def _update():
    bpy.context.view_layer.update()


def _turned_limb(bones, rest, turn):
    """Bone rotations that turn `bones` (a chain, upper bone first) by `turn`, one matrix per bone, in the rig's space."""
    basis, before = {}, Matrix.Identity(3)
    for bone, now in zip(bones, turn):
        r = rest[bone.name].to_3x3()
        basis[bone.name] = (r.inverted() @ before.inverted() @ now @ r).to_4x4()
        before = now
    return basis


def standing_pose(rig):
    """A relaxed standing pose: the rig's rest pose with the arms down. {bone name: matrix_basis}"""
    bones = rig.data.bones
    rest = {b.name: b.matrix_local for b in bones}
    pose = {b.name: Matrix.Identity(4) for b in bones}
    for limb in ('LeftHand', 'RightHand'):
        hand = bones.get(part_bone(rig, limb) or "")
        if hand is None or hand.parent is None or hand.parent.parent is None:
            continue
        lower, upper = hand.parent, hand.parent.parent
        along = hand.head_local - upper.head_local
        down = Vector((np.copysign(0.2, along.x), 0.0, -1.0))
        arm = along.rotation_difference(down).to_matrix()
        bent = Matrix.Rotation(np.radians(-12.0), 3, 'X') @ arm  # the forearm a little to the front
        pose.update(_turned_limb((upper, lower), rest, (arm, bent)))
    return pose


def create(context, rig, kind, limbs, frame, pose=None):
    """Make a ghost in the pose the rig shows right now, or in `pose` ({bone name: matrix_basis})."""
    scene = context.scene
    col = _collection(scene)
    _update()
    shown = rig.evaluated_get(context.evaluated_depsgraph_get())
    basis = pose or {pb.name: pb.matrix_basis.copy() for pb in shown.pose.bones}

    ghost = bpy.data.objects.new("Kimodo_Pose" if kind == 'POSE' else "Kimodo_Limbs", rig.data)
    col.objects.link(ghost)
    ghost.matrix_world = shown.matrix_world.copy()
    ghost.show_in_front = True
    _update()  # a new armature object has no pose before its first evaluation
    for pb in ghost.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.matrix_basis = basis[pb.name]
    t = ghost.kimodo_target
    t.rig, t.kind, t.limbs, t.frame = rig, kind, limbs, frame

    body = find_body(rig)
    if body is not None:
        copy = bpy.data.objects.new(ghost.name + "_Body", body.data)
        col.objects.link(copy)
        copy.parent = ghost
        copy.modifiers.new("Kimodo Rig", 'ARMATURE').object = ghost
        for slot in copy.material_slots:
            slot.link = 'OBJECT'
            slot.material = _material(kind)
        copy.hide_select = True  # clicks go to the bones and handles
        copy[BODY_FLAG] = True
    _update()

    _add_handles(ghost, col)
    show_handles(ghost)
    _update()
    return ghost


def _new_handle(ghost, col, part, matrix, parent=None):
    handle = bpy.data.objects.new(f"{ghost.name}_{part}", _handle_mesh(part, ghost))
    handle.show_in_front = True
    handle.lock_scale = (True, True, True)
    handle[HANDLE_FLAG] = part
    col.objects.link(handle)
    _attach(ghost, handle, matrix, parent)
    return handle


def _new_holder(ghost, col, name, matrix, parent):
    """An invisible helper between a handle and the bones."""
    holder = bpy.data.objects.new(f"{ghost.name}_{name}", None)
    holder.empty_display_size = 0.001
    holder.hide_select = True
    col.objects.link(holder)
    _attach(ghost, holder, matrix, parent)
    return holder


def _attach(ghost, obj, matrix, parent):
    """Put `obj` at `matrix` (in the ghost's space), moving with a bone (its name), an object, or the ghost.

    Its own transform stays zero, so Alt+G and Alt+R bring a handle back to where it began.
    """
    if isinstance(parent, str):
        obj.parent, obj.parent_type, obj.parent_bone = ghost, 'BONE', parent
    else:
        obj.parent = parent or ghost
    _update()
    obj.matrix_world = ghost.matrix_world @ matrix
    obj.matrix_parent_inverse = obj.matrix_parent_inverse @ obj.matrix_basis
    obj.matrix_basis = Matrix.Identity(4)
    _update()


def _add_handles(ghost, col):
    """Nothing here may change the pose: every handle starts where its bone is."""
    bones = ghost.pose.bones
    whole = ghost.kimodo_target.kind == 'POSE'  # hands and feet need no more than the hips
    names = {p: part_bone(ghost, p) for p in PARTS}
    start = {pb.name: pb.matrix.copy() for pb in bones}

    handle = _new_handle(ghost, col, 'Hips', start[names['Hips']])
    bones[names['Hips']].constraints.new('COPY_TRANSFORMS').target = handle
    if whole:
        for part, below in (('Chest', 'Hips'), ('Head', 'Chest')):
            if names[part] and names[below]:
                _bend_spine(ghost, col, part, names[part], names[below], start)

    for limb, bend in zip(LIMBS, BENDS):
        bone = bones.get(names[limb] or "")
        if bone is None or bone.parent is None:
            continue
        handle = _new_handle(ghost, col, limb, start[bone.name])
        lower, upper = bone.parent, bone.parent.parent
        pole = _bend_handle(ghost, col, bend, upper, lower, bone, handle, start) if whole and upper else None
        ik = lower.constraints.new('IK')
        ik.target, ik.chain_count, ik.use_stretch = handle, 2, False
        if pole is not None:
            ik.pole_target, ik.pole_angle = pole
        bone.constraints.new('COPY_ROTATION').target = handle


def _bend_spine(ghost, col, part, name, below, start):
    """A belt that bends all bones from `below` to `name` in one curve, when it is turned or moved."""
    chain = [ghost.pose.bones[name]]
    while chain[0].parent is not None and chain[0].parent.name != below:
        chain.insert(0, chain[0].parent)
    rest = chain[-1].bone.matrix_local.to_3x3()
    middle = start[name] @ Matrix.Translation(rest.inverted() @ Vector(_RINGS[part][2]))
    # On an object, not on the bone itself: Blender's 'LOCAL' space leaves out a parent bone's turn.
    base = _new_holder(ghost, col, part + "_Base", start[below], below)
    handle = _new_handle(ghost, col, part, middle, base)

    # `lean` follows where the belt is, seen from the lowest bone; `turned` adds how it is turned.
    foot = start[chain[0].name].translation
    axis = (middle.translation - foot).normalized()
    lean = _new_holder(ghost, col, part + "_Lean",
                       Matrix.Translation(foot) @ axis.to_track_quat('Y', 'Z').to_matrix().to_4x4(), base)
    track = lean.constraints.new('DAMPED_TRACK')
    track.target, track.track_axis = handle, 'TRACK_Y'
    turned = _new_holder(ghost, col, part + "_Turn", middle, lean)
    turn = turned.constraints.new('COPY_ROTATION')
    turn.target, turn.target_space, turn.owner_space = handle, 'LOCAL', 'LOCAL'
    # Each bone goes an equal part of the way that is left, so the bend is shared evenly.
    for i, bone in enumerate(chain):
        goal = _new_holder(ghost, col, f"{part}_{bone.name}", start[bone.name], turned)
        copy = bone.constraints.new('COPY_ROTATION')
        copy.target, copy.influence = goal, 1.0 / (len(chain) - i)


def _bend_handle(ghost, col, part, upper, lower, end, handle, start):
    """A ball the elbow or knee points to. Returns it with the matching angle for the IK constraint."""
    if upper.parent is None:
        return None
    a, joint, b = (start[x.name].translation for x in (upper, lower, end))
    if (b - a).length < 1e-4:
        return None
    line = (b - a).normalized()
    out = (joint - a) - line * (joint - a).dot(line)
    straight = out.length < 0.005
    if straight:  # knees bend to the front, elbows to the back
        since_rest = (start[upper.name] @ upper.bone.matrix_local.inverted()).to_3x3()
        out = since_rest @ Vector((0.0, -1.0 if 'Knee' in part else 1.0, 0.0))
        out -= line * out.dot(line)
        if out.length < 1e-3:
            return None
    out.normalize()

    # The ball sits on a holder that turns with the line from shoulder to hand (or hip to foot), so
    # the elbow or knee keeps its natural side when the hand or foot goes somewhere else.
    axes = Matrix((line.cross(out), line, out)).transposed().to_4x4()
    holder = _new_holder(ghost, col, part + "_Holder", Matrix.Translation(a) @ axes, upper.parent.name)
    track = holder.constraints.new('DAMPED_TRACK')
    track.target, track.track_axis = handle, 'TRACK_Y'
    ball = _new_handle(ghost, col, part, Matrix.Translation(joint + out * BEND_DISTANCE), holder)
    ball.lock_rotation = (True, True, True)

    if straight:  # give the solver a side to bend to; it straightens the limb again
        side = line.cross(out)
        for bone, angle in ((upper, 0.1), (lower, -0.1)):
            m = Matrix.Rotation(angle, 4, side) @ start[bone.name]
            m.translation = bone.matrix.translation
            bone.matrix = m
            _update()

    # Blender turns the limb until this mix of the upper bone's x and z axis points to the ball.
    x, z = (start[upper.name].to_3x3().col[i] for i in (0, 2))
    p = out
    angle = np.arctan2(-line.dot(p.cross(x)), line.dot(p.cross(z)))
    if (x * np.cos(angle) + z * np.sin(angle)).dot(p) < 0:
        angle += np.pi
    return ball, float((angle + np.pi) % (2 * np.pi) - np.pi)


def hips(ghost):
    """World position of the character's hips in the ghost."""
    root = _hips_bone(ghost)
    return ghost.matrix_world @ ghost.pose.bones[root].head


def on_floor(rig, height):
    """Whether hips this high (in the rig's space) mean lying or sitting on the floor."""
    return height < FLOOR_HIPS * rig.data.bones[_hips_bone(rig)].head_local.z


def gets_up(rig, ghosts):
    """Whether one of these targets brings the hips up from the floor."""
    to_rig = rig.matrix_world.inverted()
    return any(not on_floor(rig, (to_rig @ hips(g)).z) for g in ghosts)


def _hips_bone(rig):
    return part_bone(rig, 'Hips')


def _facing(ghost):
    """World direction the hips face, on the ground."""
    pb = ghost.pose.bones[_hips_bone(ghost)]
    turn = (pb.matrix @ pb.bone.matrix_local.inverted()).to_3x3()
    d = ghost.matrix_world.to_3x3() @ (turn @ Vector((0.0, -1.0, 0.0)))
    return Vector((d.x, d.y, 0.0))


def place(ghost, position, direction=None):
    """Move the ghost over a world position on the ground and optionally turn it."""
    _update()
    at = hips(ghost)
    turn = Matrix.Identity(4)
    if direction is not None:
        a, b = _facing(ghost), Vector((direction[0], direction[1], 0.0))
        if a.length > 1e-4 and b.length > 1e-4:
            turn = Matrix.Rotation(np.arctan2(b.y, b.x) - np.arctan2(a.y, a.x), 4, 'Z')
    pivot = Vector((at.x, at.y, 0.0))
    goal = Vector((position[0], position[1], 0.0))
    ghost.matrix_world = Matrix.Translation(goal) @ turn @ Matrix.Translation(-pivot) @ ghost.matrix_world
    _update()


def remove(ghost):
    for o in [*ghost.children_recursive, ghost]:
        bpy.data.objects.remove(o)


def clip_index(frame, start, step):
    """Which frame of the new clip a scene frame is."""
    return int(round((frame - start) / step))


def in_clip(ghost, start, step, count):
    return 0 <= clip_index(ghost.kimodo_target.frame, start, step) < count


def payload(context, rig, start, step, count):
    """The targets that fall inside the clip, in the rig's own space, as the server expects them."""
    used = [g for g in all_targets(context.scene, rig) if in_clip(g, start, step, count)]
    if not used:
        return None, 0
    if len(used) > MAX_TARGETS:
        raise TargetError(f"{len(used)} targets in one clip are too many (up to {MAX_TARGETS})")
    seen = {}
    for g in used:
        k = clip_index(g.kimodo_target.frame, start, step)
        if k in seen:
            raise TargetError(f"'{seen[k].name}' and '{g.name}' are at the same time. Move one, or use one "
                              f"target for several hands and feet")
        seen[k] = g
        if g.kimodo_target.kind == 'LIMBS' and not g.kimodo_target.limbs:
            raise TargetError(f"Choose a hand or foot for '{g.name}'")

    hidden = [o for g in used for o in (g, *g.children_recursive) if o.hide_get() or o.hide_viewport]
    state = [(g, g.hide_get(), g.hide_viewport) for g in hidden]
    try:
        for g in hidden:  # Blender does not evaluate the pose of hidden objects
            g.hide_viewport = False
            g.hide_set(False)
        _update()
        dg = context.evaluated_depsgraph_get()
        C, to_rig = AXIS_BVH_TO_BLENDER, rig.matrix_world.inverted()
        names = [b.name for b in rig.data.bones if b.name != "Root"]
        rest = {n: np.array(rig.data.bones[n].matrix_local)[:3, :3] for n in names}
        root = _hips_bone(rig)
        poses = []
        for k, g in sorted(seen.items()):
            if not g.visible_get():
                raise TargetError(f"'{g.name}' is in a hidden collection. Show the collection '{COLLECTION}'")
            ev = g.evaluated_get(dg)
            m = to_rig @ ev.matrix_world
            r = np.array(m.to_quaternion().to_matrix())
            rot = np.stack([C.T @ r @ np.array(ev.pose.bones[n].matrix.to_quaternion().to_matrix())
                            @ rest[n].T @ C for n in names])
            pos = C.T @ np.array(m @ ev.pose.bones[root].head)
            poses.append({
                "frame": k,
                "limbs": None if g.kimodo_target.kind == 'POSE' else sorted(g.kimodo_target.limbs),
                "root": [round(float(v), 5) for v in pos],
                "rot": np.round(matrices_to_quaternions(rot), 6).tolist(),
            })
    finally:
        for g, eye, viewport in state:
            g.hide_set(eye)
            g.hide_viewport = viewport
    return {"joints": names, "poses": poses}, len(poses)
