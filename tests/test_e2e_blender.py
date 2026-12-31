"""End-to-end test of the add-on against the mock Kimodo server.

Run (no GPU needed):
    blender --background --factory-startup --python tests/test_e2e_blender.py
Optional: append `-- --render <folder>` to also render stick-figure previews.

Checks:
  * the rig spawns with one bone per BVH joint;
  * each prompt becomes an Action + NLA strip named after the prompt;
  * posed bones match the BVH motion exactly (positions and orientations);
  * a clip generated with "Continue Motion" starts where the previous one ended;
  * clips still line up when the scene fps differs from the motion fps;
  * the optional body mesh follows the bones;
  * pose keyframes and hand/foot targets are reached in world space;
  * the character follows a curve in world space, also with a moved and rotated rig;
  * the Start Server button runs a .bat file once, waits for the server and reports failures (Windows);
  * the animation can be retargeted to a Mixamo character that rests in an A-pose, Y-up and in centimeters.
"""

import json
import math
import os
import subprocess
import sys
import time
import tempfile
import traceback
import urllib.request

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PORT = int(os.environ.get("KIMODO_TEST_PORT", "8799"))
URL = f"http://127.0.0.1:{PORT}"
os.environ["KIMODO_SERVER_URL"] = URL

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
# --blank-kimodo: use the real Kimodo motion model (blank text) instead of the mock server
REAL = "--blank-kimodo" in argv
RENDER_DIR = argv[argv.index("--render") + 1] if "--render" in argv else None

FAILURES = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def wait_for_server(proc, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=1) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("server did not start")


def run_generate(prompt, **settings):
    from kimodo_anim import operators
    s = bpy.context.scene.kimodo
    s.prompt = prompt
    for k, v in settings.items():
        setattr(s, k, v)
    assert bpy.ops.kimodo.generate() == {'FINISHED'}
    job = operators.STATE.job
    job.thread.join(120)
    assert not job.thread.is_alive(), "generation timed out"
    result = job.result
    operators.poll_job(job)
    if job.error:
        raise RuntimeError(job.error)
    return result


def pose_error(rig, bvh, strip, scene_fps):
    """Max position / rotation error between evaluated bones and the BVH, over a few frames."""
    from kimodo_anim.bvh import AXIS_BVH_TO_BLENDER as C
    grot, gpos = bvh.evaluate()
    scale = float(rig.get("kimodo_scale", 1.0))
    step = scene_fps / bvh.fps
    names = bvh.names
    scene = bpy.context.scene
    worst_pos, worst_rot = 0.0, 0.0
    for k in sorted({0, 5, bvh.num_frames // 2, bvh.num_frames - 1}):
        f = strip.frame_start + k * step
        scene.frame_set(int(np.floor(f)), subframe=float(f - np.floor(f)))
        dg = bpy.context.evaluated_depsgraph_get()
        ev = rig.evaluated_get(dg)
        mw = np.array(ev.matrix_world)
        for j, name in enumerate(names):
            pb = ev.pose.bones.get(name)
            if pb is None:
                continue
            want = mw[:3, :3] @ (C @ (gpos[k, j] * scale)) + mw[:3, 3]
            got = mw[:3, :3] @ np.array(pb.head) + mw[:3, 3]
            worst_pos = max(worst_pos, float(np.linalg.norm(want - got)))
            want_r = C @ grot[k, j] @ C.T @ np.array(pb.bone.matrix_local)[:3, :3]
            got_r = np.array(pb.matrix)[:3, :3]
            worst_rot = max(worst_rot, float(np.abs(want_r - got_r).max()))
    return worst_pos, worst_rot


def hips_world(rig, frame):
    scene = bpy.context.scene
    scene.frame_set(int(np.floor(frame)), subframe=float(frame - np.floor(frame)))
    ev = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array(ev.matrix_world @ ev.pose.bones["Hips"].head)


def body_error(rig, bvh, strip):
    """Max distance between the deformed body and plain skinning with the BVH's joints."""
    from kimodo_anim.body import find_body
    from kimodo_anim.bvh import AXIS_BVH_TO_BLENDER as C
    body = find_body(rig)
    rest = np.array([v.co for v in body.data.vertices])
    index = {n: i for i, n in enumerate(bvh.names)}
    W = np.zeros((len(rest), len(index)))
    names = {g.index: index[g.name] for g in body.vertex_groups}
    for v in body.data.vertices:
        for g in v.groups:
            W[v.index, names[g.group]] = g.weight
    k = bvh.num_frames // 2
    bpy.context.scene.frame_set(int(round(strip.frame_start)) + k)
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    got = np.array([v.co for v in ev.to_mesh().vertices])
    ev.to_mesh_clear()
    scale = float(rig["kimodo_scale"])
    grot, gpos = (a[k] for a in bvh.evaluate())
    r0 = bvh.rest_positions() * scale @ C.T
    rot, pos = C @ grot @ C.T, gpos * scale @ C.T
    each = np.einsum("jab,vjb->vja", rot, rest[:, None] - r0[None]) + pos[None]
    return float(np.linalg.norm((each * W[..., None]).sum(1) - got, axis=1).max()), float(np.ptp(got[:, 2]))


def path_distance(rig, strip, points):
    """(mean distance of the hips to the path, distance of the last hips position to its end), on the ground."""
    hips = np.array([hips_world(rig, f)[:2] for f in np.linspace(strip.frame_start, strip.frame_end, 40)])
    a, b = points[:-1, :2], points[1:, :2]
    d = b - a
    t = np.clip(np.einsum("hsk,sk->hs", hips[:, None] - a[None], d) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    dist = np.linalg.norm(hips[:, None] - (a[None] + t[..., None] * d[None]), axis=-1).min(1)
    return float(dist.mean()), float(np.linalg.norm(hips[-1] - points[-1, :2]))


def test_paths(rig, scene):
    from mathutils import Matrix
    from kimodo_anim import nla, operators, path
    s = scene.kimodo
    print("path following, rig moved and rotated")
    rig.matrix_world = Matrix.Translation((2.0, -1.0, 0.0)) @ Matrix.Rotation(0.7, 4, 'Z')
    bpy.context.view_layer.update()
    s.placement, s.continue_motion, s.duration = 'APPEND', True, 3.0
    before = len(bpy.data.curves), len(bpy.data.objects)
    assert bpy.ops.kimodo.new_path() == {'FINISHED'}
    curve = s.path
    last = max((x for _, x in nla.all_strips(rig)), key=lambda x: x.frame_end)
    d = float(np.linalg.norm(hips_world(rig, last.frame_end)[:2] - np.array(curve.location)[:2]))
    check(s.use_path and d < 0.12, f"new path starts at the character ({d * 100:.0f} cm)")
    bpy.context.view_layer.update()
    check(abs(path.approx_length(curve) - 3.6) < 0.05, f"new path is walking length ({path.approx_length(curve):.2f} m)")
    pts = curve.data.splines[0].bezier_points
    check(curve.data.dimensions == '2D', "path is locked to the floor (click_check.py moves its points)")
    pts[1].co.x += 1.0
    pts[2].co.y += 1.0
    curve.data.bevel_depth = 0.05  # a visible tube must not change the path
    bpy.context.view_layer.update()
    tol = 0.12 if REAL else 0.08  # Kimodo steers its smoothed root; the hips sway around it
    r = run_generate("A person walks along a curve", seed=4)
    points = path.curve_points(curve)
    strip = [x for _, x in nla.all_strips(rig) if x.name == "A person walks along a curve"][0]
    mean, end = path_distance(rig, strip, points)
    check(mean < tol and end < 0.2, f"hips follow the curve (mean {mean * 100:.1f} cm, end {end * 100:.1f} cm off)")
    check(not s.use_path, "path turns itself off after use")
    check(r["path"]["mean_error"] < 0.1, f"server reports {r['path']}")

    print("NURBS path, not continued")
    data = bpy.data.curves.new("Nurbs", 'CURVE')
    data.dimensions = '3D'
    sp = data.splines.new('NURBS')
    sp.points.add(4)
    for p, co in zip(sp.points, ((-3, 0), (-2, 2), (0, 2), (1, 0), (1, -2))):
        p.co = (*co, 0.5, 1)
    sp.use_endpoint_u, sp.order_u = True, 4
    nurbs = bpy.data.objects.new("Nurbs", data)
    scene.collection.objects.link(nurbs)
    nurbs.location = (1, 1, 0)
    bpy.context.view_layer.update()
    s.path, s.use_path = nurbs, True
    run_generate("A person walks along a NURBS curve", seed=5, continue_motion=False)
    strip = [x for _, x in nla.all_strips(rig) if x.name == "A person walks along a NURBS curve"][0]
    points = path.curve_points(nurbs)
    mean, end = path_distance(rig, strip, points)
    check(mean < tol and end < 0.2, f"hips follow the curve (mean {mean * 100:.1f} cm, end {end * 100:.1f} cm off)")
    d = float(np.linalg.norm(hips_world(rig, strip.frame_start)[:2] - points[0, :2]))
    check(d < 0.15, f"starts at the start of the curve ({d * 100:.0f} cm)")
    check((len(bpy.data.curves), len(bpy.data.objects)) == (before[0] + 2, before[1] + 2), "no temporary data left")

    s.path, s.use_path = None, True
    try:
        res = bpy.ops.kimodo.generate()
    except RuntimeError as exc:
        res = str(exc)
    check("Pick a curve" in str(res) and operators.STATE.job is None, "missing curve reported cleanly")
    s.use_path = False


def bones_world(obj, names, frame=None):
    if frame is not None:
        bpy.context.scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([ev.matrix_world @ ev.pose.bones[n].head for n in names])


def test_targets(rig, scene):
    from mathutils import Matrix, Vector
    from kimodo_anim import nla, operators, targets
    s = scene.kimodo
    print("pose keyframes and hand/foot targets (rig still moved and rotated)")
    s.placement, s.continue_motion, s.duration, s.use_path = 'APPEND', True, 3.0, False
    body = ["Hips", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "LeftForeArm", "RightShin"]
    start = operators.next_start(scene)
    scene.frame_set(int(start) - 1)
    seen = bones_world(rig, body)
    assert bpy.ops.kimodo.add_target(kind='POSE') == {'FINISHED'}
    pose = targets.all_targets(scene, rig)[0]
    check(pose.kimodo_target.frame == start + 89, f"frame outside the clip becomes its end ({pose.kimodo_target.frame})")
    off = np.abs(bones_world(pose, body) - seen).max()
    check(off < 1e-3, f"ghost shows the same pose as the rig (max {off * 1000:.2f} mm)")

    # Move the character, raise a hand with its handle, then turn the whole ghost.
    pose.kimodo_target.frame = int(start) + 60
    pose.matrix_world = Matrix.Translation((0.3, 0.5, 0)) @ pose.matrix_world
    grip = targets.handles(pose)
    bpy.context.view_layer.update()
    grip["RightHand"].matrix_world = Matrix.Translation((0, 0, 0.35)) @ grip["RightHand"].matrix_world
    want = bones_world(pose, body)
    d = float(np.linalg.norm(want[3] - np.array(grip["RightHand"].matrix_world.translation)))
    check(d < 0.02, f"the arm follows the handle ({d * 1000:.1f} mm)")
    check(np.abs(want[[4, 5]] - seen[[4, 5]] - [0.3, 0.5, 0]).max() < 1e-3, "other limbs stay put")

    scene.frame_set(int(start) + 80)
    assert bpy.ops.kimodo.add_target(kind='LIMBS') == {'FINISHED'}
    limb = [g for g in targets.all_targets(scene, rig) if g != pose][0]
    check(limb.kimodo_target.frame == start + 80 and set(limb.kimodo_target.limbs) == {'RightHand'},
          "limb target is made at the playhead")
    limb.matrix_world = Matrix.Translation((0.4, 0.6, 0)) @ limb.matrix_world
    limb.kimodo_target.limbs = {'LeftHand', 'RightFoot'}
    shown = {k for k, h in targets.handles(limb).items() if not h.hide_viewport}
    check(shown == {'Hips', 'LeftHand', 'RightFoot'}, "only the handles that count are shown")
    want2 = bones_world(limb, body)
    limb.kimodo_target.hidden = True  # hidden targets still count
    check(all(o.hide_viewport for o in limb.children_recursive), "hiding a target hides its handles")
    old = targets.create(bpy.context, rig, 'POSE', set(), int(start) - 30)

    r = run_generate("A person reaches two targets", seed=6)
    check([(t["frame"], t["limbs"]) for t in r["targets"]] == [(60, None), (80, ["LeftHand", "RightFoot"])],
          f"the targets inside the clip are used {r['targets']}")
    check(limb.hide_viewport and all(o.hide_viewport for o in limb.children_recursive), "hidden target stays hidden")
    limb.kimodo_target.hidden = False
    shown = {k for k, h in targets.handles(limb).items() if not h.hide_viewport}
    check(shown == {'Hips', 'LeftHand', 'RightFoot'}, "showing it again shows the same handles")
    got = bones_world(rig, body, start + 60)
    err = np.linalg.norm(got - want, axis=1)
    check(err.max() < 0.03, f"whole pose reached (max {err.max() * 100:.1f} cm)")
    got = bones_world(rig, body, start + 80)
    err = np.linalg.norm(got - want2, axis=1)[[2, 5]]
    check(err.max() < 0.03, f"left hand and right foot reached (max {err.max() * 100:.1f} cm)")

    print("target on a path")
    assert bpy.ops.kimodo.new_path() == {'FINISHED'}
    start = operators.next_start(scene)
    scene.frame_set(int(start) + 45)
    assert bpy.ops.kimodo.add_target(kind='POSE') == {'FINISHED'}
    ghost = targets.all_targets(scene, rig)[-1]
    from kimodo_anim import path
    spot, along = path.point_at(s.path, 45 / 89)
    d = float((targets.hips(ghost).xy - Vector(spot[:2])).length)
    face = targets._facing(ghost).normalized().dot(Vector(along).normalized())
    check(d < 1e-3 and face > 0.99, f"new target stands on the path, facing along it ({d * 100:.1f} cm, {face:.2f})")
    want = bones_world(ghost, body)
    r = run_generate("A person walks through a pose", seed=7)
    err = np.linalg.norm(bones_world(rig, body, start + 45) - want, axis=1).max()
    check(err < 0.03 and r["path"]["mean_error"] < 0.1, f"pose reached on the path (max {err * 100:.1f} cm, {r['path']})")

    whole_body_handles(scene, rig, body)

    twin = targets.create(bpy.context, rig, 'POSE', set(), int(operators.next_start(scene)) + 5)
    targets.create(bpy.context, rig, 'POSE', set(), twin.kimodo_target.frame)
    try:
        res = bpy.ops.kimodo.generate()
    except RuntimeError as exc:
        res = str(exc)
    check("same time" in str(res), "two targets at one time reported cleanly")
    n = len(bpy.data.objects)
    kids = len(twin.children_recursive)
    assert bpy.ops.kimodo.remove_target(name=twin.name) == {'FINISHED'}
    check(len(bpy.data.objects) == n - kids - 1, "removing a target removes its handles")
    for g in targets.all_targets(scene, rig):
        targets.remove(g)


def render_previews(rig, folder):
    """Stick figure (curve tubes) rendered with Workbench at a few frames."""
    os.makedirs(folder, exist_ok=True)
    scene = bpy.context.scene
    for o in list(scene.objects):
        if o.type == 'MESH':
            o.hide_render = True
    cam = scene.camera
    cam.location = (5.5, -7.5, 2.4)
    cam.rotation_euler = (np.radians(80), 0, np.radians(36))
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x, scene.render.resolution_y = 640, 480
    scene.display.shading.color_type = 'OBJECT'
    bpy.ops.mesh.primitive_plane_add(size=20)
    bpy.context.active_object.color = (0.6, 0.6, 0.6, 1)
    paths = []
    end = int(max(s.frame_end for t in rig.animation_data.nla_tracks for s in t.strips))
    for f in np.linspace(1, end, 6).astype(int):
        scene.frame_set(int(f))
        ev = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
        cu = bpy.data.curves.new(f"stick{f}", 'CURVE')
        cu.dimensions = '3D'
        cu.bevel_depth = 0.02
        for pb in ev.pose.bones:
            sp = cu.splines.new('POLY')
            sp.points.add(1)
            for i, p in enumerate((pb.head, pb.tail)):
                w = ev.matrix_world @ p
                sp.points[i].co = (w.x, w.y, w.z, 1)
        ob = bpy.data.objects.new(f"stick{f}", cu)
        ob.color = (0.9, 0.35, 0.1, 1)
        scene.collection.objects.link(ob)
        scene.render.filepath = os.path.join(folder, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        paths.append(scene.render.filepath)
        bpy.data.objects.remove(ob)
    print("rendered:", paths)


def turned(a, b):
    """Degrees between two rotations."""
    d = math.degrees(a.rotation_difference(b).angle)
    return min(d, 360.0 - d)


def whole_body_handles(scene, rig, body):
    """Crouch, bow, look aside and point an elbow and a knee, all with handles."""
    from mathutils import Matrix

    from kimodo_anim import operators, targets
    print("handles for the whole body")
    s = scene.kimodo
    s.use_path = False
    start = operators.next_start(scene)
    scene.frame_set(int(start) - 1)
    names = [b.name for b in rig.data.bones if b.name != "Root"]
    seen = bones_world(rig, names)
    scene.frame_set(int(start) - 1)
    ghost = targets.create(bpy.context, rig, 'POSE', set(), int(start) + 60)
    off = np.abs(bones_world(ghost, names) - seen).max()
    check(off < 1e-3, f"new handles do not change the pose (max {off * 1000:.2f} mm)")
    grip = targets.handles(ghost)
    check(set(grip) == {*targets.PARTS, *targets.BENDS}, f"all {len(grip)} handles are there")

    def rot(bone):
        return (ghost.matrix_world @ ghost.pose.bones[bone].matrix).to_quaternion()

    def reset():
        for h in grip.values():
            h.matrix_basis.identity()
        bpy.context.view_layer.update()

    def move(part, offset):
        grip[part].matrix_world = Matrix.Translation(offset) @ grip[part].matrix_world
        bpy.context.view_layer.update()

    def turn(part, axis, degrees):
        m = grip[part].matrix_world
        grip[part].matrix_world = (Matrix.Translation(m.translation) @ Matrix.Rotation(math.radians(degrees), 4, axis)
                                   @ Matrix.Translation(-m.translation) @ m)
        bpy.context.view_layer.update()

    def bend_error(part):
        """Degrees between the elbow or knee and its ball, seen along the limb."""
        end = ghost.pose.bones[targets.part_bone(ghost, targets.LIMBS[targets.BENDS.index(part)])]
        a, joint, b = (ghost.matrix_world @ x.head for x in (end.parent.parent, end.parent, end))
        line = (b - a).normalized()
        out, ball = (v - line * v.dot(line) for v in (joint - a, grip[part].matrix_world.translation - a))
        return math.degrees(out.angle(ball))

    old = {n: rot(n) for n in ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")}
    now = bones_world(ghost, body)
    turn('Hips', 'Z', 40)
    got = [turned(old[n], rot(n)) for n in old]
    check(max(got) < 40.5 and min(got) > 39.5, f"turning the hips turns the body as one ({min(got):.1f} to {max(got):.1f} deg)")
    reset()
    turn('Chest', 'X', 30)
    got = [round(turned(old[n], rot(n))) for n in ("Spine1", "Spine2", "Chest", "Head")]
    check(got == [10, 20, 30, 30], f"turning the chest shares the bend over the spine {got}")
    reset()
    turn('Head', 'Z', 30)
    got = [round(turned(old[n], rot(n))) for n in ("Chest", "Neck1", "Neck2", "Head")]
    check(got == [0, 10, 20, 30], f"turning the head shares the bend over the neck {got}")
    reset()
    move('Chest', (0.1, 0, 0))
    check(turned(old["Chest"], rot("Chest")) > 10, "moving the chest leans it")
    reset()
    worst = pinned = 0.0
    for part in targets.BENDS:
        for offset in ((0.3, 0, 0), (-0.3, 0, 0.1), (0, 0.3, 0.1), (0, 0, 0.3)):
            move(part, offset)
            worst = max(worst, bend_error(part))
            pinned = max(pinned, np.abs(bones_world(ghost, body) - now)[2:6].max())
            reset()
    check(worst < 1.0 and pinned < 1e-3, f"elbows and knees point to their balls ({worst:.2f} deg off), hands and feet stay")
    off = np.abs(bones_world(ghost, names) - seen).max()
    check(off < 1e-3, "clearing the handles restores the pose")

    move('Hips', (0.05, 0, -0.25))
    turn('Hips', 'Z', 20)
    turn('Chest', 'X', 25)
    turn('Head', 'Z', 35)
    move('LeftElbow', (0, 0, 0.3))
    move('RightKnee', (0.2, 0, 0))
    want, look = bones_world(ghost, names), rot("Head")
    drop = 100 * (want[names.index("Hips")] - seen[names.index("Hips")])[2]
    slid = np.abs(bones_world(ghost, body) - now)[4:6].max()
    check(abs(drop + 25) < 0.1 and slid < 1e-3, f"the hips go down {-drop:.0f} cm and the feet stay")
    run_generate("A person crouches and looks aside", seed=8)
    err = np.linalg.norm(bones_world(rig, names, start + 60) - want, axis=1).max()
    scene.frame_set(int(start) + 60)
    off = turned(look, (rig.matrix_world @ rig.pose.bones["Head"].matrix).to_quaternion())
    check(err < 0.03 and off < 2.0, f"the clip reaches the whole pose (max {err * 100:.1f} cm, head {off:.1f} deg off)")
    targets.remove(ghost)


def stand_up(scene, rig):
    """After a clip that ends on the floor, Stand Up sets up a clip that ends standing."""
    from kimodo_anim import nla, operators, path, targets
    print("standing up from the floor (rig still moved and rotated)")
    s = scene.kimodo
    s.use_path, s.placement, s.continue_motion = False, 'APPEND', True
    for g in targets.all_targets(scene, rig):
        targets.remove(g)
    check(not operators.starts_on_floor(scene), "a standing character is not on the floor")
    check('CANCELLED' in stand_up_result(), "Stand Up refuses when the character is standing")

    # Flatten the pose the next clip continues from, as if the character had fallen.
    action = nla.previous_strip(rig, operators.next_start(scene)).action
    saved = action[nla.TAIL_KEY]
    tail = json.loads(saved)
    tail["posed_joints"][1::3] = [y * 0.12 for y in tail["posed_joints"][1::3]]
    action[nla.TAIL_KEY] = json.dumps(tail)
    try:
        check(operators.starts_on_floor(scene), "a lying character is on the floor")
        s.continue_motion = False
        check(not operators.starts_on_floor(scene), "without Continue Motion the floor does not matter")
        s.continue_motion = True
        s.duration, s.prompt = 10.0, "A person jumps"
        check(stand_up_result() == {'FINISHED'}, f"Stand Up runs ({operators_message()})")
        ghosts = operators.clip_targets(scene)
        check(len(ghosts) == 1 and targets.gets_up(rig, ghosts), "a standing ghost is in the next clip")
        check(s.prompt == operators.GET_UP_PROMPT and s.duration == operators.GET_UP_SECONDS,
              "prompt and length are filled in")
        ghost = ghosts[0]
        spot, forward = path.character_start(rig, tail)
        at = targets.hips(ghost)
        check(math.hypot(at.x - spot.x, at.y - spot.y) < 1e-3, "it stands where the character lies")
        check(targets._facing(ghost).angle(forward) < 0.01, "it faces the same way")
        bones = {n: ghost.matrix_world @ ghost.pose.bones[targets.part_bone(ghost, n)].head for n in targets.PARTS}
        check(all(bones[n].z < at.z and abs((bones[n] - at).to_2d().length) < 0.45 for n in ("LeftHand", "RightHand")),
              "its arms hang down")
        check(abs(at.z - (rig.matrix_world @ rig.data.bones[targets.part_bone(rig, 'Hips')].head_local).z) < 1e-3,
              "it stands on the rig's floor")
        want = bones_world(ghost, list(b.name for b in rig.data.bones if b.name != "Root"))
        result = run_generate(s.prompt, seed=5)
        got = result["targets"]
        check(got and got[0]["error"] < 0.05, f"the clip reaches it {got}")
        names = [b.name for b in rig.data.bones if b.name != "Root"]
        off = np.linalg.norm(bones_world(rig, names, ghost.kimodo_target.frame) - want, axis=-1).max()
        check(off < 0.08, f"the character stands like the ghost (max {off * 100:.1f} cm off)")
        check(not operators.starts_on_floor(scene), "the clip after that starts standing")
    finally:
        action[nla.TAIL_KEY] = saved
        for g in targets.all_targets(scene, rig):
            targets.remove(g)


def stand_up_result():
    try:
        return bpy.ops.kimodo.stand_up()
    except RuntimeError:  # an error report raises in scripts
        return {'CANCELLED'}


def rephrase_prompt(scene, rig):
    """Rephrase Prompt fills in the prompt and length, keeps later clips, and can be taken back."""
    from kimodo_anim import client, operators, targets
    print("rephrasing the prompt")
    if "rephrase" not in client.health(URL)["features"]:
        print("  skipped: the Llama model is not downloaded")
        return
    s = scene.kimodo

    def run(prompt, path="/rephrase"):
        s.prompt = prompt
        assert bpy.ops.kimodo.rephrase() == {'FINISHED'}
        job = operators.STATE.job
        job.thread.join(120)
        assert not job.thread.is_alive(), "rephrasing timed out"
        operators.poll_job(job)
        return job

    strips = sum(len(t.strips) for t in rig.animation_data.nla_tracks)
    s.use_path, s.duration = False, 7.0
    job = run("walks forward then sits down")
    check(job.error is None, f"the server answers ({job.error}) in {job.elapsed:.1f}s")
    clips = operators.next_clips(s)
    check(s.prompt.startswith("A person walk") and len(clips) == 1 and "sit" in clips[0][0],
          f"two actions become two clips: {s.prompt!r}, {clips}")
    check(2.0 <= s.duration < 7.0, f"the length is set ({s.duration:.1f} s)")
    check(sum(len(t.strips) for t in rig.animation_data.nla_tracks) == strips, "nothing is generated yet")
    check(bpy.ops.kimodo.next_clip(index=0) == {'FINISHED'} and s.prompt == clips[0][0]
          and s.duration == clips[0][1] and not operators.next_clips(s), "the second clip can be picked")

    s.duration = 7.0
    run("jumps")
    check(s.prompt != "jumps" and not operators.next_clips(s), f"one action stays one clip: {s.prompt!r}")
    bpy.ops.kimodo.rephrase_undo()
    check(s.prompt == "jumps" and s.duration == 7.0 and not s.prompt_before, "my own prompt comes back")

    assert bpy.ops.kimodo.add_target(kind='POSE') == {'FINISHED'}
    run("jumps")
    check(s.duration == 7.0, "the length stays when a target was placed for it")
    for g in targets.all_targets(scene, rig):
        targets.remove(g)

    # A server from before this feature answers with "Unknown endpoint".
    job = client.GenerationJob(URL, {"prompt": "x"}, {"scene": scene.name, "prompt": "x"}, path="/rephrase")
    job.error, job.done = "Server error 404: Unknown endpoint /rephrase", True
    operators.STATE.job = job
    operators.poll_job(job)
    check("older version" in operators.STATE.message and operators.STATE.job is None, "an old server is explained")
    s.next_clips = "broken"
    check(operators.next_clips(s) == [], "a damaged list is ignored")
    s.next_clips = ""


def mixamo_character(scene):
    """A Mixamo skeleton the way its FBX files import: Y-up, centimeters, here with the arms 35 degrees down."""
    down = math.radians(35)
    side = {"Shoulder": (0.05, 0.03, 1.42), "Arm": (0.17, 0.04, 1.42), "UpLeg": (0.1, 0.0, 0.9), "Leg": (0.1, 0.0, 0.5),
            "Foot": (0.1, 0.02, 0.12), "ToeBase": (0.1, -0.09, 0.02), "Toe_End": (0.1, -0.17, 0.02)}
    for name, reach in (("ForeArm", 0.26), ("Hand", 0.5), ("HandMiddle1", 0.6), ("HandMiddle2", 0.64)):
        side[name] = (0.17 + reach * math.cos(down), 0.04, 1.42 - reach * math.sin(down))
    joints = [("Hips", None, (0, 0, 0.96)), ("Spine", "Hips", (0, 0, 1.06)), ("Spine1", "Spine", (0, 0, 1.18)),
              ("Spine2", "Spine1", (0, 0.01, 1.3)), ("Neck", "Spine2", (0, 0.03, 1.47)),
              ("Head", "Neck", (0, 0.02, 1.56)), ("HeadTop_End", "Head", (0, 0.02, 1.76))]
    chains = (("Spine2", "Shoulder", "Arm", "ForeArm", "Hand", "HandMiddle1", "HandMiddle2"),
              ("Hips", "UpLeg", "Leg", "Foot", "ToeBase", "Toe_End"))
    for s, sign in (("Left", 1), ("Right", -1)):
        for first, *rest in chains:
            for above, name in zip([first] + [s + n for n in rest], rest):
                x, y, z = side[name]
                joints.append((s + name, above, (sign * x, y, z)))
    obj = bpy.data.objects.new("Mixamo", bpy.data.armatures.new("Mixamo"))
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bones = {}
    for name, above, (x, y, z) in joints:
        b = bones[name] = obj.data.edit_bones.new("mixamorig1:" + name)
        b.head = (100 * x, 100 * z, -100 * y)
        b.tail = b.head + type(b.head)((0, 5, 0))
        b.roll = 0.4  # the result must not depend on it
        if above:
            b.parent = bones[above]
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.rotation_euler = (math.pi / 2, 0, 0)
    obj.scale = (0.01, 0.01, 0.01)
    obj.location = (3, 1, 0)
    return obj


def retarget_character(scene, rig):
    print("retarget to a character")
    from kimodo_anim import nla, operators, retarget
    s = scene.kimodo
    check(retarget.kind_of(rig) is None and retarget.find_character(bpy.context) is None, "a Kimodo rig is not a character")
    try:
        res = bpy.ops.kimodo.retarget()
    except RuntimeError as exc:
        res = str(exc)
    check("Pick the character" in str(res), "missing character reported cleanly")

    obj = mixamo_character(scene)
    before = bpy.data.actions.new("Made by hand")
    obj.animation_data_create().action = before
    frame = scene.frame_current
    assert bpy.ops.kimodo.retarget() == {'FINISHED'}, operators.STATE.message
    action = obj.animation_data.action
    check(s.character == obj and action.name.startswith("Mixamo - "), f"new Action on the character ('{action.name}')")
    check(before.use_fake_user and scene.frame_current == frame, "old Action kept, playhead not moved")
    strips = [x for _, x in nla.all_strips(rig)]
    first, last = min(x.frame_start for x in strips), max(x.frame_end for x in strips)
    check(abs(action.frame_range[0] - first) < 1 and abs(action.frame_range[1] - last) < 1,
          f"covers all {len(strips)} strips (frames {action.frame_range[0]:.0f} to {action.frame_range[1]:.0f})")

    compare(scene, rig, obj, lambda n: "mixamorig1:" + n, 0.1)

    assert bpy.ops.kimodo.retarget() == {'FINISHED'}
    check(obj.animation_data.action != action and action.name in bpy.data.actions, "a second click keeps the first Action")
    bpy.data.objects.remove(obj)
    retarget_rigify(scene, rig)


def retarget_rigify(scene, rig):
    print("retarget to a Rigify rig, FK and IK")
    import addon_utils
    from kimodo_anim import retarget
    s = scene.kimodo
    addon_utils.enable("rigify", default_set=True)  # it needs its preferences
    bpy.ops.object.armature_human_metarig_add()
    meta = bpy.context.object
    bpy.ops.pose.rigify_generate()
    obj = next(o for o in scene.objects if o.type == 'ARMATURE' and "torso" in o.data.bones)
    bpy.data.objects.remove(meta)
    check(retarget.kind_of(obj) == 'RIGIFY', "generated Rigify rig recognised")
    s.character = obj

    def part_bone(n):
        side = n.startswith("Left") and ".L" or ".R"
        name = n.replace("Left", "").replace("Right", "")
        return "ORG-" + {"Arm": "upper_arm", "ForeArm": "forearm", "Hand": "hand", "UpLeg": "thigh", "Leg": "shin",
                         "Foot": "foot", "ToeBase": "toe"}[name] + side
    for mode, limit in (("FK", 0.1), ("IK", 15.0)):
        s.arm_controls = s.leg_controls = mode
        assert bpy.ops.kimodo.retarget() == {'FINISHED'}
        action = obj.animation_data.action
        check(action.name.startswith("Rigify - "), f"{mode}: new Action ('{action.name}')")
        compare(scene, rig, obj, part_bone, limit, mode + ": ")
        on = {p: obj.pose.bones[p]["IK_FK"] for p in ("upper_arm_parent.L", "thigh_parent.R")}
        check(all(v == (mode == "FK") for v in on.values()), f"{mode}: limbs switched to {mode}")
    s.arm_controls = s.leg_controls = 'FK'
    s.character = None
    bpy.data.objects.remove(obj)


def compare(scene, rig, obj, bone_name, arm_limit, label=""):
    """Check what plays on the character, after all its constraints, against the Kimodo rig."""
    from kimodo_anim import retarget
    action = obj.animation_data.action

    def joints(ob, names):
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = np.array(ev.matrix_world)
        return {n: m[:3, :3] @ np.array(ev.pose.bones[b].head) + m[:3, 3] for n, b in names.items()}
    arms = [("Left" + a, "Left" + b) for a, b in (("Arm", "ForeArm"), ("ForeArm", "Hand"))]
    arms += [(a.replace("Left", "Right"), b.replace("Left", "Right")) for a, b in arms]
    legs = [(f"{x}UpLeg", f"{x}Leg") for x in ("Left", "Right")] + [(f"{x}Leg", f"{x}Foot") for x in ("Left", "Right")]
    names = {n for pair in arms + legs for n in pair} | {"LeftToeBase", "RightToeBase"}
    turn_back = np.array(rig.matrix_world.to_3x3().normalized())
    # An IK elbow eases to its natural side while the arm is almost straight (the mock's wave bends it
    # sideways, which real elbows cannot do). Once it is clearly bent, it must match.
    worst = {"arms": 0.0, "legs": 0.0, "bent arms": 0.0}
    slides = []
    last_feet = None
    for f in range(int(action.frame_range[0]), int(action.frame_range[1]) + 1):
        scene.frame_set(f)
        src = joints(rig, {n: retarget.SOURCE[n] for n in names})
        dst = joints(obj, {n: bone_name(n) for n in names})
        for key, pairs in (("arms", arms), ("legs", legs)):
            for a, b in pairs:
                u = turn_back.T @ (src[b] - src[a])
                v = dst[b] - dst[a]
                cos = np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
                off = math.degrees(math.acos(min(1.0, cos)))
                worst[key] = max(worst[key], off)
                if key == "arms":
                    side = a.replace("ForeArm", "").replace("Arm", "")
                    upper = src[f"{side}ForeArm"] - src[f"{side}Arm"]
                    lower = src[f"{side}Hand"] - src[f"{side}ForeArm"]
                    cos = np.dot(upper, lower) / np.linalg.norm(upper) / np.linalg.norm(lower)
                    if cos < math.cos(math.radians(35)):
                        worst["bent arms"] = max(worst["bent arms"], off)
        feet = [(src[n], dst[n]) for n in ("LeftToeBase", "RightToeBase")]
        if last_feet:
            slides += [np.linalg.norm(b[1] - a[1]) for a, b in zip(last_feet, feet)
                       if np.linalg.norm(b[0] - a[0]) < 0.002 and b[0][2] < 0.05]
        last_feet = feet
    check(worst["arms"] < arm_limit, f"{label}arms point the same way ({worst['arms']:.3f} degrees off)")
    check(0.0 < worst["bent arms"] < min(1.0, arm_limit),
          f"{label}bent elbows match ({worst['bent arms']:.3f} degrees off)")
    check(worst["legs"] < 25.0, f"{label}legs stay close to the source ({worst['legs']:.1f} degrees at most)")
    check(len(slides) > 20 and max(slides) < 0.004,
          f"{label}planted feet stay in place ({max(slides, default=0) * 1000:.1f} mm per frame at most, "
          f"{len(slides)} checked)")


def cancelling(scene, rig):
    """Cancel stops the work on the server, and the next clip can be made right away."""
    from kimodo_anim import client, operators
    print("cancelling")
    s = scene.kimodo

    def strips():
        return sum(len(t.strips) for t in rig.animation_data.nla_tracks)

    def cancel(op, wait, limit):
        assert op() == {'FINISHED'}
        job = operators.STATE.job
        time.sleep(wait)
        check(not job.done, "the server is still working")
        assert bpy.ops.kimodo.cancel() == {'FINISHED'}
        t = time.time()
        job.thread.join(60)
        took = time.time() - t
        check(job.done and "Cancelled" in (job.error or "") and took < limit,
              f"it stops {took:.2f}s after Cancel ({job.error})")
        operators.poll_cancel(job)
        check("has stopped" in operators.STATE.message, "the panel says so")
        check(not client.health(URL)["busy"], "the server is free again")

    before = strips()
    s.prompt, s.duration, s.steps = "A person walks", 10.0, 1000
    cancel(bpy.ops.kimodo.generate, 2.0 if REAL else 0.3, 2.0 if REAL else 0.5)
    check(strips() == before, "nothing was added")
    if REAL and "rephrase" in client.health(URL)["features"]:
        s.prompt = "walks forward, then sits down, then waves"
        cancel(bpy.ops.kimodo.rephrase, 2.0, 2.0)
        check(s.prompt.startswith("walks"), "my prompt stays")
    s.duration, s.steps = 2.0, 20
    run_generate("A person walks", seed=3)
    check(strips() == before + 1, "the next clip works")
    s.steps = 100

    # Cancel can overtake the request it belongs to.
    job = client.GenerationJob(URL, {"prompt": "A person walks", "duration": 2.0}, {})
    job._cancel()
    job.start().thread.join(60)
    check(job.cancel_error is None and "Cancelled" in (job.error or ""), "a cancel that arrives first counts too")

    # A server from before this feature.
    job.cancel_error = "Server error 404: Unknown endpoint /cancel"
    operators.set_message(operators.STOPPING)
    operators.poll_cancel(job)
    check("older version" in operators.STATE.message, "an old server is explained")


def start_server_button():
    """The Start Server button, with a .bat in a folder with an awkward name, on a port of its own."""
    from kimodo_anim import client, operators, prefs
    print("start server")
    port = PORT + 1
    url = f"http://127.0.0.1:{port}"
    folder = tempfile.mkdtemp(prefix="kimodo (a) & b ")
    script, flag = os.path.join(folder, "start it.bat"), os.path.join(folder, "started.txt")
    defaults = prefs._Defaults

    def write(line):
        with open(script, "w") as f:
            f.write(f'@echo off\necho x>>"%~dp0started.txt"\n{line}\n')

    def starts():
        return len(open(flag).readlines()) if os.path.exists(flag) else 0

    def click():
        try:
            return bpy.ops.kimodo.start_server()
        except RuntimeError:  # background mode turns operator error reports into exceptions
            return {'CANCELLED'}

    def finish():
        start = operators.STATE.starting
        start.thread.join(60)
        operators.poll_start(start)
        return start

    old = defaults.server_url, defaults.server_bat, defaults.api_key
    started = None
    try:
        defaults.server_bat = ""
        check(click() == {'CANCELLED'} and "preferences" in operators.STATE.message, "no .bat set is explained")
        defaults.server_bat = os.path.join(folder, "missing.bat")
        check(click() == {'CANCELLED'} and "does not exist" in operators.STATE.message, "a missing .bat is explained")

        write("exit /b 1")
        defaults.server_bat, defaults.server_url = script, url
        check(click() == {'FINISHED'} and not bpy.ops.kimodo.start_server.poll(), "cannot start twice at once")
        finish()
        check("window closed" in operators.STATE.message and operators.STATE.server is None,
              f"a server that fails is reported ({operators.STATE.message})")

        defaults.api_key = "secret"
        write(f'"{sys.executable}" "{os.path.join(ROOT, "server", "kimodo_server.py")}" --mock %*')
        assert click() == {'FINISHED'}
        started = finish()
        check((operators.STATE.server or {}).get("engine") == "mock" and "Connected" in operators.STATE.message,
              f"server started on port {port} ({operators.STATE.message}, {started.elapsed:.1f}s)")
        try:
            client.health(url, api_key="wrong")
            check(False, "the started server uses the API key")
        except client.ServerError as exc:
            check("401" in str(exc), "the started server uses the API key")

        before = starts()
        assert click() == {'FINISHED'}
        again = finish()
        check(again.process is None and starts() == before and operators.STATE.server is not None,
              "a running server is not started again")
    finally:
        if started is not None and started.process is not None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(started.process.pid)], capture_output=True)
        defaults.server_url, defaults.server_bat, defaults.api_key = old

    job = client.GenerationJob(url, {}, {"prompt": "x"}).start()
    job.thread.join(60)
    operators.STATE.job = job
    operators.poll_job(job)
    check(operators.STATE.server is None, "the button comes back when the server is gone")


def operators_message():
    from kimodo_anim import operators
    return operators.STATE.message


def main():
    if REAL:
        cmd = [os.path.join(ROOT, "server", ".venv", "Scripts", "python.exe"),
               os.path.join(ROOT, "tests", "blank_text.py"), "serve", "--port", str(PORT)]
    else:
        cmd = [sys.executable, os.path.join(ROOT, "server", "kimodo_server.py"), "--mock",
               "--port", str(PORT), "--mock-delay", "0.1"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    # A file, not a pipe: nobody reads a pipe while the test runs, and a full one blocks the server.
    log = tempfile.TemporaryFile()
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        info = wait_for_server(server)
        print("server:", info)

        import kimodo_anim
        from kimodo_anim import nla
        from kimodo_anim.bvh import parse_bvh
        kimodo_anim.register()

        scene = bpy.context.scene
        scene.render.fps, scene.render.fps_base = 30, 1.0
        scene.frame_start, scene.frame_end = 1, 10

        print("spawn rig")
        assert bpy.ops.kimodo.spawn_rig() == {'FINISHED'}
        rig = scene.kimodo.rig
        n_bones = 78 if REAL else 30  # Kimodo: 77 SOMA joints plus the BVH "Root"
        check(rig is not None and len(rig.data.bones) == n_bones,
              f"rig has {n_bones} bones (got {len(rig.data.bones) if rig else 0})")
        heights = [(rig.matrix_world @ b.head_local).z for b in rig.data.bones]
        check(1.3 < max(heights) < 2.2, f"rig is human sized (top joint {max(heights):.2f} m)")

        from kimodo_anim.body import find_body
        body = find_body(rig)
        check(body is not None and body.parent == rig, f"body spawned ({operators_message()})")

        print("generate clip 1 (30 fps scene)")
        p1 = "A person walks forward"
        r1 = run_generate(p1, duration=3.0, seed=1, placement='APPEND', continue_motion=True)
        strips = [s for _, s in nla.all_strips(rig)]
        check(len(strips) == 1 and strips[0].name == p1, "strip 1 named after prompt")
        check(p1 in bpy.data.actions and bpy.data.actions[p1].get("kimodo_prompt") == p1,
              "action named after prompt and tagged")
        s1 = strips[0]
        check(abs(s1.frame_start - 1) < 1e-6, f"strip 1 starts at frame 1 (got {s1.frame_start})")
        b1 = parse_bvh(r1["bvh"])
        ep, er = pose_error(rig, b1, s1, 30.0)
        check(ep < 1e-3 and er < 1e-3, f"clip 1 pose matches BVH (pos {ep:.2e} m, rot {er:.2e})")

        err, tall = body_error(rig, b1, s1)
        check(err < 1e-3, f"body follows the bones (max {err * 1000:.2f} mm off, {tall:.2f} m tall)")
        bpy.data.objects.remove(body)
        assert bpy.ops.kimodo.add_body() == {'FINISHED'}
        check(body_error(rig, b1, s1)[0] < 1e-3, "body can be added to an existing rig")

        print("generate clip 2, continuing")
        p2 = "A person keeps walking and waves with the right hand"
        r2 = run_generate(p2, duration=2.0, seed=2, post_process=True)
        strips = sorted((s for _, s in nla.all_strips(rig)), key=lambda s: s.frame_start)
        check(len(strips) == 2 and strips[1].name == p2, "strip 2 named after prompt")
        s2 = strips[1]
        check(abs(s2.frame_start - (s1.frame_end + 1)) < 1e-3,
              f"strip 2 starts right after strip 1 ({s1.frame_end} -> {s2.frame_start})")
        check(len({t.name for t, _ in nla.all_strips(rig)}) == 1, "both strips share one Kimodo track")
        b2 = parse_bvh(r2["bvh"])
        ep, er = pose_error(rig, b2, s2, 30.0)
        check(ep < 1e-3 and er < 1e-3, f"clip 2 pose matches BVH (pos {ep:.2e} m, rot {er:.2e})")
        h_end = hips_world(rig, s1.frame_end)
        h_start = hips_world(rig, s2.frame_start)
        gap = float(np.linalg.norm((h_end - h_start)[:2]))
        check(gap < 0.08, f"clip 2 continues from clip 1 (ground gap {gap:.3f} m)")
        if not REAL:  # blank text gives no particular direction
            check(h_start[1] < -1.0, f"character walked toward -Y (front view): hips y = {h_start[1]:.2f}")

        moves = [hips_world(rig, f) for f in np.linspace(s1.frame_start, s2.frame_end, 12)]
        want = b1.evaluate()[1][-1, b1.names.index("Hips")] * float(rig["kimodo_scale"])
        got = hips_world(rig, s1.frame_end)
        check(np.linalg.norm(got - [want[0], -want[2], want[1]]) < 1e-3,
              f"hips travel with the motion (range {np.ptp(np.array(moves), axis=0).round(2)} m)")

        print("generate clip 3 without continuation at playhead (24 fps scene)")
        scene.render.fps = 24
        scene.frame_set(200)
        p3 = "A person jumps"
        r3 = run_generate(p3, duration=2.0, seed=3, placement='PLAYHEAD', continue_motion=False)
        s3 = [s for _, s in nla.all_strips(rig) if s.name == p3][0]
        check(abs(s3.frame_start - 200) < 1e-6, "strip 3 placed at the playhead")
        b3 = parse_bvh(r3["bvh"])
        ep, er = pose_error(rig, b3, s3, 24.0)
        check(ep < 2e-3 and er < 2e-3, f"clip 3 matches BVH at 24 fps (pos {ep:.2e} m, rot {er:.2e})")
        check(abs((s3.frame_end - s3.frame_start) - (b3.num_frames - 1) * 0.8) < 1e-3,
              "clip 3 length rescaled from 30 to 24 fps")

        scene.render.fps = 30
        test_paths(rig, scene)
        test_targets(rig, scene)
        stand_up(scene, rig)
        rephrase_prompt(scene, rig)
        retarget_character(scene, rig)
        cancelling(scene, rig)

        print("error handling")
        scene.kimodo.family = 'smplx'
        try:
            res = bpy.ops.kimodo.spawn_rig()
        except RuntimeError as exc:
            res = str(exc)
        check(("not downloaded" if REAL else "mock server") in str(res) and scene.kimodo.rig == rig,
              "SMPL-X without its model reported cleanly")
        scene.kimodo.family = 'soma'
        from kimodo_anim import operators, prefs
        prefs._Defaults.server_url = "http://127.0.0.1:1"
        try:
            res = bpy.ops.kimodo.check_server()
        except RuntimeError:  # background mode turns operator error reports into exceptions
            res = {'CANCELLED'}
        check(res == {'CANCELLED'} and "Cannot reach" in operators.STATE.message,
              "unreachable server reported cleanly")
        prefs._Defaults.server_url = URL
        if os.name == 'nt':
            start_server_button()

        if RENDER_DIR:
            scene.render.fps = 30
            render_previews(rig, RENDER_DIR)

        kimodo_anim.unregister()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
            log.seek(0)
            out = log.read().decode(errors="replace")
        except Exception:
            out = ""
        print("---- server log ----\n" + out[-1500:])

    print("\nRESULT:", "PASS" if not FAILURES else f"FAIL ({len(FAILURES)})")
    for f in FAILURES:
        print("  -", f)
    sys.stdout.flush()
    os._exit(0 if not FAILURES else 1)


try:
    main()
except BaseException:
    traceback.print_exc()
    print("RESULT: FAIL (exception)")
    sys.stdout.flush()
    os._exit(1)  # Blender itself would exit with 0
