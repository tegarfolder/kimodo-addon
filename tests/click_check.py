r"""GUI test with simulated mouse and keys: target handles are easy to click, and path points stay
on the floor. Blender ignores your real mouse in this window, and the window stays in the background.

Run with an isolated profile that has the add-on installed (see ui_check.py):
    set BLENDER_USER_RESOURCES=%TEMP%\kimodo_bur
    blender --factory-startup --no-window-focus --enable-event-simulate --python tests\click_check.py -- <screenshot.png>
Uses the real skeleton (blank_text.py) when server\.venv exists, otherwise the mock.
"""

import math
import os
import subprocess
import sys
import time
import traceback
import urllib.request

import addon_utils
import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8796
URL = f"http://127.0.0.1:{PORT}"
M = "bl_ext.user_default.kimodo_text_to_animation"
OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(ROOT, "click_check.png")
VENV = os.path.join(ROOT, "server", ".venv", "Scripts", "python.exe")
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.view.smooth_view = 0
addon_utils.enable(M, default_set=True)
bpy.context.preferences.addons[M].preferences.server_url = URL
cmd = ([VENV, "-W", "ignore", os.path.join(ROOT, "tests", "blank_text.py"), "serve"] if os.path.exists(VENV)
       else [sys.executable, os.path.join(ROOT, "server", "kimodo_server.py"), "--mock"])
server = subprocess.Popen(cmd + ["--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        fails.append(what)


def view():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    return win, area, next(r for r in area.regions if r.type == 'WINDOW')


def look(loc, dist, az, el):
    r3 = view()[1].spaces.active.region_3d
    r3.view_perspective = 'PERSP'
    r3.view_rotation = Euler((math.radians(90 - el), 0, math.radians(az))).to_quaternion()
    r3.view_location, r3.view_distance = loc, dist


def pixel(point):
    _, area, region = view()
    c = location_3d_to_region_2d(region, area.spaces.active.region_3d, point)
    return region.x + c.x, region.y + c.y


def event(kind, value, x, y, **k):
    view()[0].event_simulate(type=kind, value=value, x=int(x), y=int(y), **k)


def click(x, y):
    event('MOUSEMOVE', 'NOTHING', x - 1, y)
    yield 0.02
    event('MOUSEMOVE', 'NOTHING', x, y)
    yield 0.02
    event('LEFTMOUSE', 'PRESS', x, y)
    event('LEFTMOUSE', 'RELEASE', x, y)
    yield 0.3  # shorter counts as a double click


def screen():
    """The window's pixels as an array [y from the bottom, x, rgba]."""
    with bpy.context.temp_override(window=view()[0]):
        bpy.ops.screen.screenshot(filepath=OUT)
    img = bpy.data.images.load(OUT, check_existing=False)
    arr = np.array(img.pixels[:]).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return arr


def picked(x, y):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = None
    yield 0.02
    yield from click(x, y)
    return bpy.context.view_layer.objects.active


def spots(targets, part, grip, turn):
    """Five places on the handle's visible side, as pixels."""
    if part in ('Hips', 'Chest', 'Head'):  # belts: along the side that faces the viewer
        back, right = turn @ Vector((0, 0, 1)), turn @ Vector((1, 0, 0))
        m = grip.matrix_world
        near = [m @ f.center for f in grip.data.polygons if (m.to_3x3() @ f.normal).dot(back) > 0.55
                and (m @ f.center - m.translation).dot(back) > 0]
        near.sort(key=lambda p: p.dot(right))
        return [pixel(near[round(k * (len(near) - 1) / 4)]) for k in range(5)]
    radius = getattr(targets, "BEND_SIZE", 0) if part in getattr(targets, "BENDS", ()) else 0.07
    mid = grip.matrix_world.translation
    cx, cy = pixel(mid)
    r = 0.6 * (pixel(mid + turn @ Vector((radius, 0, 0)))[0] - cx)
    return [(cx + dx * r, cy + dy * r) for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]


def steps():
    from importlib import import_module
    targets, path = import_module(M + ".targets"), import_module(M + ".path")
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/health", timeout=1).read()
            break
        except Exception:
            yield 0.3
    scene = bpy.context.scene
    for o in list(scene.objects):
        bpy.data.objects.remove(o)
    view()[1].spaces.active.show_region_toolbar = False
    bpy.ops.kimodo.spawn_rig()
    rig = scene.kimodo.rig
    # Arms down and one elbow bent: the hand is in front of the body, as in a standing pose.
    for name, angle in (("LeftArm", -1.2), ("RightArm", 1.2)):
        pb = rig.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        rest = pb.bone.matrix_local.to_quaternion()
        pb.rotation_quaternion = rest.inverted() @ Euler((0, -angle, 0)).to_quaternion() @ rest
    yield 0.2
    print(f"clicking handles ({len(rig.data.bones)} bones)")
    bpy.ops.kimodo.add_target(kind='POSE')
    ghost = targets.all_targets(scene, rig)[0]
    grips = targets.handles(ghost)
    yield 0.2
    hit = miss = covered = hard = 0
    # From the side and from above, bones come between the viewer and some handles, and Blender
    # selects what is nearest. Those two views may miss a few times, the others hardly ever.
    for az, el, easy in ((28, 8, True), (-40, 15, True), (160, 10, True), (75, 8, False), (30, 50, False)):
        look(targets.hips(ghost), 5.6, az, el)
        bpy.ops.object.select_all(action='DESELECT')
        yield 0.2
        shot = screen()
        turn = view()[1].spaces.active.region_3d.view_rotation
        for limb, grip in grips.items():
            for sx, sy in spots(targets, limb, grip, turn):
                got = yield from picked(sx, sy)
                if got == grip:
                    hit += 1
                elif got in grips.values() or np.ptp(shot[int(sy), int(sx), :3]) < 0.12:
                    covered += 1  # another handle, or a gray bone instead of the yellow handle, is in front
                else:
                    miss += easy
                    hard += not easy
                    print(f"       missed {limb} at {sx:.0f},{sy:.0f} from {az},{el}: {got.name if got else None}")
    total = hit + miss + hard + covered
    check(miss <= 3, f"clicks on a handle select it ({hit} hit, {covered} where something covers it, {miss} missed)")
    check(hard <= 10, f"few misses from the side and above ({hard} of {2 * total // 5})")
    check(covered < 0.2 * total, "handles are mostly uncovered")

    print("dragging the hips belt down")
    look(targets.hips(ghost), 5.6, 28, 8)
    yield 0.1
    foot = ghost.matrix_world @ ghost.pose.bones["LeftFoot"].head
    high = targets.hips(ghost).copy()
    x, y = spots(targets, 'Hips', grips['Hips'], view()[1].spaces.active.region_3d.view_rotation)[2]
    got = yield from picked(x, y)
    for key in ('G', 'Z'):
        event(key, 'PRESS', x, y)
        event(key, 'RELEASE', x, y)
        yield 0.05
    for i in range(1, 9):
        event('MOUSEMOVE', 'NOTHING', x, y - 6 * i)
        yield 0.03
    event('LEFTMOUSE', 'PRESS', x, y - 48)
    event('LEFTMOUSE', 'RELEASE', x, y - 48)
    yield 0.2
    drop = high.z - targets.hips(ghost).z
    slid = (ghost.matrix_world @ ghost.pose.bones["LeftFoot"].head - foot).length
    check(got == grips['Hips'] and drop > 0.1 and slid < 1e-3, f"the character crouches {drop * 100:.0f} cm, feet stay")
    look(targets.hips(ghost), 4.5, 28, 8)
    yield 0.2
    screen()  # the screenshot to keep
    ghost.matrix_world.translation.x += 1.5
    yield 0.1
    look(targets.hips(ghost), 5.6, 28, 8)
    yield 0.1
    spine = next(n for n in ("Spine2", "Chest", "Spine1") if n in ghost.pose.bones)
    got = yield from picked(*pixel(ghost.matrix_world @ ghost.pose.bones[spine].center))
    check(got == ghost, f"a click on its bones still selects the ghost ({got.name if got else None})")
    targets.remove(ghost)

    print("moving path points")
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.kimodo.new_path()
    curve = scene.kimodo.path
    look(Vector((0, -1.8, 0)), 9, 62, 40)
    yield 0.2
    for index, floor in ((2, False), (1, True)):
        before = curve.matrix_world @ curve.data.splines[0].bezier_points[index].co
        x, y = pixel(before)
        event('MOUSEMOVE', 'NOTHING', x - 40, y)
        yield 0.05
        event('TAB', 'PRESS', x - 40, y)
        event('TAB', 'RELEASE', x - 40, y)
        yield 0.2
        yield from click(x, y)
        event('G', 'PRESS', x, y)
        event('G', 'RELEASE', x, y)
        yield 0.05
        if floor:
            event('Z', 'PRESS', x, y, shift=True)
            event('Z', 'RELEASE', x, y, shift=True)
            yield 0.05
        for i in range(1, 9):
            event('MOUSEMOVE', 'NOTHING', x + 12 * i, y - 10 * i)
            yield 0.03
        event('LEFTMOUSE', 'PRESS', x + 96, y - 80)
        event('LEFTMOUSE', 'RELEASE', x + 96, y - 80)
        yield 0.2
        bpy.ops.object.mode_set(mode='OBJECT')
        yield 0.1
        pts = [curve.matrix_world @ p.co for p in curve.data.splines[0].bezier_points]
        ex, ey = pixel(pts[index])
        moved, off = (pts[index] - before).length, math.hypot(ex - x - 96, ey - y + 80)
        keys = "G, Shift+Z" if floor else "G"
        check(moved > 0.2 and np.ptp([p.z for p in pts]) < 1e-5,
              f"{keys}: the point moved {moved:.2f} m and stayed on the floor, {off:.0f} px from the mouse")
        if floor:
            check(off < 3, "with Shift+Z the point follows the mouse exactly")


run = steps()


def tick():
    try:
        return next(run) or 0.02
    except StopIteration:
        print("RESULT:", "FAIL" if fails else "PASS", flush=True)
    except Exception:
        traceback.print_exc()
        fails.append("exception")
        print("RESULT: FAIL (exception)", flush=True)
    server.terminate()
    os._exit(1 if fails else 0)


bpy.app.timers.register(tick, first_interval=1.5)
