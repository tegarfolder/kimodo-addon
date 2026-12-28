r"""GUI smoke test: installed extension + mock server, then a screenshot of the panels.

Run with an isolated profile so your own Blender setup is untouched:
    set BLENDER_USER_RESOURCES=%TEMP%\kimodo_bur
    blender --command extension install-file -r user_default -e dist\kimodo_text_to_animation-0.5.1.zip
    blender --factory-startup --python tests\ui_check.py -- <screenshot.png>
"""

import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request

import addon_utils
import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8798
URL = f"http://127.0.0.1:{PORT}"
MODULE = "bl_ext.user_default.kimodo_text_to_animation"
OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(ROOT, "ui_check.png")

server = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "kimodo_server.py"), "--mock",
                           "--port", str(PORT), "--mock-delay", "1.0"])
for _ in range(100):
    try:
        urllib.request.urlopen(URL + "/health", timeout=1).read()
        break
    except Exception:
        time.sleep(0.2)

addon_utils.enable(MODULE, default_set=True)
prefs = bpy.context.preferences.addons[MODULE].preferences
prefs.server_url = URL
log = {"enabled": MODULE in bpy.context.preferences.addons, "steps": []}


def view3d_override():
    win = bpy.context.window_manager.windows[0]
    for area in win.screen.areas:
        if area.type == 'VIEW_3D':
            region = next(r for r in area.regions if r.type == 'WINDOW')
            return dict(window=win, screen=win.screen, area=area, region=region)


def finish(ok):
    log["ok"] = ok
    with open(os.path.splitext(OUT)[0] + ".json", "w") as f:
        json.dump(log, f, indent=1)
    server.terminate()
    os._exit(0 if ok else 1)


def wait_for_job(next_step):
    from importlib import import_module
    ops = import_module(MODULE + ".operators")

    def tick():
        if ops.STATE.job is None:
            log["steps"].append(ops.STATE.message)
            bpy.app.timers.register(next_step, first_interval=0.5)
            return None
        return 0.3
    return tick


def step_spawn():
    try:
        scene = bpy.context.scene
        scene.render.fps = 30
        with bpy.context.temp_override(**view3d_override()):
            bpy.ops.object.select_all(action='SELECT')
            bpy.ops.object.delete()
            bpy.ops.kimodo.check_server()
            bpy.ops.kimodo.spawn_rig()
        scene.kimodo.prompt = "A person walks forward"
        scene.kimodo.duration = 3.0
        with bpy.context.temp_override(**view3d_override()):
            bpy.ops.kimodo.generate()
        bpy.app.timers.register(wait_for_job(step_second), first_interval=0.3)
    except Exception:
        log["error"] = traceback.format_exc()
        finish(False)


def step_second():
    try:
        scene = bpy.context.scene
        scene.kimodo.prompt = "A person walks along a curve"
        scene.kimodo.duration = 2.5
        with bpy.context.temp_override(**view3d_override()):
            bpy.ops.kimodo.new_path()
            scene.kimodo.path.data.splines[0].bezier_points[1].co.x += 0.8
            bpy.ops.kimodo.generate()
        # Screenshot while the second job runs shows the progress state; take the final one after.
        bpy.app.timers.register(wait_for_job(step_rephrase), first_interval=0.3)
    except Exception:
        log["error"] = traceback.format_exc()
        finish(False)


def step_rephrase():
    try:
        bpy.context.scene.kimodo.prompt = "kicks a ball then sits down then waves"
        with bpy.context.temp_override(**view3d_override()):
            bpy.ops.kimodo.rephrase()
        bpy.app.timers.register(wait_for_job(step_layout), first_interval=0.3)
    except Exception:
        log["error"] = traceback.format_exc()
        finish(False)


def step_layout():
    try:
        bpy.context.preferences.view.ui_scale = 0.75  # fit the whole panel
        win = bpy.context.window_manager.windows[0]
        areas = sorted(win.screen.areas, key=lambda a: a.width * a.height, reverse=True)
        view3d = next(a for a in areas if a.type == 'VIEW_3D')
        # The timeline at the bottom becomes the NLA editor.
        bottom = next(a for a in areas if a.type == 'DOPESHEET_EDITOR')
        bottom.type = 'NLA_EDITOR'
        view3d.spaces.active.show_region_ui = True
        # Scripts cannot switch sidebar tabs (Region.active_panel_category is read-only), so
        # show copies of the Kimodo panels on the default "Item" tab for the screenshot.
        from importlib import import_module
        ui = import_module(MODULE + ".ui")

        class TEST_PT_kimodo(ui.KimodoMainPanel, bpy.types.Panel):
            bl_idname = "TEST_PT_kimodo"
            bl_space_type = 'VIEW_3D'
            bl_category = "Item"
            bl_order = -10

        class TEST_PT_kimodo_lib(ui.KimodoLibraryPanel, bpy.types.Panel):
            bl_idname = "TEST_PT_kimodo_lib"
            bl_space_type = 'VIEW_3D'
            bl_category = "Item"
            bl_options = set()
            bl_order = -9

        bpy.utils.register_class(TEST_PT_kimodo)
        bpy.utils.register_class(TEST_PT_kimodo_lib)
        # Make the NLA editor taller so the strips are readable.
        with bpy.context.temp_override(window=win, area=bottom):
            try:
                bpy.ops.screen.area_move(x=bottom.x + 50, y=bottom.y + bottom.height, delta=220)
            except Exception as exc:
                log["resize_error"] = str(exc)
        scene = bpy.context.scene
        rig = scene.kimodo.rig
        targets = import_module(MODULE + ".targets")
        for kind, side in (('POSE', 1.0), ('LIMBS', 2.0)):  # ghosts beside the character
            bpy.ops.kimodo.add_target(kind=kind)
            ghost = next(g for g in targets.all_targets(scene, rig) if g.kimodo_target.kind == kind)
            ghost.kimodo_target.frame -= int(20 * side)
            spot = targets.hips(ghost)
            targets.place(ghost, (spot.x + side, spot.y))
        scene.frame_set(120)
        scene.kimodo.use_path = True  # it turned itself off; show its settings
        for o in bpy.context.view_layer.objects:
            o.select_set(o.type == 'ARMATURE')
        bpy.context.view_layer.objects.active = rig
        with bpy.context.temp_override(window=win, area=view3d,
                                       region=next(r for r in view3d.regions if r.type == 'WINDOW')):
            bpy.ops.view3d.view_selected()
        with bpy.context.temp_override(window=win, area=bottom,
                                       region=next(r for r in bottom.regions if r.type == 'WINDOW')):
            try:
                bpy.ops.nla.view_all()
            except Exception as exc:
                log["nla_view_error"] = str(exc)
        log["strips"] = [(s.name, s.frame_start, s.frame_end)
                         for t in rig.animation_data.nla_tracks for s in t.strips]
        bpy.app.timers.register(step_screenshot, first_interval=1.5)
    except Exception:
        log["error"] = traceback.format_exc()
        finish(False)


def step_screenshot():
    try:
        win = bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=win):
            bpy.ops.screen.screenshot(filepath=OUT)
        log["screenshot"] = OUT
        finish(True)
    except Exception:
        log["error"] = traceback.format_exc()
        finish(False)


bpy.app.timers.register(step_spawn, first_interval=2.0)
bpy.app.timers.register(lambda: finish(False), first_interval=90.0)
