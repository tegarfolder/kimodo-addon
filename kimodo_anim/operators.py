"""Operators: start and check server, spawn rig, generate, cancel, reuse actions."""

from __future__ import annotations

import functools
import json
import math
import traceback

import bpy
from bpy.props import EnumProperty, StringProperty

from . import client, launcher, nla, path, retarget, targets
from .body import BodyError, build_body, find_body
from .bvh import BVHError, parse_bvh
from .motion import MotionError, action_slot, build_action
from .prefs import get_prefs
from .rig import auto_scale, build_rig, is_kimodo_rig, reset_pose


GET_UP_PROMPT = "A person gets up from the ground"
GET_UP_SECONDS = 4.0


class _State:
    job = None            # client.GenerationJob while a request is running
    server = None         # last /health answer
    starting = None       # launcher.ServerStart while the server starts up
    message = ""
    level = 'INFO'


STATE = _State()


def set_message(text, level='INFO'):
    STATE.message = text
    STATE.level = level
    print(f"[Kimodo] {text}")


def redraw_ui():
    wm = bpy.context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {'VIEW_3D', 'NLA_EDITOR', 'DOPESHEET_EDITOR', 'GRAPH_EDITOR'}:
                area.tag_redraw()


def _check_url(prefs):
    url = prefs.server_url.strip()
    if not url.startswith(("http://", "https://")):
        raise client.ServerError("The server URL must start with http:// or https://")
    if not client.is_local_url(url) and not bpy.app.online_access:
        raise client.ServerError("Online access is disabled in Blender's preferences "
                                 "(System > Network). Enable it to use a remote server.")
    return url


def connected(info):
    STATE.server = info
    set_message(f"Connected: {info.get('engine')} / {info.get('model')} "
                f"({info.get('skeleton')}, {info.get('fps')} fps)")


def note_server(url, api_key):
    """The server just answered something else: show it as connected too."""
    if STATE.server is None:
        try:
            STATE.server = client.health(url, api_key=api_key)
        except client.ServerError:
            pass


def rig_family(rig):
    """Which Kimodo model the rig belongs to: "soma", "smplx", "mock", or None for the server's default."""
    family = rig.get("kimodo_family")
    if family:
        return str(family)
    skeleton = str(rig.get("kimodo_skeleton", "")).lower()  # rigs made before version 1.1
    return next((f for f in ("mock", "smplx", "soma") if f in skeleton), None)


def scene_fps(scene):
    return scene.render.fps / scene.render.fps_base


# ---------------------------------------------------------------------------
# Applying a server result (main thread)
# ---------------------------------------------------------------------------

def apply_result(meta, result):
    """Create the Action from a /generate answer and push it to the rig's NLA."""
    scene = bpy.data.scenes.get(meta["scene"]) or bpy.context.scene
    rig = bpy.data.objects.get(meta["rig"])
    if rig is None or rig.type != 'ARMATURE':
        raise MotionError(f"The rig '{meta['rig']}' no longer exists")

    ours, theirs = rig.get("kimodo_skeleton"), result.get("skeleton")
    if ours and theirs and ours != theirs:
        raise MotionError(f"The motion is for skeleton '{theirs}' but the rig has '{ours}'. Spawn a new rig")

    bvh = parse_bvh(result["bvh"])
    scale = float(rig.get("kimodo_scale", 1.0))
    name = meta["prompt"]
    action, slot, info = build_action(rig, bvh, name, scale=scale, frame_start=1.0,
                                      scene_fps=scene_fps(scene))
    action.use_fake_user = True
    action["kimodo_prompt"] = name
    action["kimodo_seed"] = int(result.get("seed", -1))
    action["kimodo_fps"] = float(result.get("fps", bvh.fps))
    action["kimodo_frames"] = int(result.get("num_frames", bvh.num_frames))
    action["kimodo_model"] = str(result.get("model", ""))
    action["kimodo_skeleton"] = str(result.get("skeleton", ""))
    if result.get("tail"):
        action[nla.TAIL_KEY] = json.dumps(result["tail"], separators=(",", ":"))

    track, strip = nla.push_action(rig, action, slot, meta["start"], name=action.name)
    if meta.get("extend_scene") and scene.frame_end < strip.frame_end:
        scene.frame_end = int(math.ceil(strip.frame_end))

    warnings = list(result.get("warnings", []))
    if meta.get("path"):
        if result.get("path"):
            scene.kimodo.use_path = False  # the next clip starts at the end of this path
        else:
            warnings.append("The server ignored the path. Restart it to use the updated version")
    if meta.get("targets") and not result.get("targets"):
        warnings.append("The server ignored the targets. Restart it to use the updated version")
    if info["missing"]:
        warnings.append(f"{len(info['missing'])} joints have no bone on the rig and were skipped")
    if rig.animation_data and rig.animation_data.action is not None:
        warnings.append(f"'{rig.name}' has an active Action ('{rig.animation_data.action.name}') "
                        f"that plays on top of the NLA strips")
    return action, strip, warnings


def next_clips(s):
    """[(prompt, seconds)] that Rephrase Prompt split off for the clips after the next one."""
    try:
        return [(str(p), float(t)) for p, t in json.loads(s.next_clips or "[]")]
    except (TypeError, ValueError):
        return []


def apply_rephrase(meta, result):
    """Put the first rephrased clip in the prompt field and keep the others for later."""
    scene = bpy.data.scenes.get(meta["scene"]) or bpy.context.scene
    s = scene.kimodo
    clips = [(c["prompt"], float(c["seconds"])) for c in result["clips"]]
    prompt, seconds = clips[0]
    s.prompt_before, s.duration_before = meta["prompt"], s.duration
    s.prompt = s.rephrased = prompt
    s.next_clips = json.dumps(clips[1:])
    # A path or target was set up for the current length.
    if not s.use_path and not clip_targets(scene):
        s.duration = seconds
    if len(clips) > 1:
        return f"Split into {len(clips)} clips. Generate this one, then pick the next below the prompt"
    if " ".join(prompt.lower().split()) == meta["prompt"].lower().rstrip("."):
        return f"This prompt already suits Kimodo ({s.duration:.1f} s)"
    return f"Rephrased for Kimodo ({s.duration:.1f} s). Check it, then click Generate Animation"


def _undo_push(message):
    wm = bpy.context.window_manager
    if not wm or not wm.windows:
        return
    try:
        with bpy.context.temp_override(window=wm.windows[0]):
            bpy.ops.ed.undo_push(message=message)
    except Exception:
        pass


def poll_job(job):
    """Timer callback; returns the next interval or None to stop."""
    if STATE.job is not job:
        return None
    redraw_ui()
    if not job.done:
        return 0.5
    STATE.job = None
    if job.cancelled:
        return None
    rephrasing = job.path == "/rephrase"
    if job.unreachable:
        STATE.server = None  # brings the Start Server button back
    elif not job.error:
        note_server(job.base_url, job.api_key)
    if job.error:
        if rephrasing and "Unknown endpoint" in job.error:
            job.error = "This server is an older version. Close it and start it again"
        set_message(f"{'Rephrasing' if rephrasing else 'Generation'} failed: {job.error}", 'ERROR')
        redraw_ui()
        return None
    if rephrasing:
        try:
            set_message(apply_rephrase(job.meta, job.result))
            _undo_push("Kimodo: Rephrase Prompt")
        except Exception as exc:
            traceback.print_exc()
            set_message(f"Could not use the rephrased prompt: {exc}", 'ERROR')
        redraw_ui()
        return None
    try:
        action, strip, warnings = apply_result(job.meta, job.result)
    except Exception as exc:  # report anything instead of failing silently in a timer
        traceback.print_exc()
        set_message(f"Could not apply the motion: {exc}", 'ERROR')
    else:
        took = job.result.get("elapsed", job.elapsed)
        msg = (f"Added '{strip.name}' ({action.get('kimodo_frames', '?')} frames, "
               f"seed {action.get('kimodo_seed')}) in {took:.1f}s")
        if job.result.get("path"):
            msg += f", {job.result['path']['mean_error'] * 100:.0f} cm from the path on average"
        if job.result.get("targets"):
            worst = max(t["error"] for t in job.result["targets"])
            msg += f", {len(job.result['targets'])} target(s) reached within {max(worst * 100, 0.1):.1f} cm"
        if warnings:
            msg += " | " + "; ".join(warnings)
        set_message(msg, 'WARNING' if warnings else 'INFO')
        _undo_push(f"Kimodo: {strip.name}")
    redraw_ui()
    return None


STOPPING = "Cancelled. Stopping the server..."


def poll_cancel(job):
    """Timer callback after Cancel: report when the server has really stopped."""
    if STATE.message != STOPPING:  # something else happened since
        return None
    if job.cancel_error:
        why = ("it is an older version. Close it and start it again" if "Unknown endpoint" in job.cancel_error
               else job.cancel_error)
        set_message(f"Cancelled, but the server could not be stopped: {why}", 'WARNING')
    elif job.done:
        set_message("Cancelled. The server has stopped", 'WARNING')
    else:
        return 0.25
    redraw_ui()
    return None


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class KIMODO_OT_check_server(bpy.types.Operator):
    bl_idname = "kimodo.check_server"
    bl_label = "Check Server"
    bl_description = "Ask the Kimodo server which model it runs"

    def execute(self, context):
        prefs = get_prefs(context)
        try:
            info = client.health(_check_url(prefs), api_key=prefs.api_key)
        except client.ServerError as exc:
            STATE.server = None
            set_message(str(exc), 'ERROR')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        connected(info)
        return {'FINISHED'}


def poll_start(start):
    """Timer callback while the server starts up."""
    if STATE.starting is not start:
        return None
    if start.done:
        STATE.starting = None
        if start.error:
            set_message(f"Could not start the server: {start.error}", 'ERROR')
        else:
            connected(start.info)
    redraw_ui()
    return None if start.done else 0.5


class KIMODO_OT_start_server(bpy.types.Operator):
    bl_idname = "kimodo.start_server"
    bl_label = "Start Server"
    bl_description = ("Run the Start Server File from the add-on preferences in its own window. "
                      "Close that window to stop the server")

    @classmethod
    def poll(cls, context):
        return STATE.starting is None

    def execute(self, context):
        prefs = get_prefs(context)
        try:
            launcher.check_script(prefs.server_bat)
            url = _check_url(prefs)
            if not client.is_local_url(url):
                raise launcher.LaunchError("The server URL is on another computer. Start the server there")
        except (client.ServerError, launcher.LaunchError) as exc:
            set_message(str(exc), 'ERROR')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        STATE.server = None
        STATE.starting = start = launcher.ServerStart(prefs.server_bat, url, prefs.api_key).start()
        bpy.app.timers.register(functools.partial(poll_start, start), first_interval=0.5)
        set_message("The server is loading its models. Its window shows the progress")
        return {'FINISHED'}


class KIMODO_OT_spawn_rig(bpy.types.Operator):
    bl_idname = "kimodo.spawn_rig"
    bl_label = "Spawn Kimodo Rig"
    bl_description = "Create an armature with the Kimodo skeleton at the 3D cursor"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        prefs = get_prefs(context)
        try:
            s = context.scene.kimodo
            info = client.get_rig(_check_url(prefs), s.family, s.with_body, api_key=prefs.api_key)
            if s.family == 'smplx' and info.get("family") != 'smplx':
                raise client.ServerError("This server has no SMPL-X support. Restart it to use the updated version")
            bvh = parse_bvh(info["bvh"])
        except (client.ServerError, BVHError, KeyError) as exc:
            set_message(f"Could not spawn the rig: {exc}", 'ERROR')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        scale = auto_scale(bvh)
        rig = build_rig(context, bvh, name="Kimodo_Rig", scale=scale,
                        location=context.scene.cursor.location.copy())
        reset_pose(rig)
        rig["kimodo_skeleton"] = str(info.get("skeleton", ""))
        rig["kimodo_fps"] = float(info.get("fps", bvh.fps))
        rig["kimodo_engine"] = str(info.get("engine", ""))
        rig["kimodo_family"] = str(info.get("family", ""))
        s.rig = rig
        note_server(prefs.server_url.strip(), prefs.api_key)
        msg = f"Spawned '{rig.name}' with {len(bvh.joints)} bones ({info.get('skeleton')})"
        problem = _add_body(rig, info) if s.with_body else ""
        if problem:
            set_message(f"{msg} | No body: {problem}", 'WARNING')
            self.report({'WARNING'}, f"No body: {problem}")
        else:
            set_message(msg)
        return {'FINISHED'}


def _add_body(rig, info):
    """Build the body from a /rig answer. Returns a problem to show, or an empty string."""
    if "body" not in info:
        return info.get("body_error") or "This server cannot send a body. Restart it to use the updated version"
    try:
        build_body(rig, info["body"])
    except BodyError as exc:
        return str(exc)
    return ""


class KIMODO_OT_add_body(bpy.types.Operator):
    bl_idname = "kimodo.add_body"
    bl_label = "Add Body Mesh"
    bl_description = "Add a skinned body to the current Kimodo rig"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        rig = context.scene.kimodo.rig
        return is_kimodo_rig(rig) and find_body(rig) is None and STATE.job is None

    def execute(self, context):
        prefs = get_prefs(context)
        rig = context.scene.kimodo.rig
        try:
            info = client.get_rig(_check_url(prefs), rig_family(rig), True, api_key=prefs.api_key)
            problem = ""
            if info.get("skeleton") != rig.get("kimodo_skeleton"):
                problem = "The server uses another skeleton than this rig. Spawn a new rig"
        except client.ServerError as exc:
            problem = str(exc)
        problem = problem or _add_body(rig, info)
        if problem:
            set_message(f"No body added: {problem}", 'ERROR')
            self.report({'ERROR'}, problem)
            return {'CANCELLED'}
        set_message(f"Added a body to '{rig.name}'")
        return {'FINISHED'}


def clip_timing(scene):
    """(scene frames per motion frame, number of motion frames) of the next clip."""
    fps = float(scene.kimodo.rig.get("kimodo_fps", 30.0) or 30.0)
    return scene_fps(scene) / fps, max(2, int(round(min(scene.kimodo.duration, 10.0) * fps)))


def next_start(scene):
    s = scene.kimodo
    if s.placement == 'APPEND':
        return nla.append_frame(s.rig, scene, clip_timing(scene)[0])
    return scene.frame_current


def next_clip(scene):
    """(start frame, tail to continue from or None, name of that strip) for the next clip."""
    s = scene.kimodo
    start = next_start(scene)
    tail, name = path.previous_tail(s.rig, start) if s.continue_motion else (None, "")
    return start, tail, name


class KIMODO_OT_new_path(bpy.types.Operator):
    bl_idname = "kimodo.new_path"
    bl_label = "New Path"
    bl_description = ("Add a curve that starts where the character stands, long enough for walking. "
                      "Press Tab to edit it, then drag or extrude its points")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.kimodo.rig is not None

    def execute(self, context):
        s = context.scene.kimodo
        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        _, tail, _ = next_clip(context.scene)
        start, forward = path.character_start(s.rig, tail)
        s.path = path.new_path(context, start, forward, path.WALK_SPEED * s.duration)
        s.use_path = True
        return {'FINISHED'}


class KIMODO_OT_add_target(bpy.types.Operator):
    bl_idname = "kimodo.add_target"
    bl_label = "Add Target"
    bl_options = {'REGISTER', 'UNDO'}

    kind: EnumProperty(items=[('POSE', "Pose", ""), ('LIMBS', "Hand/Foot", "")])

    @classmethod
    def description(cls, context, properties):
        what = ("Add a pose keyframe: the whole body reaches this pose" if properties.kind == 'POSE' else
                "Add a hand or foot target: only the chosen hands and feet, the hips and the facing have to match")
        return what + (". Makes a ghost in the pose you see now, at the current frame if that is inside "
                       "the next clip, otherwise at the clip's end")

    @classmethod
    def poll(cls, context):
        return is_kimodo_rig(context.scene.kimodo.rig)

    def execute(self, context):
        scene, s = context.scene, context.scene.kimodo
        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        start = next_start(scene)
        step, count = clip_timing(scene)
        frame = scene.frame_current
        if s.placement == 'PLAYHEAD' or not 0 <= targets.clip_index(frame, start, step) < count:
            frame = int(math.floor(start + (count - 1) * step + 1e-4))
        ghost = targets.create(context, s.rig, self.kind, {'RightHand'}, frame)
        if s.use_path and s.path is not None:
            try:
                spot, direction = path.point_at(s.path, (frame - start) / ((count - 1) * step))
                targets.place(ghost, spot, direction if s.path_face else None)
            except path.PathError:
                pass
        _select_target(context, ghost)
        set_message(f"Added '{ghost.name}' at frame {frame}. Move its handles with G, turn them with R")
        return {'FINISHED'}


def starts_on_floor(scene):
    """Whether the next clip continues from lying or sitting on the floor. Kimodo then stays down, whatever the prompt."""
    s = scene.kimodo
    if not s.continue_motion or not is_kimodo_rig(s.rig):
        return False
    height = path.start_height(s.rig, next_start(scene))
    return height is not None and targets.on_floor(s.rig, height)


def clip_targets(scene):
    """The targets inside the next clip."""
    start = next_start(scene)
    step, count = clip_timing(scene)
    return [g for g in targets.all_targets(scene, scene.kimodo.rig) if targets.in_clip(g, start, step, count)]


class KIMODO_OT_stand_up(bpy.types.Operator):
    bl_idname = "kimodo.stand_up"
    bl_label = "Stand Up"
    bl_description = ("Set up a clip that gets the character up from the floor: adds a standing pose target where "
                      "the character is and fills in the prompt and length. Then click Generate Animation")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return STATE.job is None and is_kimodo_rig(context.scene.kimodo.rig)

    def execute(self, context):
        scene, s = context.scene, context.scene.kimodo
        if not starts_on_floor(scene):
            self.report({'ERROR'}, "The next clip does not start on the floor")
            return {'CANCELLED'}
        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        s.prompt, s.duration = GET_UP_PROMPT, GET_UP_SECONDS
        s.use_path = False
        start, tail, _ = next_clip(scene)
        step, count = clip_timing(scene)
        frame = int(math.floor(start + (count - 1) * step + 1e-4))
        ghost = targets.create(context, s.rig, 'POSE', set(), frame, targets.standing_pose(s.rig))
        targets.place(ghost, *path.character_start(s.rig, tail))
        _select_target(context, ghost)
        s.show_targets = True
        set_message("Ready to stand up. Click Generate Animation, then write your next prompt")
        return {'FINISHED'}


def _select_target(context, ghost):
    for other in context.selected_objects:
        other.select_set(False)
    first = ghost
    if ghost.kimodo_target.kind == 'LIMBS':
        limbs = targets.handles(ghost)
        first = next((limbs[x] for x in targets.LIMBS if x in ghost.kimodo_target.limbs and x in limbs), ghost)
    if first.visible_get():
        first.select_set(True)
        context.view_layer.objects.active = first


class KIMODO_OT_select_target(bpy.types.Operator):
    bl_idname = "kimodo.select_target"
    bl_label = "Select Target"
    bl_description = "Select this target and go to its frame"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty()

    def execute(self, context):
        ghost = context.scene.objects.get(self.name)
        if not targets.is_target(ghost):
            return {'CANCELLED'}
        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        _select_target(context, ghost)
        if context.scene.kimodo.placement == 'APPEND':  # At Playhead, the clip would move along
            context.scene.frame_set(ghost.kimodo_target.frame)
        return {'FINISHED'}


class KIMODO_OT_remove_target(bpy.types.Operator):
    bl_idname = "kimodo.remove_target"
    bl_label = "Remove Target"
    bl_description = "Delete this target's ghost and handles"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty()

    def execute(self, context):
        ghost = context.scene.objects.get(self.name)
        if not targets.is_target(ghost):
            return {'CANCELLED'}
        if context.mode != 'OBJECT' and context.active_object is not None:
            bpy.ops.object.mode_set(mode='OBJECT')
        targets.remove(ghost)
        return {'FINISHED'}


class KIMODO_OT_rephrase(bpy.types.Operator):
    bl_idname = "kimodo.rephrase"
    bl_label = "Rephrase Prompt"
    bl_description = ("Rewrite the prompt the way Kimodo understands best and set a fitting length. Works offline and "
                      "in other languages too. Several actions in a row become several clips")

    @classmethod
    def poll(cls, context):
        return STATE.job is None and bool(context.scene.kimodo.prompt.strip())

    def execute(self, context):
        prefs, scene = get_prefs(context), context.scene
        prompt = " ".join(scene.kimodo.prompt.split())
        try:
            url = _check_url(prefs)
        except client.ServerError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        job = client.GenerationJob(url, {"prompt": prompt}, {"scene": scene.name, "prompt": prompt},
                                   timeout=float(prefs.request_timeout), api_key=prefs.api_key,
                                   path="/rephrase").start()
        STATE.job = job
        bpy.app.timers.register(functools.partial(poll_job, job), first_interval=0.5)
        set_message(f"Rephrasing '{prompt}'...")
        return {'FINISHED'}


class KIMODO_OT_rephrase_undo(bpy.types.Operator):
    bl_idname = "kimodo.rephrase_undo"
    bl_label = "Back to My Prompt"
    bl_description = "Restore the prompt and length from before Rephrase Prompt"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.kimodo
        if not s.prompt_before:
            return {'CANCELLED'}
        s.prompt, s.duration = s.prompt_before, s.duration_before
        s.rephrased = s.prompt_before = s.next_clips = ""
        return {'FINISHED'}


class KIMODO_OT_next_clip(bpy.types.Operator):
    bl_idname = "kimodo.next_clip"
    bl_label = "Use This Clip"
    bl_description = "Put this clip in the prompt field and take it off the list"
    bl_options = {'REGISTER', 'UNDO'}

    index: bpy.props.IntProperty(default=0, description="-1 clears the list")

    @classmethod
    def poll(cls, context):
        return STATE.job is None

    def execute(self, context):
        s = context.scene.kimodo
        clips = next_clips(s)
        if self.index < 0:
            clips = []
        elif self.index < len(clips):
            s.prompt, s.duration = clips.pop(self.index)
        else:
            return {'CANCELLED'}
        s.next_clips = json.dumps(clips)
        return {'FINISHED'}


class KIMODO_OT_generate(bpy.types.Operator):
    bl_idname = "kimodo.generate"
    bl_label = "Generate Animation"
    bl_description = ("Send the prompt to Kimodo and add the result to the rig's NLA as an Action "
                      "named after the prompt")

    @classmethod
    def poll(cls, context):
        return STATE.job is None and context.scene is not None

    def execute(self, context):
        scene = context.scene
        s = scene.kimodo
        prefs = get_prefs(context)
        rig = s.rig
        if rig is None or rig.type != 'ARMATURE':
            self.report({'ERROR'}, "Pick a rig first (or click Spawn Kimodo Rig)")
            return {'CANCELLED'}
        prompt = " ".join(s.prompt.split())
        if not prompt:
            self.report({'ERROR'}, "Describe the motion in the prompt field")
            return {'CANCELLED'}
        try:
            url = _check_url(prefs)
        except client.ServerError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        start, tail, continued_from = next_clip(scene)
        route = None
        if s.use_path:
            try:
                route = path.payload(rig, s.path, s.path_face)
            except path.PathError as exc:
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        try:
            goals, n_goals = targets.payload(context, rig, start, *clip_timing(scene))
        except targets.TargetError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

        payload = {
            "prompt": prompt,
            "duration": min(float(s.duration), 10.0),
            "seed": int(s.seed),
            "steps": int(s.steps),
            "cfg": [float(s.cfg_text), float(s.cfg_constraint)],
            "post_process": bool(s.post_process),
            "transition_frames": int(s.transition_frames),
            "tail": tail,
            "path": route,
            "targets": goals,
            "model": rig_family(rig),
        }
        meta = {
            "scene": scene.name,
            "rig": rig.name,
            "prompt": prompt,
            "start": start,
            "continued_from": continued_from,
            "path": route is not None,
            "targets": n_goals,
            "extend_scene": bool(prefs.extend_scene_range),
        }
        job = client.GenerationJob(url, payload, meta, timeout=float(prefs.request_timeout),
                                   api_key=prefs.api_key).start()
        STATE.job = job
        bpy.app.timers.register(functools.partial(poll_job, job), first_interval=0.5)
        note = f", continuing from '{continued_from}'" if continued_from else ""
        note += f", with {n_goals} target(s)" if n_goals else ""
        set_message(f"Generating '{prompt}' at frame {start}{note}...")
        return {'FINISHED'}


class KIMODO_OT_cancel(bpy.types.Operator):
    bl_idname = "kimodo.cancel"
    bl_label = "Cancel"
    bl_description = "Stop the work on the server. Nothing is added to the scene"

    @classmethod
    def poll(cls, context):
        return STATE.job is not None

    def execute(self, context):
        job, STATE.job = STATE.job, None
        job.cancel()
        set_message(STOPPING, 'WARNING')
        bpy.app.timers.register(functools.partial(poll_cancel, job), first_interval=0.25)
        return {'FINISHED'}


def _list_action(context, name):
    if name:
        return bpy.data.actions.get(name)
    s = context.scene.kimodo
    actions = bpy.data.actions
    if 0 <= s.action_index < len(actions):
        action = actions[s.action_index]
        if "kimodo_prompt" in action:
            return action
    return None


class KIMODO_OT_add_strip(bpy.types.Operator):
    bl_idname = "kimodo.add_strip"
    bl_label = "Add to NLA"
    bl_description = "Add the selected Kimodo action to the rig's NLA (After Last Strip or At Playhead)"
    bl_options = {'REGISTER', 'UNDO'}

    action_name: StringProperty(name="Action", default="")

    def execute(self, context):
        scene = context.scene
        s = scene.kimodo
        rig = s.rig
        action = _list_action(context, self.action_name)
        if rig is None or action is None:
            self.report({'ERROR'}, "Pick a rig and a Kimodo action")
            return {'CANCELLED'}
        if s.placement == 'APPEND':
            step = scene_fps(scene) / float(rig.get("kimodo_fps", 30.0) or 30.0)
            start = nla.append_frame(rig, scene, step)
        else:
            start = scene.frame_current
        _, strip = nla.push_action(rig, action, action_slot(action), start)
        if get_prefs(context).extend_scene_range and scene.frame_end < strip.frame_end:
            scene.frame_end = int(math.ceil(strip.frame_end))
        set_message(f"Added '{strip.name}' at frame {start}")
        return {'FINISHED'}


class KIMODO_OT_reuse_prompt(bpy.types.Operator):
    bl_idname = "kimodo.reuse_prompt"
    bl_label = "Reuse Prompt"
    bl_description = "Copy the selected action's prompt (and seed) into the generator"

    action_name: StringProperty(name="Action", default="")
    with_seed: bpy.props.BoolProperty(name="Keep Seed", default=False)

    def execute(self, context):
        action = _list_action(context, self.action_name)
        if action is None:
            return {'CANCELLED'}
        s = context.scene.kimodo
        s.prompt = action.get("kimodo_prompt", action.name)
        if self.with_seed and "kimodo_seed" in action:
            s.seed = int(action["kimodo_seed"])
        return {'FINISHED'}


class KIMODO_OT_retarget(bpy.types.Operator):
    bl_idname = "kimodo.retarget"
    bl_label = "Retarget to Character"
    bl_description = ("Copy everything that plays on the Kimodo rig to the character, as one new Action. "
                      "Planted feet stay in place. Run it again after changing the animation")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return STATE.job is None and is_kimodo_rig(context.scene.kimodo.rig)

    def execute(self, context):
        scene, s = context.scene, context.scene.kimodo
        character = s.character or retarget.find_character(context)
        if character is None:
            self.report({'ERROR'}, "Pick the character first (a Rigify or Mixamo armature)")
            return {'CANCELLED'}
        ik = [k for k, mode in (("arms", s.arm_controls), ("legs", s.leg_controls)) if mode == 'IK']
        try:
            action = retarget.retarget(scene, s.rig, character, ik)
        except retarget.RetargetError as exc:
            set_message(f"Could not retarget: {exc}", 'ERROR')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        s.character = character
        first, last = (int(round(f)) for f in action.frame_range)
        set_message(f"Retargeted frames {first} to {last} to '{character.name}' as '{action.name}'")
        return {'FINISHED'}


classes = (
    KIMODO_OT_check_server,
    KIMODO_OT_start_server,
    KIMODO_OT_spawn_rig,
    KIMODO_OT_add_body,
    KIMODO_OT_new_path,
    KIMODO_OT_add_target,
    KIMODO_OT_stand_up,
    KIMODO_OT_select_target,
    KIMODO_OT_remove_target,
    KIMODO_OT_rephrase,
    KIMODO_OT_rephrase_undo,
    KIMODO_OT_next_clip,
    KIMODO_OT_generate,
    KIMODO_OT_cancel,
    KIMODO_OT_add_strip,
    KIMODO_OT_reuse_prompt,
    KIMODO_OT_retarget,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    if STATE.job is not None:
        STATE.job.cancel()
        STATE.job = None
    if STATE.starting is not None:
        STATE.starting.stopped = True
        STATE.starting = None
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
