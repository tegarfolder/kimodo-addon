import bpy

from . import client, launcher, path, retarget, targets
from .body import find_body
from .operators import STATE, clip_targets, clip_timing, next_clips, next_start, starts_on_floor
from .prefs import get_prefs
from .rig import is_kimodo_rig


class KIMODO_UL_actions(bpy.types.UIList):
    """Lists Actions made by Kimodo (they carry a 'kimodo_prompt' property)."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon='ACTION')
        frames = item.get("kimodo_frames")
        fps = item.get("kimodo_fps")
        if frames and fps:
            row.label(text=f"{frames / fps:.1f}s")

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flt = [self.bitflag_filter_item if "kimodo_prompt" in a else 0 for a in items]
        if self.filter_name:
            needle = self.filter_name.lower()
            flt = [f if f and needle in a.name.lower() else 0 for f, a in zip(flt, items)]
        return flt, []


def _status(layout):
    job = STATE.job
    box = layout.box()
    if job is not None:
        row = box.row()
        what = "Rephrasing" if job.path == "/rephrase" else "Generating"
        row.label(text=f"{what}... {job.elapsed:.0f}s", icon='SORTTIME')
        row.operator("kimodo.cancel", text="", icon='CANCEL')
        box.label(text=job.meta["prompt"][:60])
        return
    if STATE.message:
        icon = {'ERROR': 'ERROR', 'WARNING': 'INFO'}.get(STATE.level, 'CHECKMARK')
        col = box.column(align=True)
        # Wrap long messages so they stay readable in a narrow sidebar.
        text = STATE.message
        width = 48
        lines = [text[i:i + width] for i in range(0, min(len(text), width * 5), width)]
        for i, line in enumerate(lines):
            col.label(text=line, icon=icon if i == 0 else 'BLANK1')


class KimodoPanelBase:
    bl_region_type = 'UI'
    bl_category = "Kimodo"


class KimodoMainPanel(KimodoPanelBase):
    bl_label = "Text to Animation"

    def draw_start_server(self, layout, prefs):
        start = STATE.starting
        if start is not None:
            row = layout.row()
            row.enabled = False
            row.operator("kimodo.start_server", text=f"Starting Server... {start.elapsed:.0f}s", icon='SORTTIME')
        elif STATE.server or not launcher.SUPPORTED or not client.is_local_url(prefs.server_url):
            return
        elif prefs.server_bat:
            layout.operator("kimodo.start_server", icon='PLAY')
        else:
            layout.operator("preferences.addon_show", text="Set Up Start Server...",
                            icon='PREFERENCES').module = __package__

    def draw_prompt(self, layout, s):
        col = layout.column(align=True)
        col.prop(s, "prompt", text="")
        row = col.row(align=True)
        row.operator("kimodo.rephrase", icon='GREASEPENCIL')
        if s.prompt_before and s.prompt == s.rephrased != s.prompt_before:
            row.operator("kimodo.rephrase_undo", text="", icon='LOOP_BACK')
        clips = next_clips(s)
        if clips:
            box = layout.box().column(align=True)
            row = box.row()
            row.label(text="Next clips")
            row.operator("kimodo.next_clip", text="", icon='X', emboss=False).index = -1
            for i, (prompt, seconds) in enumerate(clips):
                box.operator("kimodo.next_clip", text=f"{seconds:g} s: {prompt}").index = i

    def draw_path(self, layout, s):
        layout.prop(s, "use_path", icon='CURVE_BEZCURVE')
        if not s.use_path:
            return
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(s, "path", text="")
        row.operator("kimodo.new_path", text="New", icon='ADD')
        col.prop(s, "path_face")
        length = path.approx_length(s.path)
        if length:
            speed = length / s.duration
            col.label(text=f"{length:.1f} m in {s.duration:.1f} s: {speed:.1f} m/s ({path.pace(speed)})",
                      icon='ERROR' if speed >= 7.0 else 'NONE')

    def draw_targets(self, layout, scene):
        s = scene.kimodo
        found = targets.all_targets(scene, s.rig)
        row = layout.row(align=True)
        row.prop(s, "show_targets", icon='TRIA_DOWN' if s.show_targets else 'TRIA_RIGHT', emboss=False)
        if not s.show_targets:
            return
        row = layout.row(align=True)
        row.operator("kimodo.add_target", text="Pose", icon='ARMATURE_DATA').kind = 'POSE'
        row.operator("kimodo.add_target", text="Hand/Foot", icon='VIEW_PAN').kind = 'LIMBS'
        if not found:
            return
        start = next_start(scene)
        step, count = clip_timing(scene)
        box = layout.box().column()
        for ghost in found:
            t = ghost.kimodo_target
            used = targets.in_clip(ghost, start, step, count)
            col = box.column(align=True)
            row = col.row(align=True)
            sub = row.row(align=True)
            sub.active = used
            sub.operator("kimodo.select_target", text=targets.label(ghost), emboss=False,
                         icon='ARMATURE_DATA' if t.kind == 'POSE' else 'VIEW_PAN').name = ghost.name
            sub.prop(t, "frame", text="")
            row.prop(t, "hidden", text="", emboss=False, icon='HIDE_ON' if t.hidden else 'HIDE_OFF')
            row.operator("kimodo.remove_target", text="", icon='X', emboss=False).name = ghost.name
            if t.kind == 'LIMBS' and used:
                col.row(align=True).prop(t, "limbs")
        used = sum(targets.in_clip(g, start, step, count) for g in found)
        box.label(text=f"{used} of {len(found)} in the next clip "
                       f"({start} to {int(start + (count - 1) * step)})")

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        s = scene.kimodo
        prefs = get_prefs(context)

        # Server
        row = layout.row(align=True)
        info = STATE.server
        if info:
            row.label(text=f"{info.get('engine')} · {info.get('skeleton')}", icon='LINKED')
        else:
            row.label(text=prefs.server_url, icon='URL')
        row.operator("kimodo.check_server", text="", icon='FILE_REFRESH')
        self.draw_start_server(layout, prefs)

        # Rig
        col = layout.column(align=True)
        col.prop(s, "rig", text="", icon='ARMATURE_DATA')
        row = col.row(align=True)
        row.prop(s, "family", text="")
        row.prop(s, "with_body", toggle=True, icon='OUTLINER_OB_MESH')
        col.operator("kimodo.spawn_rig", icon='OUTLINER_OB_ARMATURE')
        if s.family == 'smplx':
            note = layout.column(align=True)
            note.label(text="Research use only, not for production", icon='INFO')
            if info and info.get("engine") != "mock" and not (info.get("models") or {}).get("smplx"):
                note.label(text="Model not downloaded yet (see README)", icon='BLANK1')
        if is_kimodo_rig(s.rig) and find_body(s.rig) is None:
            layout.operator("kimodo.add_body", icon='OUTLINER_OB_MESH')
        if s.rig is not None and not is_kimodo_rig(s.rig):
            layout.label(text="Not a Kimodo rig: bones must match", icon='ERROR')

        # Prompt
        layout.separator()
        self.draw_prompt(layout, s)
        row = layout.row(align=True)
        row.prop(s, "duration", text="Seconds")
        row.prop(s, "seed")
        layout.prop(s, "placement", text="")
        layout.prop(s, "continue_motion")
        if starts_on_floor(scene) and not targets.gets_up(s.rig, clip_targets(scene)):
            box = layout.box().column(align=True)
            box.label(text="Starts on the floor and stays there", icon='INFO')
            box.operator("kimodo.stand_up", icon='ARMATURE_DATA')
        self.draw_path(layout, s)
        if is_kimodo_rig(s.rig):
            self.draw_targets(layout, scene)

        row = layout.row(align=True)
        row.prop(s, "show_advanced", icon='TRIA_DOWN' if s.show_advanced else 'TRIA_RIGHT',
                 emboss=False)
        if s.show_advanced:
            col = layout.column(align=True)
            col.prop(s, "steps")
            col.prop(s, "cfg_text")
            col.prop(s, "cfg_constraint")
            col.prop(s, "transition_frames")
            col.prop(s, "post_process")

        row = layout.row()
        row.scale_y = 1.5
        row.enabled = STATE.job is None and s.rig is not None
        row.operator("kimodo.generate", icon='PLAY')
        _status(layout)


class KimodoLibraryPanel(KimodoPanelBase):
    bl_label = "Generated Actions"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        s = context.scene.kimodo
        layout.template_list("KIMODO_UL_actions", "", bpy.data, "actions", s, "action_index", rows=4)
        row = layout.row(align=True)
        row.enabled = s.rig is not None
        row.operator("kimodo.add_strip", icon='NLA_PUSHDOWN')
        row.operator("kimodo.reuse_prompt", text="Reuse Prompt", icon='TEXT')


class KimodoRetargetPanel(KimodoPanelBase):
    bl_label = "Retarget"

    def draw(self, context):
        layout = self.layout
        s = context.scene.kimodo
        kind = retarget.kind_of(s.character)
        layout.prop(s, "character", text="", icon='OUTLINER_OB_ARMATURE')
        if kind != 'MIXAMO':  # a plain skeleton has no IK controls
            col = layout.column(align=True)
            for name in ("arm_controls", "leg_controls"):
                row = col.split(factor=0.3, align=True)
                row.label(text=s.bl_rna.properties[name].name)
                row.row(align=True).prop(s, name, expand=True)
        name = {'RIGIFY': "Rigify", 'MIXAMO': "Mixamo", 'MIXAMO_RIG': "Mixamo"}.get(kind, "Character")
        layout.operator("kimodo.retarget", text=f"Retarget to {name}", icon='CON_ARMATURE')


class KIMODO_PT_view3d(KimodoMainPanel, bpy.types.Panel):
    bl_idname = "KIMODO_PT_view3d"
    bl_space_type = 'VIEW_3D'


class KIMODO_PT_view3d_library(KimodoLibraryPanel, bpy.types.Panel):
    bl_idname = "KIMODO_PT_view3d_library"
    bl_space_type = 'VIEW_3D'


class KIMODO_PT_view3d_retarget(KimodoRetargetPanel, bpy.types.Panel):
    bl_idname = "KIMODO_PT_view3d_retarget"
    bl_space_type = 'VIEW_3D'


class KIMODO_PT_nla(KimodoMainPanel, bpy.types.Panel):
    bl_idname = "KIMODO_PT_nla"
    bl_space_type = 'NLA_EDITOR'


class KIMODO_PT_nla_library(KimodoLibraryPanel, bpy.types.Panel):
    bl_idname = "KIMODO_PT_nla_library"
    bl_space_type = 'NLA_EDITOR'


class KIMODO_PT_nla_retarget(KimodoRetargetPanel, bpy.types.Panel):
    bl_idname = "KIMODO_PT_nla_retarget"
    bl_space_type = 'NLA_EDITOR'


classes = (
    KIMODO_UL_actions,
    KIMODO_PT_view3d,
    KIMODO_PT_view3d_retarget,
    KIMODO_PT_view3d_library,
    KIMODO_PT_nla,
    KIMODO_PT_nla_retarget,
    KIMODO_PT_nla_library,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
