import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import retarget, targets


def _armature_poll(self, obj):
    return obj.type == 'ARMATURE'


def _limbs_changed(self, context):
    targets.show_handles(self.id_data)


def _get_hidden(self):
    return self.id_data.hide_viewport


def _set_hidden(self, value):
    self.id_data.hide_viewport = value
    targets.show_handles(self.id_data)


class KimodoTarget(bpy.types.PropertyGroup):
    """On a target's ghost object. `rig` is empty on every other object."""
    rig: PointerProperty(type=bpy.types.Object)
    frame: IntProperty(
        name="Frame",
        description="Scene frame at which the character reaches this target. "
                    "Only targets inside the next clip are used",
    )
    kind: EnumProperty(items=[('POSE', "Pose", "The whole body"), ('LIMBS', "Hands/Feet", "Chosen hands and feet")])
    hidden: BoolProperty(name="Hide", description="Hide this target and its handles. It still counts",
                         get=_get_hidden, set=_set_hidden)
    limbs: EnumProperty(
        name="Hands and Feet",
        description="Which hands and feet have to match. Shift-click for several",
        items=targets.LIMB_ITEMS, options={'ENUM_FLAG'}, update=_limbs_changed,
    )


def _curve_poll(self, obj):
    return obj.type == 'CURVE'


def _character_poll(self, obj):
    return retarget.kind_of(obj) is not None


_LIMB_CONTROLS = [
    ('FK', "FK", "Key the FK controls: every joint is turned like the source"),
    ('IK', "IK", "Key the IK controls: hands or feet, plus elbow or knee targets. Easier to adjust by hand"),
]


class KimodoSettings(bpy.types.PropertyGroup):
    rig: PointerProperty(
        name="Rig",
        description="Armature that receives the generated animation (spawn one with Spawn Kimodo Rig)",
        type=bpy.types.Object,
        poll=_armature_poll,
    )
    family: EnumProperty(
        name="Model",
        description="Kimodo model and skeleton for the next rig you spawn",
        items=[
            ('soma', "SOMA", "NVIDIA's standard Kimodo model: 77 joints with fingers"),
            ('smplx', "SMPL-X (research)", "SMPL-X body with 22 joints. NVIDIA licenses this model and the "
             "animations it makes for internal research only, not for production. It is a separate download"),
        ],
        default='soma',
    )
    with_body: BoolProperty(
        name="Body Mesh",
        description="Also spawn a skinned body that follows the rig",
        default=True,
    )
    use_path: BoolProperty(
        name="Follow Path",
        description="Make the next clip move along a curve. Turns itself off after the clip is added",
        default=False,
    )
    path: PointerProperty(
        name="Path",
        description="Curve on the ground. Its first spline is followed from start to end over the whole clip",
        type=bpy.types.Object,
        poll=_curve_poll,
    )
    path_face: BoolProperty(
        name="Face Along Path",
        description="Keep the character facing where the path goes. Turn off to walk backward or sideways",
        default=True,
    )
    show_targets: BoolProperty(name="Pose and Limb Targets", default=True)
    prompt: StringProperty(
        name="Prompt",
        description="Describe the motion. The text also becomes the name of the Action and NLA strip",
        default="A person walks forward",
    )
    # Set by Rephrase Prompt
    rephrased: StringProperty()
    prompt_before: StringProperty()
    duration_before: FloatProperty()
    next_clips: StringProperty()  # JSON list of [prompt, seconds]
    duration: FloatProperty(
        name="Duration",
        description="Length of the generated clip in seconds. Kimodo makes up to 10 s per prompt",
        default=4.0, min=0.5, max=10.0, step=50, precision=1,
    )
    seed: IntProperty(
        name="Seed",
        description="Random seed; -1 picks a new one each time",
        default=-1, min=-1,
    )
    placement: EnumProperty(
        name="Place",
        description="Where the new strip goes in the NLA",
        items=[
            ('APPEND', "After Last Strip", "Put the clip right after the last strip on the rig"),
            ('PLAYHEAD', "At Playhead", "Put the clip at the current frame"),
        ],
        default='APPEND',
    )
    continue_motion: BoolProperty(
        name="Continue Motion",
        description="Start from the pose, position and facing where the previous strip ends",
        default=True,
    )
    steps: IntProperty(
        name="Diffusion Steps",
        description="More steps can improve quality but take longer (Kimodo default: 100)",
        default=100, min=5, max=1000, soft_max=200,
    )
    cfg_text: FloatProperty(
        name="Text Guidance",
        description="How strongly the motion follows the prompt",
        default=2.0, min=0.0, soft_max=6.0,
    )
    cfg_constraint: FloatProperty(
        name="Constraint Guidance",
        description="How strongly the motion follows the path, targets and previous clip",
        default=2.0, min=0.0, soft_max=6.0,
    )
    post_process: BoolProperty(
        name="Clean Up Foot Sliding",
        description="Run Kimodo's post-processing (reduces foot skating)",
        default=True,
    )
    transition_frames: IntProperty(
        name="Transition Frames",
        description="Frames of the previous clip used to continue the motion",
        default=5, min=1, max=30,
    )
    character: PointerProperty(
        name="Character",
        description="Armature that receives the animation: a Rigify human rig, the control rig made by the Mixamo Rig "
                    "add-on, or a plain Mixamo skeleton",
        type=bpy.types.Object,
        poll=_character_poll,
    )
    arm_controls: EnumProperty(name="Arms", description="Which controls get the arm animation",
                               items=_LIMB_CONTROLS, default='FK')
    leg_controls: EnumProperty(name="Legs", description="Which controls get the leg animation",
                               items=_LIMB_CONTROLS, default='FK')
    show_advanced: BoolProperty(name="Advanced", default=False)
    action_index: IntProperty(name="Active Kimodo Action", default=0)


def register():
    bpy.utils.register_class(KimodoTarget)
    bpy.types.Object.kimodo_target = PointerProperty(type=KimodoTarget)
    bpy.utils.register_class(KimodoSettings)
    bpy.types.Scene.kimodo = PointerProperty(type=KimodoSettings)


def unregister():
    del bpy.types.Scene.kimodo
    bpy.utils.unregister_class(KimodoSettings)
    del bpy.types.Object.kimodo_target
    bpy.utils.unregister_class(KimodoTarget)
