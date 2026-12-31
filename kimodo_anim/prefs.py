import os

import bpy
from bpy.props import BoolProperty, IntProperty, StringProperty

DEFAULT_URL = "http://127.0.0.1:8765"


def _clean_server_bat(self, context):
    """Accept paths pasted with quotes, and undo the file browser's paths relative to the .blend file."""
    path = self.server_bat.strip().strip('"')
    if path.startswith("//"):
        path = os.path.normpath(bpy.path.abspath(path))
    if path != self.server_bat:
        self.server_bat = path


class KIMODO_AP_preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    server_url: StringProperty(
        name="Server URL",
        description="Address of the Kimodo motion server (see server/README in the add-on repository)",
        default=DEFAULT_URL,
    )
    server_bat: StringProperty(
        name="Start Server File",
        description="The .bat file that the Start Server button runs: start_kimodo_server.bat in the server "
                    "folder (or start_mock_server.bat for the test server)",
        default="",
        subtype='FILE_PATH',
        update=_clean_server_bat,
    )
    api_key: StringProperty(
        name="API Key",
        description="Optional shared secret, if the server was started with --api-key",
        default="",
        subtype='PASSWORD',
    )
    request_timeout: IntProperty(
        name="Generation Timeout",
        description="Seconds to wait for one generation before giving up",
        default=900, min=10, max=7200,
    )
    extend_scene_range: BoolProperty(
        name="Extend Scene Frame Range",
        description="Grow the scene's end frame so new strips are inside the playback range",
        default=True,
    )

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "server_url")
        col.prop(self, "server_bat")
        col.prop(self, "api_key")
        col.prop(self, "request_timeout")
        col.prop(self, "extend_scene_range")


class _Defaults:
    """Used when the add-on runs without registered preferences (tests, scripts)."""
    server_url = os.environ.get("KIMODO_SERVER_URL", DEFAULT_URL)
    server_bat = os.environ.get("KIMODO_SERVER_BAT", "")
    api_key = os.environ.get("KIMODO_API_KEY", "")
    request_timeout = 900
    extend_scene_range = True


def get_prefs(context=None):
    context = context or bpy.context
    addon = context.preferences.addons.get(__package__)
    if addon is not None and addon.preferences is not None:
        return addon.preferences
    return _Defaults


def register():
    bpy.utils.register_class(KIMODO_AP_preferences)


def unregister():
    bpy.utils.unregister_class(KIMODO_AP_preferences)
