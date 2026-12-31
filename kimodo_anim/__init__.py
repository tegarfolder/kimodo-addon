# SPDX-License-Identifier: GPL-3.0-or-later
"""Kimodo: describe a motion, get an NLA strip.

Workflow:
  1. Spawn Kimodo Rig: builds an armature with the Kimodo skeleton.
  2. Type a prompt and click Generate Animation: the Kimodo server makes the
     motion, the add-on turns it into an Action named after the prompt and
     adds it to the rig's NLA.
  3. Type the next prompt: the new clip is placed after the last strip and
     continues from its final pose, so the strips combine into one sequence.
  4. Retarget to Mixamo: copies the sequence to a Mixamo character.
"""

from . import operators, prefs, props, ui

_modules = (prefs, props, operators, ui)


def register():
    for m in _modules:
        m.register()


def unregister():
    for m in reversed(_modules):
        m.unregister()
