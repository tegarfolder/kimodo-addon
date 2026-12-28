"""Placing generated actions as NLA strips."""

from __future__ import annotations

import math

TRACK_NAME = "Kimodo"
TAIL_KEY = "_kimodo_tail"


def all_strips(rig):
    ad = rig.animation_data
    if ad is None:
        return []
    return [(track, strip) for track in ad.nla_tracks for strip in track.strips]


def last_strip_end(rig):
    ends = [s.frame_end for _, s in all_strips(rig)]
    return max(ends) if ends else None


def previous_strip(rig, start_frame):
    """The strip that ends last at or before start_frame (+1 frame of slack)."""
    best = None
    for _, strip in all_strips(rig):
        if strip.frame_end <= start_frame + 1.0 and (best is None or strip.frame_end > best.frame_end):
            best = strip
    return best


def append_frame(rig, scene, step):
    """First free frame after the last strip, one source frame after its end."""
    end = last_strip_end(rig)
    if end is None:
        return scene.frame_start
    return int(math.ceil(end + step - 1e-4))


def push_action(rig, action, slot, start_frame, name=None):
    """Add `action` as a strip starting at start_frame on a Kimodo track.

    Strips go on the first Kimodo track with room; a new track is created on
    top when they would overlap.
    """
    ad = rig.animation_data or rig.animation_data_create()
    start = int(round(start_frame))
    name = name or action.name

    strip = None
    track = None
    for tr in ad.nla_tracks:
        if not tr.name.startswith(TRACK_NAME) or tr.lock:
            continue
        try:
            strip = tr.strips.new(name, start, action)
            track = tr
            break
        except RuntimeError:
            continue
    if strip is None:
        track = ad.nla_tracks.new()
        track.name = TRACK_NAME
        strip = track.strips.new(name, start, action)

    if slot is not None and hasattr(strip, "action_slot"):
        try:
            strip.action_slot = slot
        except (AttributeError, TypeError, RuntimeError):
            pass

    strip.blend_type = 'REPLACE'
    strip.extrapolation = 'HOLD_FORWARD'
    # Only the first strip of a track may hold backwards in time.
    ordered = sorted(track.strips, key=lambda s: s.frame_start)
    for i, s in enumerate(ordered):
        if i == 0 and s.extrapolation == 'HOLD_FORWARD':
            s.extrapolation = 'HOLD'
        elif i > 0 and s.extrapolation == 'HOLD':
            s.extrapolation = 'HOLD_FORWARD'
    return track, strip
