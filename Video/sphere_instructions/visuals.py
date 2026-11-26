"""Pictures for the 360-camera instruction video.

Everything is the swarm video's (participant_instructions/visuals.py: the controller photo, the city maps, the
overlays, the clip grid), pointed at this video's own footage/. Only what a swarm has no use for is added here.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

import vidkit as vk
from vidkit import ACCENT, INK, MUTED, PANEL, View, ease

HERE = os.path.dirname(os.path.abspath(__file__))
_BASE_PATH = os.path.join(os.path.dirname(HERE), "participant_instructions", "visuals.py")
_spec = importlib.util.spec_from_file_location("swarm_video_visuals", _BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
base.FOOTAGE_DIR = os.path.join(HERE, "footage")


VISUALS = dict(base.VISUALS)
OVERLAYS = dict(base.OVERLAYS)
