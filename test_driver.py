"""Run either the adjustment fast teacher or the final driver."""

import json
import os
from pathlib import Path
import sys

import numpy as np

import torcs_collect
from bc import BCDriver, _scalar
from gearbox import Gearbox
from td3 import TD3Model


def _gear(obs):
    raw = _scalar(obs.get("gear"), 1.0)
    speed = _scalar(obs.get("speedX"))
    rpm = _scalar(obs.get("rpm"))
    if abs(speed) > 2 or abs(rpm) > 2 or abs(raw) > 1:
        return int(np.clip(round(raw), 1, 6))
    return int(np.clip(round(raw * 6.0), 1, 6))


class Driver:
    def __init__(self, actor_path, bc_path, gearbox_path):
        self.bc = BCDriver(bc_path)
        self.td3 = TD3Model.load(actor_path)
        self.gearbox = Gearbox.load(gearbox_path)
        self.last_features = np.zeros(len(self.bc.model.feature_names), dtype=np.float32)

    def reset(self):
        self.bc.reset()
        self.gearbox.reset()

    def act(self, obs, progress_m):
        if self.td3.mode == "adjustment":
            base, features = self.bc.pedals(obs, progress_m)
            pedals = self.td3.pedals(features, progress_m, bc_pedals=base)
        else:
            features = self.bc.features(obs, progress_m)
            pedals = self.td3.pedals(features, progress_m)
        self.last_features = features.astype(np.float32, copy=True)
        self.bc.previous_action[:] = pedals
        gear = self.gearbox.command(_scalar(obs.get("speedX")) * 300.0, _scalar(obs.get("rpm")) * 21000.0, _gear(obs))
        return np.array([pedals[0], pedals[1], pedals[2], float(gear)], dtype=np.float32)


def run_one_lap(actor_path, bc_path, gearbox_path, visible=False, port=None, runtime_root=None):
    width, height = torcs_collect.DEFAULT_WATCH_SIZE
    isolated_watch = bool(visible and port is None)
    if port is None:
        port = torcs_collect.choose_watch_port() if visible else torcs_collect.DEFAULT_TORCS_CONTAINER_PORT
    return torcs_collect.run_python_driver(Driver(actor_path, bc_path, gearbox_path), visible=visible,
                                           third_person=visible, port=port, runtime_root=runtime_root,
                                           watch_width=width, watch_height=height,
                                           watch_fullscreen=torcs_collect.DEFAULT_WATCH_FULLSCREEN,
                                           container_port=torcs_collect.DEFAULT_TORCS_CONTAINER_PORT
                                           if isolated_watch else None,
                                           fresh_container=isolated_watch,
                                           allow_invalid_track_sensors_within_limit=True,
                                           ignore_wide_track_terminal=True)


def watch_model(actor_path, bc_path, gearbox_path, port=None, runtime_root=None, monitor=None, fullscreen=None):
    """Open visible TORCS with HUD on an isolated host UDP port."""

    width, height = torcs_collect.DEFAULT_WATCH_SIZE
    if fullscreen is None:
        fullscreen = torcs_collect.DEFAULT_WATCH_FULLSCREEN
    if port is None:
        port = torcs_collect.choose_watch_port()
    return torcs_collect.run_python_driver(Driver(actor_path, bc_path, gearbox_path), visible=True, third_person=True,
                                           port=port, runtime_root=runtime_root, watch_monitor=monitor,
                                           watch_width=width, watch_height=height, watch_fullscreen=fullscreen,
                                           container_port=torcs_collect.DEFAULT_TORCS_CONTAINER_PORT,
                                           fresh_container=True,
                                           allow_invalid_track_sensors_within_limit=True,
                                           ignore_wide_track_terminal=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    actor = os.environ.get("ACTOR") or (args[0] if len(args) > 0 else None)
    bc_model = os.environ.get("BC_MODEL") or (args[1] if len(args) > 1 else None)
    gearbox = os.environ.get("GEARBOX") or (args[2] if len(args) > 2 else None)
    if actor is None or bc_model is None or gearbox is None:
        raise SystemExit("usage: python test_driver.py ACTOR BC_MODEL GEARBOX")
    visible = os.environ.get("VISIBLE") == "1" or os.environ.get("WATCH") == "1"
    print(json.dumps(run_one_lap(Path(actor), Path(bc_model), Path(gearbox), visible=visible,
                                 runtime_root=os.environ.get("TORCS_RUNTIME_ROOT")), indent=2))
