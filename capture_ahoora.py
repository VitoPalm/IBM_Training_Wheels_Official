"""Collect completed Ahoora teacher laps directly through TORCS."""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np

import ahoora_java
import torcs_collect
from bc import GEARS, TRACK_LEN_M

STRICT_TRACKPOS_LIMIT = 1.0
SOURCE_NAMES = [
    *[f"track_{i}" for i in range(19)],
    "trackPos",
    "angle",
    "speedX",
    "rpm",
    *[f"gear_prev_{gear}" for gear in GEARS],
    *[f"gear_current_{gear}" for gear in GEARS],
    "speedY",
    "speedZ",
    "wheelSpinVel_0",
    "wheelSpinVel_1",
    "wheelSpinVel_2",
    "wheelSpinVel_3",
    "phase_sin",
    "phase_cos",
]


def completed_inside_track(path, trackpos_limit=STRICT_TRACKPOS_LIMIT):
    with np.load(path) as data:
        if "summary_json" not in data.files or "obs_trackPos" not in data.files:
            return False
        if not json.loads(str(data["summary_json"].item())).get("lap_completed"):
            return False
        track_pos = data["obs_trackPos"].reshape(-1)
        track_ok = track_pos.size and np.isfinite(track_pos).all() and np.max(np.abs(track_pos)) <= trackpos_limit
        sensors_ok = "obs_track" not in data.files or (
                    np.isfinite(data["obs_track"]).all() and (data["obs_track"] > 0.0).all())
        return bool(track_ok and sensors_ok)


def keep_only_completed_inside_track(out_dir, trackpos_limit=STRICT_TRACKPOS_LIMIT):
    kept = 0
    for path in sorted(Path(out_dir).glob("**/accepted_npz/*.npz")):
        if completed_inside_track(path, trackpos_limit):
            kept += 1
        else:
            path.unlink(missing_ok=True)
    return kept


def _read_csv(path):
    with path.open() as fh:
        header = next(csv.reader(fh), [])
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(header) or arr.shape[1] < 79:
        raise ValueError(f"{path}: expected Ahoora CSV rows, got shape {arr.shape}")
    return arr


def _progress(dist):
    progress = np.zeros(dist.shape[0], dtype=np.float32)
    start = float(dist[0])
    wraps = 0
    prev = start
    for i, current in enumerate(dist):
        value = float(current) + wraps * TRACK_LEN_M - start
        if current < prev - 0.5 * TRACK_LEN_M:
            # passaggio traguardo
            wraps += 1
            value = float(current) + wraps * TRACK_LEN_M - start
        progress[i] = max(0.0, value)
        prev = float(current)
    return progress


def _gear_index(values):
    lookup = {gear: i for i, gear in enumerate(GEARS)}
    raw = np.rint(values.reshape(-1)).astype(np.int64)
    return np.array([lookup.get(int(np.clip(v, -1, 6)), lookup[1]) for v in raw], dtype=np.int64)


def _one_hot(index):
    out = np.zeros((index.shape[0], len(GEARS)), dtype=np.float32)
    out[np.arange(index.shape[0]), np.clip(index, 0, len(GEARS) - 1)] = 1.0
    return out


def _features(arr, progress, rows):
    x = np.zeros((rows, len(SOURCE_NAMES)), dtype=np.float32)
    track = arr[:rows, 49:68]
    track_pos = arr[:rows, 68]
    angle = arr[:rows, 0]
    speed_x = arr[:rows, 46]
    rpm = arr[:rows, 45]
    gear = _gear_index(arr[:rows, 6])
    prev_gear = np.r_[gear[0], gear[:-1]]
    # normalizzazione sensori
    x[:, 0:19] = np.clip(track / 200.0, 0.0, 1.0)
    x[:, SOURCE_NAMES.index("trackPos")] = np.clip(track_pos, -1.21, 1.21)
    x[:, SOURCE_NAMES.index("angle")] = np.clip(angle, -np.pi, np.pi) / np.pi
    x[:, SOURCE_NAMES.index("speedX")] = np.clip(speed_x, 0.0, 300.0) / 300.0
    x[:, SOURCE_NAMES.index("rpm")] = np.clip(rpm, 0.0, 21000.0) / 21000.0
    x[:, 23:31] = _one_hot(prev_gear)
    x[:, 31:39] = _one_hot(gear)
    x[:, SOURCE_NAMES.index("speedY")] = np.clip(arr[:rows, 47], -50.0, 50.0) / 50.0
    x[:, SOURCE_NAMES.index("speedZ")] = np.clip(arr[:rows, 48], -50.0, 50.0) / 50.0
    x[:, 41:45] = np.clip(arr[:rows, 69:73], -20.0, 300.0) / 300.0
    # fase sul circuito
    phase = 2.0 * np.pi * progress[:rows] / TRACK_LEN_M
    x[:, -2] = np.sin(phase)
    x[:, -1] = np.cos(phase)
    y_cont = np.stack(
        [np.clip(arr[:rows, 78], -1.0, 1.0), np.clip(arr[:rows, 74], 0.0, 1.0), np.clip(arr[:rows, 75], 0.0, 1.0)],
        axis=1).astype(np.float32)
    y_gear = _gear_index(arr[:rows, 77])
    actions = np.c_[y_cont, np.rint(arr[:rows, 77]).astype(np.float32)]
    return x, y_cont, y_gear, actions.astype(np.float32)


def convert_csv(csv_path, out_path, *, max_lap_seconds=120.0, trackpos_limit=STRICT_TRACKPOS_LIMIT, speed_scale=1.0):
    arr = _read_csv(csv_path)
    progress = _progress(arr[:, 3])
    done = np.flatnonzero(progress >= TRACK_LEN_M)
    if done.size == 0:
        return None
    end = int(done[0])
    rows = max(0, end)
    lap_s = float(arr[end, 7] if arr[end, 7] > 0.0 else arr[end, 1])
    track_pos = arr[: end + 1, 68]
    track = arr[: end + 1, 49:68]
    max_pos = float(np.max(np.abs(track_pos))) if track_pos.size else 0.0
    # scarta giri sporchi
    if rows <= 0 or lap_s > max_lap_seconds or max_pos > trackpos_limit or not np.isfinite(track).all() or (
            track <= 0.0).any():
        return None
    x, y_cont, y_gear, actions = _features(arr, progress, rows)
    info = {"lap_completed": True, "lap_time_s": lap_s, "max_abs_trackPos": max_pos, "rows": rows,
            "source_csv": str(csv_path), "teacher_speed_scale": float(speed_scale)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        metadata_json=np.array(json.dumps({"feature_names": SOURCE_NAMES, "track": "corkscrew"})),
        summary_json=np.array(json.dumps(info)),
        x=x,
        y_cont=y_cont,
        y_gear=y_gear,
        weight=np.ones(rows, dtype=np.float32),
        actions=actions,
        progress_m=progress[:rows].astype(np.float32),
        obs_track=arr[:rows, 49:68].astype(np.float32),
        obs_trackPos=arr[:rows, 68:69].astype(np.float32),
        obs_angle=arr[:rows, 0:1].astype(np.float32),
        obs_speedX=arr[:rows, 46:47].astype(np.float32),
        obs_rpm=arr[:rows, 45:46].astype(np.float32),
        obs_gear=arr[:rows, 6:7].astype(np.float32),
        obs_speedY=arr[:rows, 47:48].astype(np.float32),
        obs_speedZ=arr[:rows, 48:49].astype(np.float32),
        obs_wheelSpinVel=arr[:rows, 69:73].astype(np.float32),
    )
    return {"path": str(out_path), **info}


def _pick_speed(rng, speed_scale, speed_range):
    if speed_range is None:
        return float(0.70 if speed_scale is None else speed_scale)
    return float(rng.uniform(float(speed_range[0]), float(speed_range[1])))


def collect_laps(
        target_laps=50,
        out_dir=None,
        speed_scale=0.70,
        speed_range=None,
        seed=None,
        name="ahoora",
        trackpos_limit=STRICT_TRACKPOS_LIMIT,
        tries=None,
        port=3001,
        runtime_root=None,
        ahoora_source_root=None,
        ahoora_build_root=None,
):
    out = Path(out_dir or Path(__file__).resolve().parent / "data/laps/ahoora_collect")
    raw = out / "raw_csv"
    accepted = out / "accepted_npz"
    raw.mkdir(parents=True, exist_ok=True)
    accepted.mkdir(parents=True, exist_ok=True)
    kept = keep_only_completed_inside_track(out, trackpos_limit)
    if kept >= target_laps:
        return kept
    ahura = ahoora_java.prepare(source_root=ahoora_source_root or ahoora_java.DEFAULT_SOURCE,
                                build_root=ahoora_build_root or ahoora_java.DEFAULT_BUILD)
    rng = random.Random(seed)
    env = torcs_collect.open_env(visible=False, port=port, runtime_root=runtime_root)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    max_attempts = int(tries if tries is not None else max(int(target_laps) * 4, int(target_laps) + 20))
    try:
        for attempt in range(1, max_attempts + 1):
            if kept >= target_laps:
                return kept
            race_id = f"{name}_{stamp}_{attempt:04d}"
            speed = _pick_speed(rng, speed_scale, speed_range)
            torcs_collect.launch_torcs(env, kill_first=True)
            proc = ahoora_java.run_episode(ahura, raw, race_id, port=port, speed_scale=speed)
            csv_path = raw / "corkscrew" / f"{race_id}.csv"
            if proc.returncode == 0 and csv_path.exists():
                row = convert_csv(csv_path, accepted / f"{race_id}.npz", trackpos_limit=trackpos_limit,
                                  speed_scale=speed)
                if row is not None:
                    kept += 1
            csv_path.unlink(missing_ok=True)
        raise RuntimeError(f"kept {kept}/{target_laps} completed Ahoora laps")
    finally:
        env.terminate()


def collect_ahoora_base(out_dir=None, counts=(2600, 650, 650), seed=20260611, runtime_root=None,
                        ahoora_source_root=None, ahoora_build_root=None):
    base = Path(out_dir or Path(__file__).resolve().parent / "data/laps/ahoora_base")
    batches = [
        ("speed070_fixed", counts[0], 0.70, None),
        ("speed070_075_random", counts[1], None, (0.70, 0.75)),
        ("speed075_080_random", counts[2], None, (0.75, 0.80)),
    ]
    total = 0
    for i, (name, laps, fixed, bounds) in enumerate(batches):
        total += collect_laps(laps, base / name, speed_scale=fixed, speed_range=bounds, seed=seed + i * 1000,
                              name=name, runtime_root=runtime_root, ahoora_source_root=ahoora_source_root,
                              ahoora_build_root=ahoora_build_root)
    return total


if __name__ == "__main__":
    collect_ahoora_base()
