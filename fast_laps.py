"""Turn fast completed TD3 traces into plain lap files."""

import json
import os
import shutil
from pathlib import Path

import numpy as np

import torcs_collect
from bc import NumpyMLP, feature_rows, reference_profile


def _link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _source_names(source_root, source_names):
    if source_names is not None:
        return list(source_names)
    source_root = Path(source_root)
    if not source_root.exists():
        return []
    return [path.name for path in sorted(source_root.iterdir()) if (path / "accepted_npz").is_dir()]


def _json(data, key):
    return json.loads(str(data[key].reshape(()))) if key in data.files else {}


def _obs(data, name, rows, width=1):
    key = f"obs_{name}"
    if key not in data.files:
        return np.zeros((rows, width), dtype=np.float32)
    arr = data[key].astype(np.float32, copy=False)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] < rows:
        pad = np.zeros((rows, arr.shape[1]), dtype=np.float32)
        pad[: arr.shape[0]] = arr
        arr = pad
    if arr.shape[1] < width:
        pad = np.zeros((arr.shape[0], width), dtype=np.float32)
        pad[:, : arr.shape[1]] = arr
        arr = pad
    return arr[:rows, :width]


def _gear_index(values):
    gears = [-1, 0, 1, 2, 3, 4, 5, 6]
    lookup = {gear: i for i, gear in enumerate(gears)}
    raw = np.rint(values.reshape(-1)).astype(np.int64)
    return np.array([lookup.get(int(np.clip(v, -1, 6)), lookup[1]) for v in raw], dtype=np.int64)


def convert_trace(path, out_path, *, bc_model, min_lap_s=90.0, max_lap_s=96.5):
    with np.load(path) as data:
        summary = _json(data, "summary_json")
        lap_s = float(summary.get("torcs_lap_seconds") or summary.get("lap_time_s") or 0.0)
        max_abs_pos = float(summary.get("max_abs_trackPos") or 0.0)
        # filtro giro valido
        if not bool(summary.get("lap_completed")) or not (min_lap_s <= lap_s <= max_lap_s) or max_abs_pos > 1.21:
            return None
        actions = data["actions"].astype(np.float32, copy=False)
        rows = int(actions.shape[0])
        if rows < 1000:
            return None
        track = _obs(data, "track", rows, 19)
        track_pos = _obs(data, "trackPos", rows).reshape(-1)
        # righe in pista
        finite = np.isfinite(track).all(axis=1) & (np.min(track, axis=1) > 0.0) & (np.abs(track_pos) <= 1.21)
        if int(np.count_nonzero(finite)) < 1000:
            return None
        progress = data["progress_m"].astype(np.float32, copy=False).reshape(-1)[:rows]
        x = feature_rows(
            track_m=track,
            track_pos=track_pos,
            angle_rad=_obs(data, "angle", rows).reshape(-1),
            speed_x=_obs(data, "speedX", rows).reshape(-1),
            speed_y=_obs(data, "speedY", rows).reshape(-1),
            speed_z=_obs(data, "speedZ", rows).reshape(-1),
            wheel_spin=_obs(data, "wheelSpinVel", rows, 4),
            progress_m=progress,
            feature_names=bc_model.feature_names,
            profile=reference_profile(bc_model),
            previous_action=actions[:, :3],
        )
    x = x[finite]
    actions = actions[finite]
    progress = progress[finite]
    y_cont = np.clip(actions[:, :3], [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]).astype(np.float32)
    y_gear = _gear_index(actions[:, 3])
    weight = np.ones(x.shape[0], dtype=np.float32)
    info = {
        "lap_completed": True,
        "lap_time_s": lap_s,
        "max_abs_trackPos": max_abs_pos,
        "rows": int(x.shape[0]),
        "source_trace": str(path),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        x=x.astype(np.float32),
        y_cont=y_cont,
        y_gear=y_gear,
        weight=weight,
        actions=actions.astype(np.float32),
        progress_m=progress.astype(np.float32),
        metadata_json=np.array(
            json.dumps({"feature_names": bc_model.feature_names, "track": "corkscrew"})),
        summary_json=np.array(json.dumps(info)),
    )
    return {"path": str(out_path), **info}


def _plain_lap_ok(path, min_lap_s, max_lap_s):
    with np.load(path) as data:
        if "summary_json" not in data.files or "x" not in data.files or "actions" not in data.files:
            return None
        info = _json(data, "summary_json")
        lap_s = float(info.get("lap_time_s") or info.get("torcs_lap_seconds") or 0.0)
        if "max_abs_trackPos" not in info:
            return None
        max_pos = float(info.get("max_abs_trackPos") or 0.0)
        # qualità minima giro
        if not bool(info.get("lap_completed")) or not (min_lap_s <= lap_s <= max_lap_s) or max_pos > 1.21:
            return None
        if data["x"].shape[0] < 1000:
            return None
        return {"lap_time_s": lap_s, "max_abs_trackPos": max_pos, "rows": int(data["x"].shape[0])}


def find_fast_laps(
        source_root,
        *,
        source_names=None,
        min_lap_s=90.0,
        max_lap_s=96.5,
):
    """Find every source lap that survived the final speed/track filter."""

    source_names = _source_names(source_root, source_names)
    found = []
    for source in source_names:
        for path in sorted((source_root / source / "accepted_npz").glob("*.npz")):
            row = _plain_lap_ok(path, min_lap_s, max_lap_s)
            if row is None:
                continue
            found.append({"source_path": str(path), "source": source, **row})
    return sorted(found, key=lambda row: (float(row["lap_time_s"]), str(row["source"]), str(row["source_path"])))


def select_fast_laps(
        source_root,
        out_dir,
        *,
        source_names=None,
        min_lap_s=90.0,
        max_lap_s=96.5,
):
    """Rebuild the fast-lap pool by keeping all source laps that pass the rule."""

    source_names = _source_names(source_root, source_names)
    accepted = out_dir / "accepted_npz"
    accepted.mkdir(parents=True, exist_ok=True)
    for old in accepted.glob("*.npz"):
        old.unlink()
    made = []
    for idx, row in enumerate(
            find_fast_laps(source_root, source_names=source_names, min_lap_s=min_lap_s, max_lap_s=max_lap_s),
            start=1):
        target = accepted / f"lap_{idx:05d}.npz"
        _link_or_copy(Path(str(row["source_path"])), target)
        saved = dict(row)
        saved.pop("source_path")
        saved["path"] = str(target)
        made.append(saved)
    counts = {source: sum(1 for row in made if row["source"] == source) for source in source_names}
    summary = {"laps": len(made), "rows": sum(int(r["rows"]) for r in made), "by_source": counts, "files": made}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return made


def mirror_lap_folder(source_dir, out_dir):
    """Mirror accepted lap NPZ files as hardlinks for the final source pool."""

    accepted = out_dir / "accepted_npz"
    accepted.mkdir(parents=True, exist_ok=True)
    for old in accepted.glob("*.npz"):
        old.unlink()
    made = []
    for path in sorted((source_dir / "accepted_npz").glob("*.npz")):
        target = accepted / path.name
        _link_or_copy(path, target)
        made.append({"path": str(target)})
    summary = {"laps": len(made), "files": made}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return made


def record_model_laps(
        actor_path,
        out_dir,
        *,
        target_laps=10,
        max_attempts=None,
        port=3001,
        visible=False,
        bc_path=None,
        gearbox_path=None,
        runtime_root=None,
):
    """Drive a Python actor in TORCS and save completed laps as plain NPZ rows."""

    from test_driver import Driver

    accepted = out_dir / "accepted_npz"
    accepted.mkdir(parents=True, exist_ok=True)
    made = []
    if bc_path is None or gearbox_path is None:
        raise ValueError("bc_path and gearbox_path are required")
    attempts = 0
    # margine per fallimenti
    max_attempts = int(max_attempts or max(int(target_laps) * 3, int(target_laps) + 5))
    while len(made) < int(target_laps) and attempts < max_attempts:
        attempts += 1
        driver = Driver(actor_path, bc_path, gearbox_path)
        rows = []

        def keep(step_driver, _obs, action, _next_obs, progress, _step):
            features = np.asarray(getattr(step_driver, "last_features"), dtype=np.float32)
            rows.append((features.copy(), np.asarray(action, dtype=np.float32).copy(), float(progress)))

        summary = torcs_collect.run_python_driver(driver, visible=visible, third_person=visible, port=port,
                                                  on_step=keep, runtime_root=runtime_root)
        if "max_abs_trackPos" not in summary:
            continue
        max_abs_pos = float(summary.get("max_abs_trackPos") or 0.0)
        if not bool(summary.get("lap_completed")) or not rows or max_abs_pos > 1.21:
            continue
        x = np.stack([row[0] for row in rows]).astype(np.float32)
        actions = np.stack([row[1] for row in rows]).astype(np.float32)
        progress = np.asarray([row[2] for row in rows], dtype=np.float32)
        info = {
            "lap_completed": True,
            "lap_time_s": summary.get("torcs_lap_seconds"),
            "max_abs_trackPos": max_abs_pos,
            "rows": int(x.shape[0]),
            "source_actor": str(actor_path),
            "bc_model": str(bc_path) if bc_path is not None else None,
            "gearbox_model": str(gearbox_path) if gearbox_path is not None else None,
            "attempt": attempts,
        }
        target = accepted / f"lap_{len(made) + 1:05d}.npz"
        bc_driver = getattr(driver, "bc", None)
        model = getattr(bc_driver, "model", None)
        feature_names = list(getattr(model, "feature_names", [f"x{i}" for i in range(x.shape[1])]))
        np.savez_compressed(
            target,
            x=x,
            y_cont=np.clip(actions[:, :3], [-1, 0, 0], [1, 1, 1]).astype(np.float32),
            y_gear=_gear_index(actions[:, 3]),
            weight=np.ones(x.shape[0], dtype=np.float32),
            actions=actions,
            progress_m=progress,
            metadata_json=np.array(json.dumps({"feature_names": feature_names, "track": "corkscrew"})),
            summary_json=np.array(json.dumps(info)),
        )
        made.append({"path": str(target), **info})
    if len(made) < int(target_laps):
        raise RuntimeError(f"recorded {len(made)}/{target_laps} completed model laps")
    (out_dir / "summary.json").write_text(json.dumps({"laps": len(made), "files": made}, indent=2))
    return made


def convert_folder(trace_folder, out_dir, *, bc_path, min_lap_s=90.0, max_lap_s=96.5):
    bc_model = NumpyMLP.load(bc_path)
    made = []
    for idx, path in enumerate(sorted(Path(trace_folder).rglob("*.npz")), start=1):
        row = convert_trace(path, out_dir / f"lap_{idx:05d}.npz", bc_model=bc_model, min_lap_s=min_lap_s,
                            max_lap_s=max_lap_s)
        if row is not None:
            made.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"laps": len(made), "rows": sum(int(r["rows"]) for r in made), "files": made}, indent=2))
    return made
