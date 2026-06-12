"""Behavior cloning and the 51 racing features used by every actor."""

import json
import math
from pathlib import Path

import numpy as np

TRACK_LEN_M = 3608.15
GEARS = [-1, 0, 1, 2, 3, 4, 5, 6]
TRACK_NAMES = [f"track_{i}" for i in range(19)]
REF_NAMES = ["ref_speedX", "ref_trackPos", "ref_angle", "speedX_error_to_ref", "trackPos_error_to_ref",
             "angle_error_to_ref"] + [
                name for meters in (20, 40) for name in
                (f"ref_speedX_p{meters}m", f"ref_trackPos_p{meters}m", f"ref_angle_p{meters}m",
                 f"ref_speedX_delta_p{meters}m", f"ref_trackPos_delta_p{meters}m", f"ref_angle_delta_p{meters}m")
            ]
PREV_ACTION_NAMES = ["prev_steer", "prev_accel", "prev_brake"]
FEATURES = [
    *TRACK_NAMES,
    "trackPos",
    "angle",
    "speedX",
    "speedY",
    "speedZ",
    "wheelSpinVel_0",
    "wheelSpinVel_1",
    "wheelSpinVel_2",
    "wheelSpinVel_3",
    "phase_sin",
    "phase_cos",
    *REF_NAMES,
    *PREV_ACTION_NAMES,
]


def _scalar(value, default=0.0):
    try:
        return float(np.asarray(value).reshape(-1)[0])
    except Exception:
        return default


def _interp(phase_m, centers_m, values):
    # interpolazione circolare
    phase = np.mod(np.asarray(phase_m, dtype=np.float32), TRACK_LEN_M)
    centers = np.asarray(centers_m, dtype=np.float32).reshape(-1)
    vals = np.asarray(values, dtype=np.float32).reshape(-1)
    if centers.size == 0:
        return np.zeros_like(phase, dtype=np.float32)
    order = np.argsort(centers)
    centers = centers[order]
    vals = vals[order]
    xp = np.r_[centers - TRACK_LEN_M, centers, centers + TRACK_LEN_M]
    fp = np.r_[vals, vals, vals]
    return np.interp(phase, xp, fp).astype(np.float32)


def reference_profile(model_or_metadata):
    meta = model_or_metadata.metadata if hasattr(model_or_metadata, "metadata") else model_or_metadata
    prep = meta.get("preprocessing", {}) if isinstance(meta, dict) else {}
    profile = prep.get("ahoora_reference_profile") if isinstance(prep, dict) else None
    return profile if isinstance(profile, dict) else None


class NumpyMLP:
    def __init__(self, weights, biases, metadata):
        self.weights = weights
        self.biases = biases
        self.metadata = metadata
        self.feature_names = [str(x) for x in metadata.get("feature_names", FEATURES)]
        self.cont_dim = int(weights[-1].shape[1] - len(GEARS))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        metadata = json.loads(str(data["metadata_json"]))
        keys = sorted([k for k in data.files if k.startswith("W")], key=lambda k: int(k[1:]))
        weights = [data[k].astype(np.float32) for k in keys]
        biases = [data[f"b{k[1:]}"].astype(np.float32) for k in keys]
        return cls(weights, biases, metadata)

    def raw(self, x):
        h = np.asarray(x, dtype=np.float32)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(h @ w + b, 0.0)
        return h @ self.weights[-1] + self.biases[-1]

    def pedals(self, x):
        out = self.raw(np.asarray(x, dtype=np.float32).reshape(1, -1))[0, :3].copy()
        return clip_pedals(out)


def clip_pedals(pedals):
    out = np.asarray(pedals, dtype=np.float32).copy()
    out[0] = np.clip(out[0], -1.0, 1.0)
    out[1] = np.clip(out[1], 0.0, 1.0)
    out[2] = np.clip(out[2], 0.0, 1.0)
    return out.astype(np.float32)


def _apply_reference(x, names, progress_m, profile):
    if not profile:
        return
    where = {name: i for i, name in enumerate(names)}
    if "ref_speedX" not in where:
        return
    centers = np.asarray(profile["centers_m"], dtype=np.float32)
    speed = np.asarray(profile["ref_speedX"], dtype=np.float32)
    pos = np.asarray(profile["ref_trackPos"], dtype=np.float32)
    angle = np.asarray(profile["ref_angle"], dtype=np.float32)
    # riferimenti locali
    rs = _interp(progress_m, centers, speed)
    rp = _interp(progress_m, centers, pos)
    ra = _interp(progress_m, centers, angle)
    x[:, where["ref_speedX"]] = np.clip(rs, 0.0, 1.0)
    x[:, where["ref_trackPos"]] = np.clip(rp, -1.0, 1.0)
    x[:, where["ref_angle"]] = np.clip(ra, -1.0, 1.0)
    # errori dal riferimento
    x[:, where["speedX_error_to_ref"]] = np.clip(x[:, where["speedX"]] - rs, -1.0, 1.0)
    x[:, where["trackPos_error_to_ref"]] = np.clip(x[:, where["trackPos"]] - rp, -1.0, 1.0)
    x[:, where["angle_error_to_ref"]] = np.clip(x[:, where["angle"]] - ra, -1.0, 1.0)
    for meters in (20, 40):
        suffix = f"p{meters}m"
        rs2 = _interp(progress_m + meters, centers, speed)
        rp2 = _interp(progress_m + meters, centers, pos)
        ra2 = _interp(progress_m + meters, centers, angle)
        for name, val in [
            (f"ref_speedX_{suffix}", np.clip(rs2, 0.0, 1.0)),
            (f"ref_trackPos_{suffix}", np.clip(rp2, -1.0, 1.0)),
            (f"ref_angle_{suffix}", np.clip(ra2, -1.0, 1.0)),
            (f"ref_speedX_delta_{suffix}", np.clip(rs2 - rs, -1.0, 1.0)),
            (f"ref_trackPos_delta_{suffix}", np.clip(rp2 - rp, -1.0, 1.0)),
            (f"ref_angle_delta_{suffix}", np.clip(ra2 - ra, -1.0, 1.0)),
        ]:
            if name in where:
                x[:, where[name]] = val


def _metadata(data):
    if "metadata_json" not in data.files:
        return {}
    try:
        return json.loads(str(data["metadata_json"]))
    except Exception:
        return {}


def _source_names(data, width, fallback):
    names = _metadata(data).get("feature_names")
    if isinstance(names, list) and len(names) == width:
        return [str(name) for name in names]
    return fallback if len(fallback) == width else []


def _fill_profile(values, filled):
    if filled.all():
        return values.astype(np.float32)
    known = np.flatnonzero(filled)
    if known.size == 0:
        raise RuntimeError("cannot build Ahoora reference profile without valid rows")
    n = values.shape[0]
    xp = np.r_[known - n, known, known + n]
    fp = np.r_[values[known], values[known], values[known]]
    return np.interp(np.arange(n), xp, fp).astype(np.float32)


def build_reference_profile(lap_folder, *, bin_width_m=2.0):
    bins = int(math.ceil(TRACK_LEN_M / float(bin_width_m)))
    edges = np.linspace(0.0, TRACK_LEN_M, bins + 1, dtype=np.float32)
    centers = ((edges[:-1] + edges[1:]) * 0.5).astype(np.float32)
    # media per tratto pista
    sums = np.zeros((bins, 3), dtype=np.float64)
    counts = np.zeros(bins, dtype=np.int64)
    source_rows = 0
    for path in sorted(Path(lap_folder).rglob("*.npz")):
        with np.load(path) as data:
            if "x" not in data.files or "progress_m" not in data.files:
                continue
            x = data["x"].astype(np.float32, copy=False)
            names = _source_names(data, x.shape[1], FEATURES)
            where = {name: i for i, name in enumerate(names)}
            if not all(name in where for name in ("speedX", "trackPos", "angle")):
                continue
            progress = data["progress_m"].astype(np.float32, copy=False).reshape(-1)
            rows = min(x.shape[0], progress.shape[0])
            vals = np.stack([x[:rows, where["speedX"]], x[:rows, where["trackPos"]], x[:rows, where["angle"]]], axis=1)
            finite = np.isfinite(progress[:rows]) & np.isfinite(vals).all(axis=1)
            if not np.any(finite):
                continue
            phase = np.mod(progress[:rows][finite], TRACK_LEN_M)
            idx = np.clip(np.searchsorted(edges, phase, side="right") - 1, 0, bins - 1)
            np.add.at(sums, idx, vals[finite].astype(np.float64))
            np.add.at(counts, idx, 1)
            source_rows += rows
    if int(counts.sum()) == 0:
        raise RuntimeError(f"no Ahoora rows with progress under {lap_folder}")
    means = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
    filled = counts > 0
    return {
        "bin_width_m": float(bin_width_m),
        "centers_m": centers.tolist(),
        **{name: _fill_profile(means[:, i], filled).tolist() for i, name in
           enumerate(("ref_speedX", "ref_trackPos", "ref_angle"))},
        "source_rows": int(source_rows),
        "valid_rows": int(counts.sum()),
    }


def feature_rows(
        *,
        track_m,
        track_pos,
        angle_rad,
        speed_x,
        speed_y,
        speed_z,
        wheel_spin,
        progress_m,
        feature_names=FEATURES,
        profile=None,
        previous_action=None,
):
    rows = int(np.asarray(track_m).shape[0])
    names = list(feature_names)
    where = {name: i for i, name in enumerate(names)}
    x = np.zeros((rows, len(names)), dtype=np.float32)
    track = np.asarray(track_m, dtype=np.float32).reshape(rows, 19)
    wheel = np.asarray(wheel_spin, dtype=np.float32).reshape(rows, 4)
    for i, name in enumerate(TRACK_NAMES):
        if name in where:
            x[:, where[name]] = np.clip(track[:, i] / 200.0, 0.0, 1.0)
    scalars = {
        "trackPos": np.clip(track_pos, -1.21, 1.21),
        "angle": np.clip(angle_rad, -math.pi, math.pi) / math.pi,
        "speedX": np.clip(speed_x, 0.0, 300.0) / 300.0,
        "speedY": np.clip(speed_y, -50.0, 50.0) / 50.0,
        "speedZ": np.clip(speed_z, -50.0, 50.0) / 50.0,
    }
    for name, values in scalars.items():
        if name in where:
            x[:, where[name]] = np.asarray(values, dtype=np.float32).reshape(rows)
    for i in range(4):
        name = f"wheelSpinVel_{i}"
        if name in where:
            x[:, where[name]] = np.clip(wheel[:, i], -20.0, 300.0) / 300.0
    # fase ciclica pista
    phase = 2.0 * math.pi * (np.mod(progress_m, TRACK_LEN_M) / TRACK_LEN_M)
    if "phase_sin" in where:
        x[:, where["phase_sin"]] = np.sin(phase)
    if "phase_cos" in where:
        x[:, where["phase_cos"]] = np.cos(phase)
    _apply_reference(x, names, np.asarray(progress_m, dtype=np.float32).reshape(rows), profile)
    prev = np.zeros((rows, 3), dtype=np.float32)
    if previous_action is not None:
        src = np.asarray(previous_action, dtype=np.float32).reshape(rows, -1)[:, :3]
        if rows > 1:
            prev[1:] = src[:-1]
    for i, name in enumerate(["prev_steer", "prev_accel", "prev_brake"]):
        if name in where:
            lo, hi = (-1.0, 1.0) if i == 0 else (0.0, 1.0)
            x[:, where[name]] = np.clip(prev[:, i], lo, hi)
    return x


def features_from_obs(obs, *, model, progress_m, previous_action):
    track = np.asarray(obs.get("track", np.zeros(19)), dtype=np.float32).reshape(-1)
    if track.size < 19:
        track = np.pad(track, (0, 19 - track.size))
    wheel = np.asarray(obs.get("wheelSpinVel", np.zeros(4)), dtype=np.float32).reshape(-1)
    if wheel.size < 4:
        wheel = np.pad(wheel, (0, 4 - wheel.size))
    row = feature_rows(
        track_m=track.reshape(1, 19) * 200.0,
        track_pos=np.array([_scalar(obs.get("trackPos"))], dtype=np.float32),
        angle_rad=np.array([_scalar(obs.get("angle")) * math.pi], dtype=np.float32),
        speed_x=np.array([_scalar(obs.get("speedX")) * 300.0], dtype=np.float32),
        speed_y=np.array([_scalar(obs.get("speedY")) * 50.0], dtype=np.float32),
        speed_z=np.array([_scalar(obs.get("speedZ")) * 50.0], dtype=np.float32),
        wheel_spin=wheel.reshape(1, 4) * 300.0,
        progress_m=np.array([progress_m], dtype=np.float32),
        feature_names=model.feature_names,
        profile=reference_profile(model),
        previous_action=None,
    )[0]
    for i, name in enumerate(["prev_steer", "prev_accel", "prev_brake"]):
        if name in model.feature_names:
            lo, hi = (-1.0, 1.0) if i == 0 else (0.0, 1.0)
            row[model.feature_names.index(name)] = np.clip(previous_action[i], lo, hi)
    return row


class BCDriver:
    def __init__(self, model_path):
        self.model = NumpyMLP.load(model_path)
        self.previous_action = np.zeros(3, dtype=np.float32)

    def reset(self):
        self.previous_action[:] = 0.0

    def features(self, obs, progress_m):
        return features_from_obs(obs, model=self.model, progress_m=progress_m, previous_action=self.previous_action)

    def pedals(self, obs, progress_m):
        x = self.features(obs, progress_m)
        pedals = self.model.pedals(x)
        self.previous_action[:] = pedals
        return pedals, x


def _load_one_lap(path, model):
    with np.load(path) as data:
        if "x" not in data.files:
            return None
        source_x = data["x"].astype(np.float32)
        actions = data["actions"][:, :3].astype(np.float32) if "actions" in data.files else data["y_cont"][
            :, :3].astype(np.float32)
        source_names = _source_names(data, source_x.shape[1], model.feature_names)
        if source_names == model.feature_names:
            x = source_x.copy()
        else:
            source_index = {name: i for i, name in enumerate(source_names)}
            allowed_missing = set(REF_NAMES) | set(PREV_ACTION_NAMES)
            bad_missing = [name for name in model.feature_names if
                           name not in source_index and name not in allowed_missing]
            if bad_missing:
                raise ValueError(f"{path}: cannot build requested features, missing {bad_missing}")
            x = np.zeros((source_x.shape[0], len(model.feature_names)), dtype=np.float32)
            for dst, name in enumerate(model.feature_names):
                if name in source_index:
                    x[:, dst] = source_x[:, source_index[name]]
        if "progress_m" in data.files and reference_profile(model):
            _apply_reference(x, model.feature_names, data["progress_m"].astype(np.float32), reference_profile(model))
        if "actions" in data.files:
            prev = np.zeros_like(actions)
            if actions.shape[0] > 1:
                prev[1:] = actions[:-1]
            for i, name in enumerate(PREV_ACTION_NAMES):
                if name in model.feature_names:
                    lo, hi = (-1.0, 1.0) if i == 0 else (0.0, 1.0)
                    x[:, model.feature_names.index(name)] = np.clip(prev[:, i], lo, hi)
        weight = data["weight"].astype(np.float32) if "weight" in data.files else np.ones(x.shape[0], dtype=np.float32)
        progress = data["progress_m"].astype(np.float32) if "progress_m" in data.files else np.zeros(x.shape[0],
                                                                                                     dtype=np.float32)
        return x, actions, weight, progress


def _roots(folder):
    return [Path(p) for p in folder] if isinstance(folder, (list, tuple)) else [Path(folder)]


def _lap_arrays(folder, model):
    laps = []
    for root in _roots(folder):
        for path in sorted(root.rglob("*.npz")):
            row = _load_one_lap(path, model)
            if row is not None:
                laps.append(row)
    if not laps:
        raise FileNotFoundError(f"no lap npz files under {folder}")
    return laps


def load_laps(folder, *, model):
    xs = []
    ys = []
    weights = []
    progress = []
    for x, actions, weight, phase in _lap_arrays(folder, model):
        xs.append(x)
        ys.append(actions)
        weights.append(weight)
        progress.append(phase)
    if not xs:
        raise FileNotFoundError(f"no lap npz files under {folder}")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(weights), np.concatenate(progress)


def _save_net(net, out_path, metadata):
    payload = {"metadata_json": np.array(json.dumps(metadata))}
    for i, layer in enumerate([m for m in net if hasattr(m, "weight")]):
        payload[f"W{i}"] = layer.weight.detach().cpu().numpy().T.astype(np.float32)
        payload[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def _net(input_dim, hidden, out_dim=11):
    import torch
    from torch import nn

    layers = []
    last = input_dim
    for width in hidden:
        layers += [nn.Linear(last, int(width)), nn.ReLU()]
        last = int(width)
    layers.append(nn.Linear(last, out_dim))
    model = nn.Sequential(*layers)
    model[-1].weight.data[3:].zero_()
    model[-1].bias.data[3:].zero_()
    return torch, model


def _huber_loss(torch, pred, target, weight, component):
    deltas = torch.tensor([0.18, 0.22, 0.12], dtype=torch.float32).reshape(1, 3)
    err = pred - target
    abs_err = torch.abs(err)
    # Huber: outlier meno pesanti
    loss = torch.where(abs_err <= deltas, 0.5 * err * err, deltas * (abs_err - 0.5 * deltas))
    return torch.mean(torch.mean(loss * component, 1) * weight)


def _eval_bc(torch, net, x, y, component, batch_size):
    pred = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            pred.append(net(torch.tensor(x[start: start + batch_size], dtype=torch.float32))[:, :3].numpy())
    err = np.abs(np.concatenate(pred) - y)
    mae = err.mean(axis=0)
    return {"mae": mae.tolist(), "score": float(np.sum(mae * component.reshape(3)))}


def train_bc(
        lap_folder,
        out_path,
        init_path=None,
        feature_names=None,
        hidden=None,
        epochs=5,
        settings=None,
):
    settings = dict(settings or {})
    batch_size = int(settings.get("batch_size", 65536))
    eval_batch_size = int(settings.get("eval_batch_size", batch_size * 4))
    lr = float(settings.get("lr", 7e-5))
    weight_decay = float(settings.get("weight_decay", 1e-5))
    component_weights = settings.get("component_weights")
    valid_fraction = float(settings.get("valid_fraction", 0.12))
    input_noise = float(settings.get("input_noise", 0.0))
    prev_action_dropout = float(settings.get("prev_action_dropout", 0.0))
    hotspot = settings.get("hotspot", {})
    hotspot_center_m = float(hotspot.get("center_m", 0.0))
    hotspot_radius_m = float(hotspot.get("radius_m", 0.0))
    hotspot_weight = float(hotspot.get("weight", 1.0))
    over = settings.get("overspeed", {})
    under = settings.get("underspeed", {})
    reference_overspeed_prob = float(over.get("prob", 0.0))
    reference_overspeed_min = float(over.get("min", 0.06))
    reference_overspeed_max = float(over.get("max", 0.45))
    reference_overspeed_brake_gain = float(over.get("brake_gain", 2.4))
    reference_overspeed_accel_cap = float(over.get("accel_cap", 0.05))
    reference_underspeed_prob = float(under.get("prob", 0.0))
    reference_underspeed_min = float(under.get("min", 0.04))
    reference_underspeed_max = float(under.get("max", 0.35))
    reference_underspeed_accel_gain = float(under.get("accel_gain", 2.4))
    reference_underspeed_brake_cap = float(under.get("brake_cap", 0.02))
    seed = int(settings.get("seed", 20260611))
    if init_path is None:
        names = list(feature_names or FEATURES)
        profile = build_reference_profile(lap_folder)
        meta = {"feature_names": names, "hidden": hidden or [512, 512, 256, 128],
                "preprocessing": {"ahoora_reference_profile": profile}}
        model = type("LapSpec", (), {"feature_names": names, "metadata": meta})()
    else:
        model = NumpyMLP.load(init_path)
        names = model.feature_names
        hidden = hidden or [w.shape[1] for w in model.weights[:-1]]
        profile = reference_profile(model)
        meta = {"feature_names": names, "hidden": hidden,
                "preprocessing": dict(model.metadata.get("preprocessing", {}))}
    torch, net = _net(len(names), hidden or [512, 512, 256, 128])
    if init_path is not None:
        for layer, ow, ob in zip([m for m in net if hasattr(m, "weight")], model.weights, model.biases):
            if layer.weight.shape == ow.T.shape:
                layer.weight.data[:] = torch.tensor(ow.T)
                layer.bias.data[:] = torch.tensor(ob)
    laps = _lap_arrays(lap_folder, model)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(laps))
    n_valid = max(1, int(round(len(laps) * valid_fraction))) if len(laps) > 1 else 1
    valid_ids = set(order[:n_valid])
    train_laps = [lap for i, lap in enumerate(laps) if i not in valid_ids] or laps
    valid_laps = [lap for i, lap in enumerate(laps) if i in valid_ids]
    x = np.concatenate([lap[0] for lap in train_laps])
    y = np.concatenate([lap[1] for lap in train_laps])
    w = np.concatenate([lap[2] for lap in train_laps]).astype(np.float32)
    progress = np.concatenate([lap[3] for lap in train_laps]).astype(np.float32)
    vx = np.concatenate([lap[0] for lap in valid_laps])
    vy = np.concatenate([lap[1] for lap in valid_laps])
    if hotspot_radius_m > 0.0 and hotspot_weight != 1.0:
        # più peso alla curva
        dist = np.abs(((progress - hotspot_center_m + TRACK_LEN_M / 2) % TRACK_LEN_M) - TRACK_LEN_M / 2)
        w[dist <= hotspot_radius_m] *= float(hotspot_weight)
    w = np.clip(w, 0.05, 16.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    raw_component = np.asarray(component_weights or (1.0, 1.0, 1.0), dtype=np.float32)
    # pesi canali normalizzati
    component_np = raw_component / max(float(raw_component.mean()), 1e-6)
    component = torch.tensor(component_np, dtype=torch.float32).reshape(1, 3)
    prob = w.astype(np.float64) / float(w.sum())
    steps = max(1, int(math.ceil(x.shape[0] / batch_size)))
    speed_i = names.index("speedX") if "speedX" in names else -1
    ref_i = names.index("ref_speedX") if "ref_speedX" in names else -1
    err_i = names.index("speedX_error_to_ref") if "speedX_error_to_ref" in names else -1
    prev_i = [names.index(name) for name in PREV_ACTION_NAMES if name in names]
    best_score = float("inf")
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    history = []
    for epoch in range(1, int(epochs) + 1):
        for _step in range(steps):
            idx = rng.choice(x.shape[0], size=min(batch_size, x.shape[0]), replace=True, p=prob)
            xb = x[idx].copy()
            yb = y[idx].copy()
            wb = torch.tensor(w[idx] / max(float(w.mean()), 1e-6), dtype=torch.float32)
            if speed_i >= 0 and ref_i >= 0 and err_i >= 0:
                # simula troppo veloce
                mask = rng.random(idx.shape[0]) < reference_overspeed_prob
                if np.any(mask):
                    ref = xb[mask, ref_i]
                    xb[mask, speed_i] = np.clip(ref + rng.uniform(reference_overspeed_min, reference_overspeed_max,
                                                                  size=int(mask.sum())).astype(np.float32), 0.0, 1.0)
                    xb[mask, err_i] = np.clip(xb[mask, speed_i] - ref, -1.0, 1.0)
                    yb[mask, 1] = np.minimum(yb[mask, 1], reference_overspeed_accel_cap)
                    # più errore, più freno
                    yb[mask, 2] = np.maximum(yb[mask, 2], np.clip(
                        (xb[mask, err_i] - reference_overspeed_min * 0.35) * reference_overspeed_brake_gain, 0.0, 1.0))
                # simula troppo lento
                under = (rng.random(idx.shape[0]) < reference_underspeed_prob) & ~mask
                if np.any(under):
                    ref = xb[under, ref_i]
                    xb[under, speed_i] = np.clip(ref - rng.uniform(reference_underspeed_min, reference_underspeed_max,
                                                                   size=int(under.sum())).astype(np.float32), 0.0, 1.0)
                    xb[under, err_i] = np.clip(xb[under, speed_i] - ref, -1.0, 1.0)
                    # accelera se lento
                    yb[under, 1] = np.maximum(yb[under, 1],
                                              np.clip(0.35 - xb[under, err_i] * reference_underspeed_accel_gain, 0.0,
                                                      1.0))
                    yb[under, 2] = np.minimum(yb[under, 2], reference_underspeed_brake_cap)
            if prev_action_dropout > 0.0 and prev_i:
                # evita memoria fragile
                drop = rng.random(idx.shape[0]) < prev_action_dropout
                xb[np.ix_(drop, prev_i)] = 0.0
            if input_noise > 0.0:
                # robustezza al rumore
                xb += rng.normal(0.0, input_noise, size=xb.shape).astype(np.float32)
                np.clip(xb, -1.0, 1.0, out=xb)
            pred = net(torch.tensor(xb, dtype=torch.float32))[:, :3]
            loss = _huber_loss(torch, pred, torch.tensor(yb, dtype=torch.float32), wb, component)
            opt.zero_grad()
            loss.backward()
            opt.step()
        row = {"epoch": epoch, **_eval_bc(torch, net, vx, vy, component_np, eval_batch_size)}
        history.append(row)
        if row["score"] < best_score:
            best_score = float(row["score"])
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    meta.update({
        "trainer": "torch_mlp_export",
        "export_version": "torch_bc_mlp_export_v1",
        "feature_names": names,
        "hidden": hidden or [512, 512, 256, 128],
        "training": {
            "init_model": str(init_path) if init_path is not None else None,
            "epochs_requested": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "component_weights": raw_component.tolist(),
            "input_noise": float(input_noise),
            "prev_action_dropout": float(prev_action_dropout),
            "hotspot": {"center_m": float(hotspot_center_m), "radius_m": float(hotspot_radius_m),
                        "weight": float(hotspot_weight)},
            "reference_overspeed_prob": float(reference_overspeed_prob),
            "reference_underspeed_prob": float(reference_underspeed_prob),
            "seed": int(seed),
        },
        "report": {"best_score": best_score, "history": history},
    })
    _save_net(net, out_path, meta)
