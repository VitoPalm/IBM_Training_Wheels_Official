"""One tiny TD3 module used twice: adjusted Ahoora teacher first, full driver later."""

from pathlib import Path

import numpy as np

from bc import NumpyMLP, _apply_reference, clip_pedals, load_laps, reference_profile


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    # transizione morbida
    return x * x * (3.0 - 2.0 * x)


def hard_gate(progress_m, gate=None):
    gate = dict(gate or {})
    start = float(gate.get("start_m", 2200.0))
    end = float(gate.get("end_m", 2675.0))
    fade = float(gate.get("fade_m", 160.0))
    p = np.asarray(progress_m, dtype=np.float32)
    return np.minimum(smoothstep((p - (start - fade)) / fade), smoothstep(((end + fade) - p) / fade))


def adjustment_limits(progress_m, limits=None):
    limits = dict(limits or {})
    gate = hard_gate(progress_m, limits.get("hard_section")).reshape(-1, 1)
    steer = float(limits.get("steer", 0.15))
    accel = float(limits.get("accel", 0.22))
    brake = float(limits.get("brake", 0.25))
    outside = float(limits.get("outside", 0.325))
    # correzioni maggiori nel tratto duro
    mult = outside + (1.0 - outside) * gate
    return np.asarray([steer, accel, brake], dtype=np.float32).reshape(1, 3) * mult


def window_gate(progress_m, start, end, fade):
    p = np.asarray(progress_m, dtype=np.float32)
    return np.minimum(smoothstep((p - (start - fade)) / fade), smoothstep(((end + fade) - p) / fade))


def action_mix(progress_m, mix, start, full, suppress_windows, fade):
    p = np.asarray(progress_m, dtype=np.float32)
    # mix cresce col progresso
    out = mix * np.clip((p - start) / max(full - start, 1e-6), 0.0, 1.0)
    for win_start, win_end, mult in suppress_windows:
        gate = window_gate(p, win_start, win_end, fade)
        # taglio zone rischiose
        out *= 1.0 - gate + gate * mult
    return out.reshape(-1, 1).astype(np.float32)


def late_gate(progress_m, gate_m):
    start, full, release, end = gate_m
    p = np.asarray(progress_m, dtype=np.float32)
    up = np.clip((p - start) / max(full - start, 1e-6), 0.0, 1.0)
    down = np.clip((end - p) / max(end - release, 1e-6), 0.0, 1.0)
    return np.minimum(up, down).reshape(-1, 1).astype(np.float32)


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_actor(obs_dim, hidden, mode):
    torch, nn = _torch()

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            last = int(obs_dim)
            for width in hidden:
                layers += [nn.Linear(last, int(width)), nn.ReLU()]
                last = int(width)
            layers.append(nn.Linear(last, 3))
            self.net = nn.Sequential(*layers)
            self.mode = mode

        def forward(self, obs):
            raw = self.net(obs)
            if self.mode == "adjustment":
                return torch.tanh(raw)
            steer = torch.clamp(raw[:, 0:1], -1.0, 1.0)
            accel = torch.clamp(raw[:, 1:2], 0.0, 1.0)
            brake = torch.clamp(raw[:, 2:3], 0.0, 1.0)
            return torch.cat([steer, accel, brake], dim=-1)

    return Actor()


def build_critic(obs_dim, hidden):
    _torch_mod, nn = _torch()

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            last = int(obs_dim) + 3
            for width in hidden:
                layers += [nn.Linear(last, int(width)), nn.ReLU()]
                last = int(width)
            layers.append(nn.Linear(last, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, obs, action):
            return self.net(_torch_mod.cat([obs, action], dim=-1)).squeeze(-1)

    return Critic()


def _mode_from_checkpoint(ckpt):
    version = str(ckpt.get("version") or ckpt.get("metadata", {}).get("version") or "")
    return "full" if "full" in version else "adjustment"


class TD3Model:
    def __init__(self, actor, metadata, mode):
        self.actor = actor
        self.metadata = metadata
        self.mode = mode

    @classmethod
    def load(cls, path, *, mode=None):
        torch, _nn = _torch()
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        metadata = dict(ckpt.get("metadata", {}))
        mode = mode or _mode_from_checkpoint(ckpt)
        hidden = [int(x) for x in metadata.get("training", {}).get("hidden", [512, 512, 256, 128])]
        obs_dim = len(metadata.get("feature_names", [])) or 51
        actor = build_actor(obs_dim, hidden, mode)
        actor.load_state_dict(ckpt["actor_state_dict"])
        actor.eval()
        return cls(actor, metadata, mode)

    def raw(self, features):
        torch, _nn = _torch()
        with torch.no_grad():
            out = self.actor(torch.tensor(features.reshape(1, -1), dtype=torch.float32))[0]
        return out.detach().cpu().numpy().astype(np.float32)

    def pedals(self, features, progress_m, bc_pedals=None):
        out = self.raw(features)
        if self.mode == "adjustment":
            if bc_pedals is None:
                raise ValueError("adjustment TD3 needs BC pedals")
            limits = self.metadata.get("training", {}).get("adjustment_limits")
            return clip_pedals(np.asarray(bc_pedals, dtype=np.float32) + out * adjustment_limits(progress_m, limits)[0])
        return clip_pedals(out)


def save_policy(path, actor, *, mode, bc_path, feature_names, training, gearbox_path=None):
    torch, _nn = _torch()
    metadata = {
        "version": "td3_full_driver_v1" if mode == "full" else "td3_adjusted_driver_v1",
        "algorithm": "simple official TD3 path",
        "bc_model": str(bc_path),
        "feature_names": list(feature_names),
        "track": "corkscrew",
        "car": "car1-ow1",
        "track_angles": "ahoora_native",
        "training": training,
    }
    if gearbox_path is not None:
        metadata["gearbox_profile"] = str(gearbox_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": metadata["version"], "actor_state_dict": actor.state_dict(), "metadata": metadata}, path)


def copy_bc_to_actor(bc_path, out_path, *, gearbox_path=None):
    torch, _nn = _torch()
    bc = NumpyMLP.load(bc_path)
    hidden = [w.shape[1] for w in bc.weights[:-1]]
    actor = build_actor(len(bc.feature_names), hidden, "full")
    layers = [actor.net[0], actor.net[2], actor.net[4], actor.net[6], actor.net[8]]
    for i, (layer, w, b) in enumerate(zip(layers, bc.weights, bc.biases)):
        if i == len(layers) - 1:
            layer.weight.data[:] = torch.tensor(w[:, :3].T)
            layer.bias.data[:] = torch.tensor(b[:3])
        else:
            layer.weight.data[:] = torch.tensor(w.T)
            layer.bias.data[:] = torch.tensor(b)
    save_policy(out_path, actor, mode="full", bc_path=bc_path, feature_names=bc.feature_names,
                training={"hidden": hidden, "source": "copied BC pedal head"}, gearbox_path=gearbox_path)


def mix_actors(base_path, target_path, out_path, *, bc_path, alpha, gearbox_path=None):
    actor = TD3Model.load(base_path, mode="full").actor
    base_state = actor.state_dict()
    target_state = TD3Model.load(target_path, mode="full").actor.state_dict()
    for key in base_state:
        base_state[key] = base_state[key] * (1.0 - alpha) + target_state[key] * alpha
    actor.load_state_dict(base_state)
    bc = NumpyMLP.load(bc_path)
    save_policy(
        out_path,
        actor,
        mode="full",
        bc_path=bc_path,
        feature_names=bc.feature_names,
        training={"hidden": [512, 512, 256, 128], "source": "mixed two actors", "base_model": str(base_path),
                  "target_model": str(target_path), "alpha": float(alpha)},
        gearbox_path=gearbox_path,
    )


def fit_adjustments(lap_folder, out_path, bc_path, settings, gearbox_path=None):
    settings = dict(settings)
    hidden = list(settings.get("hidden", [256, 256]))
    epochs = int(settings.get("epochs", 5))
    lr = float(settings.get("lr", 2.5e-5))
    weight_decay = float(settings.get("weight_decay", 1e-5))
    batch_size = int(settings.get("batch_size", 32768))
    limits = settings.get("limits")
    torch, _nn = _torch()
    bc = NumpyMLP.load(bc_path)
    x, teacher, weight, progress = load_laps(lap_folder, model=bc)
    base = np.vstack([bc.pedals(row) for row in x])
    caps = adjustment_limits(progress, limits)
    # differenza teacher-BC
    target = np.clip(teacher - base, -caps, caps)
    # scala in [-1, 1]
    unit_target = np.clip(target / np.maximum(caps, 1e-6), -1.0, 1.0).astype(np.float32)
    actor = build_actor(x.shape[1], hidden, "adjustment")
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=weight_decay)
    xt, yt = torch.tensor(x), torch.tensor(unit_target)
    wt = torch.tensor(weight / max(float(weight.mean()), 1e-6))
    for _ in range(epochs):
        order = torch.randperm(xt.shape[0])
        for start in range(0, xt.shape[0], batch_size):
            idx = order[start: start + batch_size]
            loss = (((actor(xt[idx]) - yt[idx]) ** 2).mean(1) * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    save_policy(out_path, actor, mode="adjustment", bc_path=bc_path, feature_names=bc.feature_names,
                training={"hidden": hidden, "source": "fit adjustments against fast teacher actions",
                          "epochs": epochs, "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
                          "adjustment_limits": limits},
                gearbox_path=gearbox_path)


def _load_lap_steps(lap_folder, bc_path):
    bc = NumpyMLP.load(bc_path)
    obs = []
    nxt = []
    act = []
    progress_rows = []
    next_progress_rows = []
    done_rows = []
    profile = reference_profile(bc)
    roots = [Path(p) for p in lap_folder] if isinstance(lap_folder, (list, tuple)) else [Path(lap_folder)]
    for root in roots:
        paths = sorted(root.rglob("*.npz"))
        for path in paths:
            data = np.load(path)
            if "x" not in data.files or "progress_m" not in data.files:
                continue
            x = data["x"].astype(np.float32)
            action = data["actions"][:, :3].astype(np.float32) if "actions" in data.files else data["y_cont"][
                :, :3].astype(np.float32)
            progress = data["progress_m"].astype(np.float32).reshape(-1)
            if x.shape[0] < 2 or action.shape[0] != x.shape[0] or progress.shape[0] != x.shape[0]:
                continue
            _apply_reference(x, bc.feature_names, progress, profile)
            prev = np.zeros_like(action)
            prev[1:] = action[:-1]
            for i, name in enumerate(["prev_steer", "prev_accel", "prev_brake"]):
                if name in bc.feature_names:
                    x[:, bc.feature_names.index(name)] = np.clip(prev[:, i], -1.0, 1.0)
            obs.append(x[:-1])
            nxt.append(x[1:])
            act.append(np.clip(action[:-1], [-1, 0, 0], [1, 1, 1]).astype(np.float32))
            progress_rows.append(progress[:-1])
            next_progress_rows.append(progress[1:])
            done = np.zeros(x.shape[0] - 1, dtype=np.float32)
            done[-1] = 1.0
            done_rows.append(done)
    if not obs:
        raise FileNotFoundError(f"no lap npz files under {lap_folder}")
    return {
        "obs": np.concatenate(obs),
        "next_obs": np.concatenate(nxt),
        "action": np.concatenate(act),
        "progress": np.concatenate(progress_rows).astype(np.float32),
        "next_progress": np.concatenate(next_progress_rows).astype(np.float32),
        "done": np.concatenate(done_rows),
    }, bc


def _sample(replay, batch_size, rng):
    size = replay["obs"].shape[0]
    idx = rng.integers(0, size, size=batch_size)
    hard = np.flatnonzero((replay["progress"] >= 2200.0) & (replay["progress"] <= 2675.0))
    # più campioni difficili
    hard_count = min(int(round(batch_size * 0.45)), hard.size)
    if hard_count:
        idx[:hard_count] = rng.choice(hard, size=hard_count, replace=hard_count > hard.size)
    return idx


def train_driver_td3(
        lap_folder,
        out_path,
        bc_path,
        init_path,
        updates,
        settings,
        gearbox_path=None,
):
    settings = dict(settings)
    batch_size = int(settings.get("batch_size", 4096))
    actor_lr = float(settings.get("actor_lr", 1e-6))
    critic_lr = float(settings.get("critic_lr", 3e-4))
    mix_settings = settings.get("action_mix", {})
    dataset_action_mix = float(mix_settings.get("amount", 0.20))
    dataset_action_mix_start_m = float(mix_settings.get("start_m", 650.0))
    dataset_action_mix_full_m = float(mix_settings.get("full_m", 1200.0))
    dataset_action_mix_fade_m = float(mix_settings.get("fade_m", 70.0))
    suppress_windows = list(mix_settings.get("suppress_windows", []))
    anchor_settings = settings.get("bc_anchor", {})
    bc_anchor_weight = float(anchor_settings.get("weight", 600.0))
    bc_anchor_component_weights = anchor_settings.get("component_weights", (1.2, 0.9, 1.1))
    drift_settings = settings.get("drift_guard", {})
    drift_guard_weight = float(drift_settings.get("weight", 900.0))
    drift_guard_tolerance = float(drift_settings.get("tolerance", 0.012))
    drift_guard_component_weights = drift_settings.get("component_weights", (1.2, 0.8, 1.2))
    torch, nn = _torch()
    lap_steps, bc = _load_lap_steps(lap_folder, bc_path)
    actor = TD3Model.load(init_path, mode="full").actor
    anchor_actor = TD3Model.load(init_path, mode="full").actor
    anchor_actor.eval()
    target_actor = build_actor(lap_steps["obs"].shape[1], [512, 512, 256, 128], "full")
    target_actor.load_state_dict(actor.state_dict())
    q1 = build_critic(lap_steps["obs"].shape[1], [512, 512, 256])
    q2 = build_critic(lap_steps["obs"].shape[1], [512, 512, 256])
    q1t = build_critic(lap_steps["obs"].shape[1], [512, 512, 256])
    q2t = build_critic(lap_steps["obs"].shape[1], [512, 512, 256])
    q1t.load_state_dict(q1.state_dict())
    q2t.load_state_dict(q2.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=actor_lr, eps=1e-5)
    opt_q = torch.optim.Adam([*q1.parameters(), *q2.parameters()], lr=critic_lr, eps=1e-5)
    rng = np.random.default_rng(20260611)
    for step in range(1, updates + 1):
        idx = _sample(lap_steps, batch_size, rng)
        obs = torch.tensor(lap_steps["obs"][idx], dtype=torch.float32)
        nxt = torch.tensor(lap_steps["next_obs"][idx], dtype=torch.float32)
        act = torch.tensor(lap_steps["action"][idx], dtype=torch.float32)
        done = torch.tensor(lap_steps["done"][idx], dtype=torch.float32)
        # premio progresso
        delta = np.clip(lap_steps["next_progress"][idx] - lap_steps["progress"][idx], 0.0, 4.0)
        # ricompensa: avanti, poco freno
        reward = torch.tensor(
            2.8 * delta - 0.004 - 0.01 * lap_steps["action"][idx, 2] - 0.08 * lap_steps["action"][idx, 1] * lap_steps["action"][
                idx, 2],
            dtype=torch.float32,
        )
        reward = reward + 600.0 * done  # bonus giro completo
        with torch.no_grad():
            noise = torch.clamp(torch.randn_like(act) * 0.01, -0.03, 0.03)
            next_action = torch.clamp(target_actor(nxt) + noise, torch.tensor([-1.0, 0.0, 0.0]),
                                      torch.tensor([1.0, 1.0, 1.0]))
            # target TD
            target = reward + 0.995 * (1.0 - done) * torch.minimum(q1t(nxt, next_action), q2t(nxt, next_action))
        q_loss = nn.functional.mse_loss(q1(obs, act), target) + nn.functional.mse_loss(q2(obs, act), target)
        opt_q.zero_grad()
        q_loss.backward()
        opt_q.step()
        if step % 2 == 0:
            pi = actor(obs)
            with torch.no_grad():
                initial = anchor_actor(obs)
                mix = torch.tensor(action_mix(lap_steps["progress"][idx], dataset_action_mix, dataset_action_mix_start_m,
                                              dataset_action_mix_full_m, suppress_windows, dataset_action_mix_fade_m),
                                   dtype=torch.float32)
                # ancora tra BC e dati
                anchor = initial * (1.0 - mix) + act * mix
            bc_w = torch.tensor(bc_anchor_component_weights, dtype=torch.float32).reshape(1, 3)
            drift_w = torch.tensor(drift_guard_component_weights, dtype=torch.float32).reshape(1, 3)
            # penalità distanza ancora
            anchor_loss = torch.mean((pi - anchor) * (pi - anchor) * bc_w)
            # deriva oltre soglia
            drift = torch.clamp(torch.abs(pi - initial) - float(drift_guard_tolerance), min=0.0)
            # massimizza Q, limita deriva
            loss = -q1(obs, pi).mean() + float(bc_anchor_weight) * anchor_loss + float(drift_guard_weight) * torch.mean(
                drift * drift * drift_w)
            opt_a.zero_grad()
            loss.backward()
            opt_a.step()
            for target_param, param in zip(target_actor.parameters(), actor.parameters()):
                # aggiorna target piano
                target_param.data.mul_(0.995).add_(param.data, alpha=0.005)
    save_policy(
        out_path,
        actor,
        mode="full",
        bc_path=bc_path,
        feature_names=bc.feature_names,
        gearbox_path=gearbox_path,
        training={
            "hidden": [512, 512, 256, 128],
            "source": "TD3 trained on selected laps",
            "updates": updates,
            "batch_size": int(batch_size),
            "actor_lr": float(actor_lr),
            "critic_lr": float(critic_lr),
            "dataset_action_mix": float(dataset_action_mix),
            "dataset_action_mix_start_m": float(dataset_action_mix_start_m),
            "dataset_action_mix_full_m": float(dataset_action_mix_full_m),
            "dataset_action_mix_fade_m": float(dataset_action_mix_fade_m),
            "dataset_action_mix_suppress_windows": [tuple(row) for row in suppress_windows],
            "bc_anchor_weight": float(bc_anchor_weight),
            "bc_anchor_component_weights": list(bc_anchor_component_weights),
            "actor_drift_guard": {"weight": float(drift_guard_weight), "tolerance": float(drift_guard_tolerance),
                                  "component_weights": list(drift_guard_component_weights)},
        },
    )


def apply_late_pedal_trim(
        lap_folder,
        out_path,
        source_path,
        bc_path,
        settings,
        gearbox_path=None,
):
    gate_m = settings["gate_m"]
    accel_trim = float(settings["accel_trim"])
    brake_add = float(settings["brake_add"])
    steps = int(settings.get("steps", 120))
    lr = float(settings.get("lr", 5e-7))
    weight_decay = float(settings.get("weight_decay", 1e-5))
    batch_size = int(settings.get("batch_size", 4096))
    keep_close = float(settings.get("keep_close", 0.15))
    torch, nn = _torch()
    bc = NumpyMLP.load(bc_path)
    x, _action, _weight, progress = load_laps(lap_folder, model=bc)
    source = TD3Model.load(source_path, mode="full")
    actor = TD3Model.load(source_path, mode="full").actor
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(20260611)
    with torch.no_grad():
        source_pedals = source.actor(torch.tensor(x, dtype=torch.float32)).numpy()
    target = source_pedals.copy()
    # finestra ritocco finale
    gate = late_gate(progress, gate_m)
    # meno gas
    target[:, 1:2] = np.clip(target[:, 1:2] - float(accel_trim) * gate, 0.0, 1.0)
    # più freno
    target[:, 2:3] = np.clip(target[:, 2:3] + float(brake_add) * gate, 0.0, 1.0)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(target, dtype=torch.float32)
    anchor = torch.tensor(source_pedals, dtype=torch.float32)
    for _ in range(int(steps)):
        idx = rng.integers(0, x.shape[0], size=min(batch_size, x.shape[0]))
        pred = actor(xt[idx])
        # ritocco controllato
        loss = nn.functional.smooth_l1_loss(pred, yt[idx]) + keep_close * nn.functional.smooth_l1_loss(pred, anchor[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    training = dict(source.metadata.get("training", {}))
    training["late_pedal_trim"] = {
        "source_model": str(source_path),
        "gate_m": list(gate_m),
        "accel_trim": float(accel_trim),
        "brake_add": float(brake_add),
        "steps": int(steps),
        "lr": lr,
    }
    save_policy(out_path, actor, mode="full", bc_path=bc_path, feature_names=bc.feature_names, training=training,
                gearbox_path=gearbox_path)
