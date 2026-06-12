"""Small TORCS session helpers shared by capture, recording, and watching."""

import os
import re
import shutil
import socket
import subprocess
import sys
import time
import importlib
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from bc import TRACK_LEN_M, _scalar

AHOORA_ANGLES = [-90, -75, -50, -35, -20, -15, -10, -5, -1, 0, 1, 5, 10, 15, 20, 35, 50, 75, 90]
DEFAULT_WATCH_MONITOR = "eDP-1"
DEFAULT_WATCH_SIZE = (640, 480)
DEFAULT_WATCH_FULLSCREEN = False
DEFAULT_WATCH_PORT_START = 3344
DEFAULT_WATCH_CAMERA = 1
DEFAULT_WATCH_CAMERA_HEAD_LIST = 0
DEFAULT_TORCS_IMAGE = "gerkone/torcs"
DEFAULT_TORCS_CONTAINER_PORT = 3001
OFFTRACK_TRACKPOS_LIMIT = 1.21
SENSOR_FILTER = {
    # scale sensori TORCS
    "track": 200.0,
    "trackPos": 1.0,
    "angle": np.pi,
    "speedX": 300.0,
    "speedY": 50.0,
    "speedZ": 50.0,
    "wheelSpinVel": 300.0,
    "rpm": 21000.0,
    "gear": 6.0,
    "distFromStart": 4000.0,
    "curLapTime": 1000.0,
    "lastLapTime": 1000.0,
    "damage": 10000.0,
}


def _xrandr_lines():
    if not os.environ.get("DISPLAY"):
        return []
    try:
        proc = subprocess.run(["xrandr", "--query"], text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              check=False)
    except OSError:
        return []
    return proc.stdout.splitlines() if proc.returncode == 0 else []


def _primary_monitor():
    for line in _xrandr_lines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "connected" and "primary" in parts:
            return parts[0]
    return None


def _monitor_connected(name):
    return any(line.startswith(f"{name} connected") for line in _xrandr_lines())


def _set_primary_monitor(name, size=None):
    if not name or not _monitor_connected(name):
        return False
    command = ["xrandr", "--output", name]
    if size is not None:
        command.extend(["--mode", f"{int(size[0])}x{int(size[1])}"])
    command.append("--primary")
    proc = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return proc.returncode == 0


@contextmanager
def watch_display(monitor=None, size=None):
    monitor = monitor or os.environ.get("TORCS_WATCH_MONITOR") or DEFAULT_WATCH_MONITOR
    previous = _primary_monitor()
    changed = bool(monitor and monitor != previous and _set_primary_monitor(monitor, size))
    try:
        yield
    finally:
        if changed and previous:
            _set_primary_monitor(previous)


def runtime_path(runtime_root=None):
    value = runtime_root or os.environ.get("TORCS_RUNTIME_ROOT")
    if not value:
        raise FileNotFoundError("TORCS runtime not configured. Pass runtime_root=... or set TORCS_RUNTIME_ROOT.")
    return Path(value).expanduser().resolve()


def load_torcs(runtime_root=None):
    runtime_root = runtime_path(runtime_root)
    if not (runtime_root / "driver/torcs_client/torcs_comp.py").exists():
        raise FileNotFoundError(f"TORCS runtime not found: {runtime_root}")
    os.chdir(runtime_root)
    sys.path.insert(0, str(runtime_root / "driver"))
    for module in ("torcs_client.utils", "torcs_client.torcs_comp"):
        if module in sys.modules:
            importlib.reload(sys.modules[module])
    from torcs_client.torcs_comp import TorcsEnv

    return TorcsEnv


def _container_cli():
    return os.environ.get("PYTORCS_CONTAINER_CLI") or ("docker" if shutil.which("docker") else "podman")


def _udp_port_available(port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", int(port)))
    except OSError:
        return False
    return True


def _docker_port_published(port):
    try:
        proc = subprocess.run(
            [
                _container_cli(),
                "ps",
                "--filter",
                "label=pytorcs.runtime=1",
                "--format",
                "{{.Ports}}",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return False
    if proc.returncode != 0:
        return False
    needle = f":{int(port)}->"
    return needle in proc.stdout


def choose_watch_port(start=DEFAULT_WATCH_PORT_START, attempts=64):
    explicit = os.environ.get("TORCS_WATCH_PORT")
    if explicit:
        return int(explicit)
    for port in range(int(start), int(start) + int(attempts)):
        if _udp_port_available(port) and not _docker_port_published(port):
            return port
    raise RuntimeError(f"No free UDP port found for visible TORCS watch starting at {start}")


def patch_host_port_mapping(TorcsEnv, *, host_port, container_port=DEFAULT_TORCS_CONTAINER_PORT, fresh=False):
    """Map an isolated host UDP port to TORCS SCR's fixed in-container port."""

    host_port = int(host_port)
    container_port = int(container_port)
    torcs_globals = TorcsEnv.__init__.__globals__
    resolve_torcs_config_dir = torcs_globals["resolve_torcs_config_dir"]
    log = torcs_globals["log"]

    def mapped_start_container(image_name, verbose, ports, privileged, torcs_config_dir=None):
        if len(ports) != 1 or int(ports[0]) != host_port:
            raise ValueError(f"Expected TORCS ports=[{host_port}], got {ports}")

        cli = _container_cli()
        config_dir = resolve_torcs_config_dir(torcs_config_dir=torcs_config_dir)
        port_label = f"{host_port}->{container_port}"
        container_ids = subprocess.check_output(
            [
                cli,
                "ps",
                "-q",
                "--filter",
                "ancestor=" + image_name,
                "--filter",
                "label=pytorcs.runtime=1",
                "--filter",
                "label=pytorcs.config_dir=" + config_dir,
                "--filter",
                "label=pytorcs.ports=" + port_label,
            ]
        ).decode("utf-8").splitlines()

        if container_ids and fresh:
            subprocess.run([cli, "kill", *container_ids], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=False)
            time.sleep(0.4)
            container_ids = []

        if container_ids:
            if len(container_ids) > 1 and verbose:
                log.alert("Multiple matching TORCS containers found; using the first one")
            return re.sub("[^a-zA-Z0-9 -]", "", container_ids[0])

        display = "unix" + os.environ["DISPLAY"]
        scr_config_dir = os.path.join(os.getcwd(), "torcs/configs/drivers/scr_server/scr_server.xml")
        scr_car_dir = os.path.join(os.getcwd(), "torcs/configs/drivers/scr_server/0")
        scr_ow1_skin = os.path.join(scr_car_dir, "car1-ow1.rgb")
        scr_trb1_skin = os.path.join(scr_car_dir, "car1-trb1.rgb")
        if verbose:
            log.info(f"Starting TORCS container host UDP {host_port} -> container UDP {container_port}")
        command = [
            cli,
            "run",
            "--ipc=host",
            "--label",
            "pytorcs.runtime=1",
            "--label",
            "pytorcs.config_dir=" + config_dir,
            "--label",
            "pytorcs.ports=" + port_label,
            "-v",
            "/tmp/.X11-unix:/tmp/.X11-unix:ro",
            "-v",
            f"{config_dir}:/usr/local/share/games/torcs/config:ro,Z",
            "-v",
            f"{scr_config_dir}:/usr/local/share/games/torcs/drivers/scr_server/scr_server.xml:ro,Z",
            "-v",
            f"{scr_car_dir}:/usr/local/share/games/torcs/drivers/scr_server/0:ro,Z",
            "-v",
            f"{scr_ow1_skin}:/usr/local/share/games/torcs/cars/car1-ow1/car1-ow1.rgb:ro,Z",
            "-v",
            f"{scr_trb1_skin}:/usr/local/share/games/torcs/cars/car1-ow1/car1-trb1.rgb:ro,Z",
            "-v",
            f"{scr_trb1_skin}:/usr/local/share/games/torcs/cars/car1-trb1/car1-trb1.rgb:ro,Z",
            "-e",
            "DISPLAY=" + display,
            "-p",
            f"{host_port}:{container_port}/udp",
        ]
        if privileged:
            command.append("--privileged")
        command.extend(["--rm", "-t", "-d", image_name])
        try:
            container_id = subprocess.check_output(command, stderr=subprocess.STDOUT).decode("utf-8")
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "Could not start mapped TORCS container: "
                + exc.output.decode("utf-8", errors="replace")
            ) from exc
        return re.sub("[^a-zA-Z0-9 -]", "", container_id)

    torcs_globals["start_container"] = mapped_start_container


def patch_angles(TorcsEnv, angles=AHOORA_ANGLES):
    client_cls = TorcsEnv.__init__.__globals__["Client"]
    reset_torcs = sys.modules[client_cls.__module__].reset_torcs

    def setup_connection(self):
        self.so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.so.settimeout(1)
        self.so.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.bufsize)
        angle_text = " ".join(str(float(v)) for v in angles)
        misses = 4
        while True:
            self.so.sendto(f"{self.sid}(init {angle_text})".encode(), (self.host, self.port))
            try:
                if "***identified***" in self.so.recv(2 ** 13).decode("utf-8"):
                    return
            except socket.error:
                misses -= 1
                if misses < 0:
                    reset_torcs(self.container_id, self.vision, True, getattr(self, "torcs_config_dir", None))
                    misses = 4

    client_cls.setup_connection = setup_connection
    client_cls._training_wheels_track_angles = list(angles)


def _patch_screen(screen_path, width, height, fullscreen):
    text = screen_path.read_text()
    text = re.sub(r'(<attnum name="x" val=")[^"]*(")', rf"\g<1>{int(width)}\2", text)
    text = re.sub(r'(<attnum name="y" val=")[^"]*(")', rf"\g<1>{int(height)}\2", text)
    text = re.sub(r'(<attstr name="fullscreen" in="yes,no" val=")[^"]*(")',
                  rf"\g<1>{'yes' if fullscreen else 'no'}\2", text)
    screen_path.write_text(text)


def _patch_camera(text, section_name, camera, camera_head_list):
    pattern = rf'(<section name="{re.escape(section_name)}">.*?</section>)'

    def replace_section(match):
        section = match.group(1)
        section = re.sub(r'(<attnum name="camera" val=")\d+(")', rf"\g<1>{int(camera)}\2", section)
        section = re.sub(r'(<attnum name="camera head list" val=")\d+(")',
                         rf"\g<1>{int(camera_head_list)}\2", section)
        return section

    return re.sub(pattern, replace_section, text, flags=re.DOTALL)


def watch_config(runtime_root=None, out_dir=None, *, width=640, height=480, fullscreen=False,
                 camera=DEFAULT_WATCH_CAMERA, camera_head_list=DEFAULT_WATCH_CAMERA_HEAD_LIST):
    runtime_root = runtime_path(runtime_root)
    src = runtime_root / "torcs/configs/config"
    out = Path(out_dir or Path(__file__).resolve().parent / "data/watch_config").expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    graph = out / "graph.xml"
    text = graph.read_text()
    for name in ("driver board", "driver counter"):
        text = re.sub(rf'(<attnum name="{name}" val=")[^"]*(")', rf"\g<1>1\2", text)
    text = re.sub(r'(<attnum name="leader board" val=")[^"]*(")', r"\g<1>0\2", text)
    text = re.sub(r'(<attstr name="current driver" val=")[^"]*(")', r"\g<1>scr_server 1\2", text)
    text = _patch_camera(text, "Player", camera, camera_head_list)
    text = _patch_camera(text, "0", camera, camera_head_list)
    graph.write_text(text)
    _patch_screen(out / "screen.xml", width, height, fullscreen)
    return out


def open_env(*, visible=False, third_person=False, port=3001, runtime_root=None, watch_width=640, watch_height=480,
             watch_fullscreen=False, container_port=None, fresh_container=False,
             watch_camera=DEFAULT_WATCH_CAMERA, watch_camera_head_list=DEFAULT_WATCH_CAMERA_HEAD_LIST):
    if os.environ.get("DISPLAY"):
        os.system("xhost +SI:localuser:root >/dev/null 2>&1")
    TorcsEnv = load_torcs(runtime_root)
    if container_port is not None:
        patch_host_port_mapping(TorcsEnv, host_port=int(port), container_port=int(container_port),
                                fresh=bool(fresh_container))
    patch_angles(TorcsEnv)
    config = watch_config(runtime_root, width=watch_width, height=watch_height,
                          fullscreen=watch_fullscreen, camera=watch_camera,
                          camera_head_list=watch_camera_head_list) if visible and third_person else None
    env = TorcsEnv(
        throttle=True,
        gear_change=True,
        separate_brake=True,
        car="car1-ow1",
        state_filter=SENSOR_FILTER,
        target_speed=80,
        sid="SCR",
        ports=[int(port)],
        driver_id="0",
        driver_module="scr_server",
        image_name=os.environ.get("TORCS_IMAGE_NAME", DEFAULT_TORCS_IMAGE),
        display_mode="normal" if visible else "results_only",
        torcs_config_dir=str(config) if config else None,
    )
    env.set_track("corkscrew")
    return env


def launch_torcs(env, *, kill_first=True):
    reset_torcs = sys.modules[env.__class__.__module__].reset_torcs
    reset_torcs(env.container_id, False, bool(kill_first), env.torcs_config_dir)
    time.sleep(1.0)


def progress_from_start(start, current):
    value = current - start
    if value < -0.5 * TRACK_LEN_M:
        # giro completato
        value += TRACK_LEN_M
    return float(max(0.0, value))


def update_progress(previous_dist, current_dist, wraps, start_dist):
    if previous_dist - current_dist > 0.5 * TRACK_LEN_M:
        wraps += 1
    elif current_dist - previous_dist > 0.5 * TRACK_LEN_M:
        wraps -= 1
    progress = wraps * TRACK_LEN_M + current_dist - start_dist
    return int(wraps), float(max(0.0, progress))


def track_invalid(obs, *, trackpos_limit=OFFTRACK_TRACKPOS_LIMIT, allow_invalid_sensors_within_limit=False):
    track_pos = abs(_scalar(obs.get("trackPos")))
    if track_pos > float(trackpos_limit):
        return True
    track = np.asarray(obs.get("track", np.ones(19, dtype=np.float32)), dtype=np.float32).reshape(-1)
    if bool((track == 0.0).any()):
        return True
    if bool((track < 0.0).any()) and not allow_invalid_sensors_within_limit:
        return True
    return False


def wrapper_terminal_is_wide_sensor_only(obs, done, *, allow_invalid_track_sensors_within_limit):
    if not bool(done):
        return False
    default_offtrack = track_invalid(obs)
    policy_offtrack = track_invalid(
        obs,
        allow_invalid_sensors_within_limit=allow_invalid_track_sensors_within_limit,
    )
    damage = _scalar(obs.get("damage")) * SENSOR_FILTER["damage"]
    return default_offtrack and not policy_offtrack and damage <= 0.0


def run_python_driver(driver, *, visible=False, third_person=False, port=3001, max_steps=5200, on_step=None,
                      runtime_root=None, watch_monitor=None, watch_width=640, watch_height=480,
                      watch_fullscreen=False, container_port=None, fresh_container=False,
                      allow_invalid_track_sensors_within_limit=False, ignore_wide_track_terminal=False,
                      watch_camera=DEFAULT_WATCH_CAMERA, watch_camera_head_list=DEFAULT_WATCH_CAMERA_HEAD_LIST,
                      finish_hold_steps=50):
    display = (
        watch_display(watch_monitor, (watch_width, watch_height))
        if visible and third_person and watch_fullscreen
        else nullcontext()
    )
    previous_cwd = Path.cwd()
    with display:
        env = None
        try:
            env = open_env(
                visible=visible,
                third_person=third_person,
                port=port,
                runtime_root=runtime_root,
                watch_width=watch_width,
                watch_height=watch_height,
                watch_fullscreen=watch_fullscreen,
                container_port=container_port,
                fresh_container=fresh_container,
                watch_camera=watch_camera,
                watch_camera_head_list=watch_camera_head_list,
            )
            started = time.perf_counter()
            obs = env.reset()
            driver.reset()
            start_dist = _scalar(obs.get("distFromStart")) * 4000.0
            current_dist = start_dist
            wraps = 0
            progress = 0.0
            best = 0.0
            max_abs_pos = abs(_scalar(obs.get("trackPos")))
            finish_step = None
            for step in range(1, int(max_steps) + 1):
                best = max(best, progress)
                max_abs_pos = max(max_abs_pos, abs(_scalar(obs.get("trackPos"))))
                before = obs
                action = driver.act(before, progress)
                obs, _reward, done = env.step(action)
                next_dist = _scalar(obs.get("distFromStart")) * 4000.0
                wraps, next_progress = update_progress(current_dist, next_dist, wraps, start_dist)
                current_dist = next_dist
                best = max(best, next_progress)
                progress = next_progress
                # penalita fuori pista
                max_abs_pos = max(max_abs_pos, abs(_scalar(obs.get("trackPos"))))
                if on_step is not None:
                    on_step(driver, before, action, obs, progress, step)
                last_lap = _scalar(obs.get("lastLapTime")) * 1000.0
                cur_lap = _scalar(obs.get("curLapTime")) * 1000.0
                if last_lap > 0.0 or next_progress >= TRACK_LEN_M + 0.5:
                    if finish_step is None:
                        finish_step = step
                    if last_lap > 0.0 or step - finish_step >= int(finish_hold_steps):
                        torcs_lap = last_lap if last_lap > 0.0 else cur_lap
                        return {"lap_completed": True, "steps": step, "progress_m": best,
                                "torcs_lap_seconds": torcs_lap,
                                "max_abs_trackPos": max_abs_pos, "wall_s": time.perf_counter() - started}
                terminal = bool(done)
                if ignore_wide_track_terminal and wrapper_terminal_is_wide_sensor_only(
                    obs,
                    terminal,
                    allow_invalid_track_sensors_within_limit=allow_invalid_track_sensors_within_limit,
                ):
                    terminal = False
                offtrack = track_invalid(
                    obs,
                    allow_invalid_sensors_within_limit=allow_invalid_track_sensors_within_limit,
                )
                if terminal or offtrack:
                    return {"lap_completed": False, "steps": step, "progress_m": best, "max_abs_trackPos": max_abs_pos,
                            "reason": "offtrack_or_terminal"}
            return {"lap_completed": False, "steps": int(max_steps), "progress_m": best, "max_abs_trackPos": max_abs_pos,
                    "reason": "timeout"}
        finally:
            if env is not None:
                try:
                    env.terminate()
                except AttributeError as exc:
                    if "client" not in str(exc):
                        raise
            os.chdir(previous_cwd)
