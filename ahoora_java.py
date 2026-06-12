"""Tiny interface to the Java Ahoora teacher."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from torcs_collect import AHOORA_ANGLES

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path(os.environ.get("AHOORA_SOURCE_ROOT", HERE / "data/external/cognitia_torcs_agent"))
DEFAULT_BUILD = Path(os.environ.get("AHOORA_BUILD_ROOT", HERE / "data/ahoora_java/Ahura"))


def _source_root(path):
    path = Path(path).expanduser().resolve()
    for candidate in (path, path / "data_generation/Ahura"):
        if (candidate / "src/ahuraDriver/Client.java").exists():
            return candidate
    raise FileNotFoundError(f"Ahoora Java source not found: {path}")


def _numbers(values, suffix=""):
    out = []
    for value in values:
        text = f"{float(value):.12g}"
        if "." not in text and "e" not in text.lower():
            text += ".0"
        out.append(text + suffix)
    return "{" + ",".join(out) + "}"


def _replace(pattern, repl, text):
    new, count = re.subn(pattern, repl, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(f"Ahoora patch expected one match for {pattern!r}, got {count}")
    return new


def _patch_angles(path, angles):
    text = path.read_text()
    radians = np.deg2rad(np.asarray(angles, dtype=np.float64))
    text = _replace(r"public\s+static\s+float\s*\[\]\s+angles\s*=\s*\{[^}]*\};",
                    "public static float [] angles = " + _numbers(angles, "f") + ";", text)
    text = _replace(r"public\s+static\s+double\s*\[\]\s+cosAng\s*=\s*\{[^}]*\};",
                    "public static double [] cosAng = " + _numbers(np.cos(radians)) + ";", text)
    text = _replace(r"public\s+static\s+double\s*\[\]\s+sinAng\s*=\s*\{[^}]*\};",
                    "public static double [] sinAng = " + _numbers(np.sin(radians)) + ";", text)
    path.write_text(text)


def _patch_client(path):
    text = path.read_text()
    if "private static String dataDir;" not in text:
        text = text.replace("\tprivate static String raceNumber;\n",
                            "\tprivate static String raceNumber;\n\tprivate static String dataDir;\n\tprivate static boolean stopAfterLap;\n\tprivate static double speedScale;\n")
    if "ParametersContainerE6.globalSpeedScale = speedScale;" not in text:
        text = text.replace("\t\tParametersContainerE6 para = new ParametersContainerE6(stage, level);\n",
                            "\t\tParametersContainerE6.globalSpeedScale = speedScale;\n\t\tParametersContainerE6 para = new ParametersContainerE6(stage, level);\n")
    if "double episodeStartDist = Double.NaN;" not in text:
        text = text.replace("\t\t\tlong currStep = 0;\n",
                            "\t\t\tlong currStep = 0;\n\t\t\tdouble episodeStartDist = Double.NaN;\n")
    if "if (Double.isNaN(episodeStartDist))" not in text:
        text = text.replace("\t\t\t\t\t\tMessageBasedSensorModel sensorInput = new MessageBasedSensorModel(inMsg);\n",
                            "\t\t\t\t\t\tMessageBasedSensorModel sensorInput = new MessageBasedSensorModel(inMsg);\n\t\t\t\t\t\tif (Double.isNaN(episodeStartDist)) {\n\t\t\t\t\t\t\tepisodeStartDist = sensorInput.getDistanceFromStartLine();\n\t\t\t\t\t\t}\n")
    if "stopAfterLap && currStep > 100" not in text:
        text = text.replace("\t\t\t\t\t\taction.limitValues();\n",
                            "\t\t\t\t\t\taction.limitValues();\n\t\t\t\t\t\tif (stopAfterLap && currStep > 100) {\n\t\t\t\t\t\t\tdouble currentDist = sensorInput.getDistanceFromStartLine();\n\t\t\t\t\t\t\tif (sensorInput.getLastLapTime() > 0.0 || currentDist < episodeStartDist - 100.0) {\n\t\t\t\t\t\t\t\taction.restartRace = true;\n\t\t\t\t\t\t\t}\n\t\t\t\t\t\t}\n")
    if 'dataDir = ".."' not in text:
        text = text.replace("\t\tlevel = BlockerLevel.EASY;\n",
                            "\t\tlevel = BlockerLevel.EASY;\n\t\tdataDir = \"..\" + File.separator + \"..\" + File.separator + \"data\";\n\t\tstopAfterLap = false;\n\t\tspeedScale = 1.0;\n")
    if 'entity.equals("dataDir")' not in text:
        text = text.replace('\t\t\tif (entity.equals("blockerlevel")) {\n',
                            '\t\t\tif (entity.equals("dataDir")) {\n\t\t\t\tdataDir = value;\n\t\t\t}\n\t\t\tif (entity.equals("stopAfterLap")) {\n\t\t\t\tstopAfterLap = value.equals("true") || value.equals("on") || value.equals("1");\n\t\t\t}\n\t\t\tif (entity.equals("speedScale")) {\n\t\t\t\tspeedScale = Double.parseDouble(value);\n\t\t\t}\n\t\t\tif (entity.equals("blockerlevel")) {\n')
    text = text.replace('File dir = new File("..\\\\..\\\\data\\\\"+trackName);',
                        "File dir = new File(dataDir, trackName);")
    text = text.replace('File csvFile = new File(dir, "\\\\"+raceNumber+".csv");',
                        'File csvFile = new File(dir, raceNumber + ".csv");')
    path.write_text(text)


def _patch_speed(parameters, controller):
    text = parameters.read_text()
    if "public static double globalSpeedScale = 1.0;" not in text:
        text = _replace(r"\tpublic double minSpeed = 25;\n",
                        "\tpublic static double globalSpeedScale = 1.0;\n\tpublic double minSpeed = 25;\n", text)
        parameters.write_text(text)
    text = controller.read_text()
    if "ParametersContainerE6.globalSpeedScale" not in text:
        text = _replace(r"\t\tif\(speed<myPara\.minSpeed\)\{\n",
                        "\t\tspeed = speed * ParametersContainerE6.globalSpeedScale;\n\n\t\tif(speed<myPara.minSpeed){\n",
                        text)
        controller.write_text(text)


def prepare(source_root=DEFAULT_SOURCE, build_root=DEFAULT_BUILD):
    build_root = Path(build_root).expanduser().resolve()
    if (build_root / "bin/ahuraDriver/Client.class").exists():
        return build_root
    source = _source_root(source_root)
    if build_root.exists():
        shutil.rmtree(build_root)
    build_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, build_root)
    src = build_root / "src/ahuraDriver"
    _patch_angles(src / "DriverControllerHelperE6.java", AHOORA_ANGLES)
    _patch_client(src / "Client.java")
    _patch_speed(src / "ParametersContainerE6.java", src / "SpeedControllerE6.java")
    javac = shutil.which("javac")
    if javac is None:
        raise RuntimeError("javac is required to build Ahoora")
    out = build_root / "bin"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([javac, "-Xlint:none", "-d", str(out), *map(str, sorted(src.glob("*.java")))], check=True)
    return build_root


def run_episode(ahura_root, raw_dir, race_id, port, speed_scale, max_steps=5200):
    cmd = [
        "java",
        "ahuraDriver.Client",
        "ahuraDriver.DriverControllerE6",
        f"port:{int(port)}",
        "host:localhost",
        "id:SCR",
        "maxEpisodes:1",
        f"maxSteps:{int(max_steps)}",
        "stage:2",
        "trackName:corkscrew",
        f"dataDir:{Path(raw_dir)}",
        "stopAfterLap:true",
        f"speedScale:{float(speed_scale):.8g}",
        race_id,
    ]
    return subprocess.run(cmd, cwd=Path(ahura_root) / "bin", text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=150.0)
