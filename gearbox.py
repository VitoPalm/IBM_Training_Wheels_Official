"""The deliberately boring gearbox.

Ahoora's normal-driving logic is just RPM thresholds.  Keeping this outside the
neural net made the final driver much more stable.
"""

import json
from pathlib import Path

import numpy as np

UP_RPM = [9500.0, 9500.0, 9500.0, 9500.0, 9500.0, 0.0]  # soglie salita
DOWN_RPM = [0.0, 3300.0, 6200.0, 7000.0, 7300.0, 7700.0]  # soglie scalata
MIN_GEAR = 1
MAX_GEAR = 6


class Gearbox:
    def __init__(self, up=UP_RPM, down=DOWN_RPM, hold_ticks=0):
        self.up = [float(x) for x in up]
        self.down = [float(x) for x in down]
        self.hold_ticks = int(hold_ticks)
        self.lock = 0
        self.last = 1

    def reset(self):
        self.lock = 0
        self.last = 1

    def command(self, speed_kmh, rpm, current_gear):
        gear = int(np.clip(current_gear, MIN_GEAR, MAX_GEAR))
        if self.lock > 0:
            # evita cambi rapidi
            self.lock -= 1
            return int(self.last)
        wanted = gear
        if gear < MAX_GEAR and rpm >= self.up[gear - 1] and speed_kmh >= 0.0:
            wanted = gear + 1
        elif gear > MIN_GEAR and rpm <= self.down[gear - 1]:
            wanted = gear - 1
        if wanted != gear:
            self.lock = self.hold_ticks
        self.last = int(np.clip(wanted, MIN_GEAR, MAX_GEAR))
        return self.last

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        gears = data.get("gears", {})
        up = UP_RPM[:]
        down = DOWN_RPM[:]
        for gear_text, rule in gears.items():
            gear = int(gear_text)
            if "upshift" in rule:
                up[gear - 1] = float(rule["upshift"]["rpm"])
            if "downshift" in rule:
                down[gear - 1] = float(rule["downshift"]["rpm"])
        return cls(up=up, down=down, hold_ticks=int(data.get("hold_ticks", 0)))

    def save(self, path):
        gears = {}
        for gear in range(MIN_GEAR, MAX_GEAR + 1):
            rule = {}
            if gear < MAX_GEAR:
                rule["upshift"] = {"rpm": self.up[gear - 1], "speed_kmh": 0.0}
            if gear > MIN_GEAR:
                rule["downshift"] = {"rpm": self.down[gear - 1], "speed_kmh": -1.0}
            gears[str(gear)] = rule
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"hold_ticks": self.hold_ticks, "gears": gears}, indent=2))
