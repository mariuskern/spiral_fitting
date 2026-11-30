# Modified in September 2026 to support configuration overrides through environment
# variables. Values are loaded from a .env file using python-dotenv and
# take precedence over corresponding values in parameters.json.
#
# Environment variables for OUTPUT_DIR, VOLUME_ZARR, and SURFACE_ZARR are
# additionally expanded using os.path.expandvars().
#
# The generated parameters.py and parameters.h files contain the effective
# configuration after applying these environment variable overrides.
#
# Modified in October 2026 to allow environment variable overrides to use
# floating-point values even when the corresponding value in parameters.json
# is an integer. Numeric environment values are converted to int when
# possible and to float otherwise.
# Relative environment paths are resolved against the scrollreading folder.
#
# Modified in November 2026 to require the SCROLLREADING_ prefix for environment
# variables. Relative environment paths use the directory containing main.py.

import json
from math import isfinite
import os
from pathlib import Path

from dotenv import load_dotenv

SCROLLREADING = Path(__file__).resolve().parent.parent
PIPELINE = SCROLLREADING / "pipeline"
load_dotenv(SCROLLREADING.parent / ".env")


def get_value(key, value):
    env_value = os.environ.get("SCROLLREADING_" + key)

    if env_value is None:
        return value

    if key in ("OUTPUT_DIR", "VOLUME_ZARR", "SURFACE_ZARR"):
        path = Path(os.path.expandvars(env_value)).expanduser()
        return (SCROLLREADING / path).resolve().as_posix()

    if isinstance(value, bool):
        return env_value.lower() in ("1", "true", "yes", "on")

    if isinstance(value, (int, float)):
        numeric = float(env_value)

        if not isfinite(numeric):
            raise ValueError(f"SCROLLREADING_{key} must be finite")

        return int(numeric) if numeric.is_integer() else numeric

    return env_value


with open(PIPELINE / "parameters.json", "r", encoding="utf-8") as f:
    data = json.load(f)

with open(PIPELINE / "parameters.py", "w", encoding="utf-8") as f:
    for key, value in data.items():
        for keyc, valuec in value.items():
            if keyc[:11] != "__comment__":
                valuec = get_value(keyc, valuec)
                f.write(keyc + "=" + repr(valuec) + "\n")
            else:
                f.write("# " + str(valuec) + "\n")

with open(PIPELINE / "parameters.h", "w", encoding="utf-8") as f:
    for key, value in data.items():
        for keyc, valuec in value.items():
            if keyc[:11] != "__comment__":
                valuec = get_value(keyc, valuec)
                if type(valuec) is str:
                    literal = json.dumps(valuec)
                elif type(valuec) is bool:
                    literal = "true" if valuec else "false"
                else:
                    literal = str(valuec)
                f.write("#define " + keyc + " " + literal + "\n")
            else:
                f.write("/* " + str(valuec) + " */\n")

print("Generated parameters.h and parameters.py using SCROLLREADING_* overrides.")
