#!/usr/bin/env python3
"""Migrate generated declarations, retaining overloads blocked by receiver arity."""
from pathlib import Path
import re
import subprocess
import sys

# Receiver identity currently excludes argument types. Converting these typed
# overload families makes the compiler reject the package. Keep them explicit
# until the compiler supports their signatures; do not rename the public API.
BLOCKED = {
    "Array.terl": (
        "expand_dims", "roll", "partition", "argpartition",
        "partition_flat", "argpartition_flat", "partition_inplace",
    ),
    "RandomStream.terl": ("integers",),
}


def main():
    compiler, source = sys.argv[1:]
    subprocess.run([compiler, "lint", "--fix", "--only", "TL0507", source], check=True)
    for path in Path(source).rglob("*.terl"):
        names = BLOCKED.get(path.name, ())
        text = path.read_text()
        original = text
        for name in names:
            text = re.sub(
                r"pub \(([^)]+)\) " + name + r"\(",
                lambda match: "pub " + name + "(" + match[1] + ",",
                text,
            )
        if text != original:
            path.write_text(text)


if __name__ == "__main__":
    main()
