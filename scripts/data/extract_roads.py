"""Extract the pilot road segments from ns3-rt-mobility's ue-trajectory.cc into JSON.

    python scripts/data/extract_roads.py <ns3-rt-mobility>/src/sionna/examples/ue-trajectory.cc \\
        src/qostwin/sim/pilot_roads.json

The cars of Scenario A drive along these segments (getPointsInBox with the pilot area
x in [-250, 300], y in [-250, 300]); this file is what map matching snaps to.
"""

import json
import re
import sys
from pathlib import Path

BOX = (-250.0, 300.0, -250.0, 300.0)


def points(src: str, fn: str) -> list[tuple[float, float]]:
    body = src.split(f"std::vector<Point3D> {fn}()")[1].split("return")[0]
    nums = re.findall(r"\{\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\}", body)
    return [(float(x), float(y)) for x, y, _ in nums]


def inside(p: tuple[float, float]) -> bool:
    return BOX[0] <= p[0] <= BOX[1] and BOX[2] <= p[1] <= BOX[3]


if __name__ == "__main__":
    src = Path(sys.argv[1]).read_text()
    a, b = points(src, "getStartPoints"), points(src, "getEndPoints")
    if len(a) != len(b):
        raise SystemExit(f"{len(a)} start points but {len(b)} end points")
    seg = [[*p, *q] for p, q in zip(a, b, strict=True) if inside(p) and inside(q)]
    out = {"source": "ns3-rt-mobility src/sionna/examples/ue-trajectory.cc, getPointsInBox",
           "box": BOX, "segments_x0_y0_x1_y1": seg}  # fmt: skip
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(seg)} of {len(a)} segments inside the box")
