# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Map helpers shared by the rasters, in the renderer's frame (carla_canvas
``right_handed``: CARLA with y negated, OpenDRIVE's and roadgen's frame): the map
extras (``scripts/export_map_extras.py``, once per map), what carla_canvas does not
send, as boxes: signal heads and parked vehicles (CARLA's environment objects).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MIN_HEAD_HALF_HEIGHT = 0.3   # m: a signal box smaller than this is not a housing

#: environment-object labels of the map extras' parked vehicles -> road-user classes
STATIC_CLASS = {"Car": "car", "Truck": "truck", "Bus": "bus", "Motorcycle": "motorcycle",
                "Bicycle": "bicycle"}


@dataclass(frozen=True)
class StaticBox:
    """A box that never moves, in the renderer's frame."""

    cls: str
    centre: np.ndarray        # (3,)
    rotation: np.ndarray      # (3, 3) box-to-world, x along its length
    size_lwh: np.ndarray      # (3,)

    def pose(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.rotation, self.centre
        return m


# -- map extras -----------------------------------------------------------------------

def _carla_box(location, rotation_pyr_deg) -> tuple[np.ndarray, np.ndarray]:
    """A CARLA world box pose (left-handed) as (centre, 3x3) in the right-handed frame."""
    from carla_canvas.geometry import Transform

    m = Transform(tuple(location), tuple(rotation_pyr_deg)).matrix("right_handed")
    return m[:3, 3], m[:3, :3]


def dedupe_static(boxes: list[dict], radius: float = 1.0) -> list[dict]:
    """One box per parked vehicle: CARLA returns a vehicle's meshes (body, an
    inner part) as separate objects a few cm apart; keep the largest of each
    same-label group within *radius* metres."""
    keep: list[dict] = []
    for b in sorted(boxes, key=lambda b: float(np.prod(b["extent"])), reverse=True):
        c = np.asarray(b["location"][:2])
        if not any(k["label"] == b["label"] and np.linalg.norm(np.asarray(k["location"][:2]) - c) < radius
                   for k in keep):
            keep.append(b)
    return keep


def extra_boxes(path: Path) -> tuple[list[StaticBox], list[StaticBox]]:
    """Signal heads (class ``traffic_light``) and parked vehicles, as boxes in the
    renderer's frame, from ``scripts/export_map_extras.py``'s file (CARLA world frame)."""
    doc = json.loads(Path(path).read_text())
    heads = []
    for b in doc.get("traffic_light_heads", []):
        half = np.asarray(b["extent"], np.float64)
        if half[2] < MIN_HEAD_HALF_HEIGHT:
            continue
        centre, rot = _carla_box(b["location"], b["rotation_pyr_deg"])
        heads.append(StaticBox("traffic_light", centre, rot, 2 * half))
    parked = []
    for b in dedupe_static(doc.get("parked_vehicles", [])):
        centre, rot = _carla_box(b["location"], b["rotation_pyr_deg"])
        parked.append(StaticBox(STATIC_CLASS.get(b["label"], "car"), centre, rot, 2 * np.asarray(b["extent"])))
    return heads, parked
