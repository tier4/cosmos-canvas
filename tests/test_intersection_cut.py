# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The RDS-HQ lane lines and road boundaries the WSM is drawn from, cut inside intersections."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from cosmos_canvas.sim_auto.controls import cut_inside_intersections

SQUARE = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]])  # an intersection area


def _write(root: Path, layer: str, polylines: list[list[list[float]]]) -> None:
    labels = [{"labelData": {"shape3d": {"attributes": [{"name": "colors", "enumsList": {"enumsList": ["WHITE"]}}],
                                         "polyline3d": {"vertices": p}}}} for p in polylines]
    data = json.dumps({"labels": labels}).encode()
    (root / f"3d_{layer}").mkdir(parents=True)
    info = tarfile.TarInfo(f"clip.{layer}.json")
    info.size = len(data)
    with tarfile.open(root / f"3d_{layer}" / "clip.tar", "w") as tar:
        tar.addfile(info, io.BytesIO(data))


def _read(root: Path, layer: str) -> list[dict]:
    with tarfile.open(root / f"3d_{layer}" / "clip.tar") as tar:
        return json.load(tar.extractfile(f"clip.{layer}.json"))["labels"]


def test_a_line_across_an_intersection_keeps_only_its_approaches(tmp_path: Path) -> None:
    across = [[-30.0, 10.0, 1.0], [50.0, 10.0, 1.0]]       # a turning path drawn through the junction
    corner = [[-10.0, 0.2, 0.0], [30.0, 0.2, 0.0]]          # a curb along the area's edge
    away = [[-30.0, 40.0, 0.0], [50.0, 40.0, 0.0]]          # a road elsewhere
    _write(tmp_path, "lanelines", [across, corner, away])
    _write(tmp_path, "road_boundaries", [across])
    counts = cut_inside_intersections(tmp_path, "clip", [SQUARE])
    assert counts == {"lanelines": (3, 4), "road_boundaries": (1, 2)}
    labels = _read(tmp_path, "lanelines")
    runs = [np.asarray(label["labelData"]["shape3d"]["polyline3d"]["vertices"]) for label in labels]
    left, right = runs[0], runs[1]
    assert left[:, 0].max() <= 0.5 + 1e-9 and right[:, 0].min() >= 19.5 - 1e-9   # nothing deep inside
    assert np.all(left[:, 2] == 1.0)                                           # heights kept
    assert labels[0]["labelData"]["shape3d"]["attributes"][0]["enumsList"]["enumsList"] == ["WHITE"]
    assert runs[2][:, 0].min() == -10.0 and runs[2][:, 0].max() == 30.0        # the curb stays whole
    assert runs[3].tolist() == away


def test_no_intersections_leave_the_clip_as_it_is(tmp_path: Path) -> None:
    _write(tmp_path, "lanelines", [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    before = (tmp_path / "3d_lanelines" / "clip.tar").read_bytes()
    assert cut_inside_intersections(tmp_path, "clip", []) == {}
    assert (tmp_path / "3d_lanelines" / "clip.tar").read_bytes() == before
