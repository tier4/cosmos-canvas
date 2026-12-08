# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Poses ahead of the last tick."""

from __future__ import annotations

import numpy as np

from cosmos_canvas.trajectory import Track, poses_at


def _at(x: float, y: float = 0.0) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = (x, y, 0.0)
    return pose


def test_one_tick_without_a_velocity_holds_the_pose() -> None:
    track = Track()
    track.add(1.0, _at(3.0))
    np.testing.assert_allclose(track.at(1.4), _at(3.0))


def test_one_tick_moves_on_at_its_reported_velocity() -> None:
    track = Track()
    track.add(1.0, _at(3.0), np.array([8.0, -1.0, 0.0]))
    np.testing.assert_allclose(track.at(1.5)[:3, 3], [7.0, -0.5, 0.0])
    np.testing.assert_allclose(track.at(1.0), _at(3.0))  # not before it


def test_two_ticks_extrapolate_their_own_motion_not_the_velocity() -> None:
    track = Track()
    track.add(0.0, _at(0.0), np.array([100.0, 0.0, 0.0]))
    track.add(0.1, _at(1.0), np.array([100.0, 0.0, 0.0]))
    np.testing.assert_allclose(track.at(0.3)[:3, 3], [3.0, 0.0, 0.0], atol=1e-9)


def _turning(t: float) -> np.ndarray:
    """On a 20 m circle at 10 m/s, heading along it."""
    a = 0.5 * t
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    pose[:3, 3] = (20 * np.sin(a), 20 * (1 - np.cos(a)), 0.3 * t)
    return pose


def test_poses_at_gives_each_tracks_own_pose() -> None:
    """Every regime of Track.at in one call: ahead of two ticks (the batched screw), between
    ticks, before the first, and a single tick with and without a velocity."""
    turning, straight, one, still = Track(), Track(), Track(), Track()
    for t in (0.0, 0.05, 0.1):
        turning.add(t, _turning(t))
        straight.add(t, _at(10 * t, 2.0))
    one.add(0.1, _at(5.0), np.array([3.0, 0.0, 0.0]))
    still.add(0.1, _at(-5.0))
    tracks = [turning, straight, one, still]
    for t in (-0.1, 0.02, 0.07, 0.1, 0.1 + 1 / 30, 0.5):
        np.testing.assert_allclose(poses_at(tracks, t), np.stack([tr.at(t) for tr in tracks]), atol=1e-12)
    assert poses_at([], 0.3).shape == (0, 4, 4)


def test_poses_at_follows_a_new_tick() -> None:
    track = Track()
    track.add(0.0, _at(0.0))
    track.add(0.1, _at(1.0))
    np.testing.assert_allclose(poses_at([track], 0.3)[0, :3, 3], [3.0, 0.0, 0.0], atol=1e-12)
    track.add(0.2, _at(1.0))  # stopped
    np.testing.assert_allclose(poses_at([track], 0.3)[0, :3, 3], [1.0, 0.0, 0.0], atol=1e-12)
