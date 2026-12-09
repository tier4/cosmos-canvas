# SPDX-FileCopyrightText: Copyright (c) 2026 TIER IV, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Recording a rollout's WSM and generated frames, and laying them out."""

from __future__ import annotations

import numpy as np

from cosmos_canvas.sim_auto.record import Recorder, compose, overlay


def test_overlay_draws_only_the_wsm_lines() -> None:
    rgb = np.full((2, 2, 3), 100, np.uint8)
    wsm = np.zeros((2, 2, 3), np.uint8)
    wsm[0, 0] = (255, 0, 0)
    out = overlay(rgb, wsm, alpha=0.5)
    assert tuple(out[0, 0]) == (178, 50, 50)  # rounded, 177.5 -> 178
    assert (out[1:] == 100).all() and tuple(out[0, 1]) == (100, 100, 100)


def test_recorded_frames_compose_into_one_image(tmp_path) -> None:
    cameras = ["camera_front_wide_120fov", "camera_front_tele_30fov"]
    recorder = Recorder(tmp_path, cameras, (48, 80))
    recorder.new_rollout()
    recorder.put("wsm", range(1, 3), np.zeros((2, 2, 72, 128, 3), np.uint8))  # fitted to 48x80
    recorder.put("rgb", range(1, 3), np.full((2, 2, 48, 80, 3), 128, np.uint8))
    recorder.flush()
    assert sorted(p.name for p in recorder.dir.iterdir())[:2] == [
        "rgb_camera_front_tele_30fov_00001.jpg", "rgb_camera_front_tele_30fov_00002.jpg"]
    image = compose(recorder.dir, 2, cameras)
    # two panels (generated, overlay), each a 3-wide grid of the layout's two rows used, 8 px apart
    assert image.shape == (2 * 48, 2 * 3 * 80 + 8, 3)
    assert compose(recorder.dir, 2, cameras, ("wsm",)).shape == (2 * 48, 3 * 80, 3)


def test_a_control_is_cropped_to_the_generated_lens_not_stretched(tmp_path) -> None:
    from PIL import Image

    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (480, 832))
    recorder.new_rollout()
    wsm = np.zeros((1, 1, 720, 1280, 3), np.uint8)
    wsm[..., 1000:1004, :] = 255  # a stripe 4 columns wide, centred on 1002 (pixel edges)
    recorder.put("wsm", range(0, 1), wsm)
    recorder.flush()
    image = np.asarray(Image.open(recorder.dir / "wsm_camera_front_wide_120fov_00000.jpg").convert("L"), float)
    assert image.shape == (480, 832)
    column = image[240]
    centre = (column * np.arange(832)).sum() / column.sum()
    # 1280x720 -> 854x480 (sensors.resized_crop), 11 columns off each side: as the generated lens
    # (sensors.GeneratedLens.of) has it, edge 1002 at 1002 * 480 / 720 - (1280 * 480 / 720 - 832) / 2 - 0.5
    expected = 1002 * 480 / 720 - (1280 * 480 / 720 - 832) / 2 - 0.5
    assert abs(centre - expected) < 0.5  # stretched, it would be at 1002 * 832 / 1280 - 0.5, 6 px left


def test_carla_panels_show_the_carla_frame_and_the_wsm_over_it(tmp_path) -> None:
    cameras = ["camera_front_wide_120fov"]
    recorder = Recorder(tmp_path, cameras, (48, 80))
    recorder.new_rollout({"map": "Town10HD_Opt"})
    wsm = np.zeros((1, 1, 48, 80, 3), np.uint8)
    wsm[..., 36, :, :] = 255  # a line, below the labels
    recorder.put("wsm", range(0, 1), wsm)
    recorder.put("rgb", range(0, 1), np.full((1, 1, 48, 80, 3), 128, np.uint8))
    recorder.put("carla", range(0, 1), np.full((1, 1, 48, 80, 3), 30, np.uint8))
    recorder.poses(0.05, {"ego": {"id": 1, "type_id": "vehicle.x", "pose": [0, 0, 0, 0, 0, 0]},
                          "actors": {}, "cameras": {}})
    recorder.flush()
    assert (recorder.dir / "meta.json").exists() and (recorder.dir / "poses.jsonl").read_text().count("\n") == 1
    image = compose(recorder.dir, 0, cameras, ("carla", "carla_overlay"))
    tile = 80  # one camera's column in the 3-wide grid
    carla, over = image[:, tile:2 * tile], image[:, 3 * tile + 8 + tile:3 * tile + 8 + 2 * tile]
    assert abs(int(carla[30, 40, 0]) - 30) <= 3 and abs(int(over[30, 40, 0]) - 30) <= 3
    assert over[36, 40, 0] > 120  # the WSM line drawn over the CARLA frame


def test_frames_are_framed_in_their_phase_colour() -> None:
    from cosmos_canvas.sim_auto.record import PHASE_COLORS, frame_phase, parse_phases

    phases = parse_phases(["6.95:policy", "0:warm-up"])
    assert phases == [(0.0, "warm-up"), (6.95, "policy")]
    image = np.zeros((200, 400, 3), np.uint8)
    assert tuple(frame_phase(image, 1.0, phases)[199, 0]) == PHASE_COLORS[0]
    assert tuple(frame_phase(image, 7.0, phases)[199, 0]) == PHASE_COLORS[1]
    assert (frame_phase(image, 1.0, [(2.0, "later")]) == 0).all()  # before any phase: as it was


def test_a_path_projects_through_the_recorded_lens() -> None:
    from cosmos_canvas.sim_auto.record import project

    camera = {"image_width": 832, "image_height": 480,
              "lens": {"principal_point": [416.0, 240.0], "angle_to_pixeldist_poly": [0.0, 400.0],
                       "max_angle": 1.2, "linear_cde": [1.0, 0.0, 0.0]}}
    pose = [0.0, 0.0, 1.5, 0.0, 0.0, 0.0]  # 1.5 m up, looking along +x
    points = np.array([[10.0, 0.0, 1.5],   # straight ahead: the principal point
                       [10.0, 2.0, 1.5],   # CARLA's +y is to the right
                       [10.0, 0.0, 0.0],   # on the ground: below the centre
                       [-10.0, 0.0, 1.5]])  # behind
    pixels, valid = project(points, pose, camera)
    np.testing.assert_allclose(pixels[0], [416.0, 240.0], atol=1e-9)
    assert pixels[1, 0] > 416.0 and pixels[2, 1] > 240.0
    assert valid.tolist() == [True, True, True, False]


def test_the_latest_plan_by_a_time_is_drawn(tmp_path) -> None:
    import json

    from cosmos_canvas.sim_auto.record import Trajectories

    path = tmp_path / "plans.jsonl"
    path.write_text("".join(json.dumps({"t": t, "points": [[t, 0, 0]]}) + "\n" for t in (7.0, 7.1)))
    plans = Trajectories(path)
    assert plans.at(6.9) is None
    assert plans.at(7.05)[0, 0] == 7.0 and plans.at(7.1)[0, 0] == 7.1


def test_a_second_recorder_on_the_same_directory_starts_a_new_rollout(tmp_path) -> None:
    import json

    pose = {"ego": {"id": 1, "type_id": "vehicle.x", "pose": [0, 0, 0, 0, 0, 0]}, "actors": {}, "cameras": {}}
    first = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    first.new_rollout({"map": "a"})
    first.poses(0.0, pose)
    first.poses(1.0, pose)
    second = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))  # the run started again
    second.new_rollout({"map": "b"})
    second.poses(0.0, pose)
    assert first.dir.name == "rollout_000" and second.dir.name == "rollout_001"
    assert [json.loads(line)["t"] for line in (first.dir / "poses.jsonl").read_text().splitlines()] == [0.0, 1.0]
    assert json.loads((first.dir / "meta.json").read_text())["map"] == "a"


def test_a_frame_that_cannot_be_written_does_not_stop_the_recorder(tmp_path, monkeypatch) -> None:
    import threading

    from PIL import Image

    save, calls = Image.Image.save, []

    def failing_once(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(28, "No space left on device")
        return save(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", failing_once)
    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout()
    recorder.put("rgb", range(0, 1), np.zeros((1, 1, 48, 80, 3), np.uint8))   # this one fails
    recorder.put("rgb", range(1, 2), np.zeros((1, 1, 48, 80, 3), np.uint8))
    flushed = threading.Thread(target=recorder.flush, daemon=True)
    flushed.start()
    flushed.join(timeout=10)
    assert not flushed.is_alive()  # flush() returns: the writer went on
    assert (recorder.dir / "rgb_camera_front_wide_120fov_00001.jpg").exists()


def test_a_camera_destroyed_mid_run_is_left_out_of_the_poses(tmp_path) -> None:
    import json

    import pytest

    pytest.importorskip("cosmos_auto")  # the renderer reads the cameras' default lenses from it
    from carla_canvas.geometry import Transform
    from carla_canvas.scene import ActorInfo, ActorState, Scene

    from cosmos_canvas.sim_auto.renderer import Cosmos3Renderer, _Rollout

    renderer = Cosmos3Renderer({"cameras": ["camera_front_wide_120fov"], "record_dir": str(tmp_path)})
    renderer._recorder.new_rollout()
    scene = Scene()
    scene.add_actor(ActorInfo(1, "vehicle.lincoln.mkz"))
    scene.add_actor(ActorInfo(3, "sensor.camera.rgb", parent_id=1, attributes={"fov": "120.0"}))
    scene.states = {1: ActorState(Transform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
                    3: ActorState(Transform((0.3, 0.0, 1.5), (0.0, 0.0, 0.0)))}
    rollout = _Rollout(t0=0.0, last_time=0.0, ego_id=1)
    renderer._track(rollout, scene, 0.05)
    del scene.actors[3], scene.states[3]  # destroyed, as carla_canvas' Scene.apply drops it
    renderer._track(rollout, scene, 0.10)
    renderer._recorder.flush()
    ticks = [json.loads(line) for line in (renderer._recorder.dir / "poses.jsonl").read_text().splitlines()]
    assert list(ticks[0]["cameras"]) == ["camera_front_wide_120fov"] and ticks[1]["cameras"] == {}
    renderer.close()
    assert renderer._recorder._thread is None  # the writer thread is stopped


def test_a_rollout_that_cannot_be_set_up_is_skipped_not_written_into_the_last_one(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    pose = {"ego": {"id": 1, "type_id": "vehicle.x", "pose": [0, 0, 0, 0, 0, 0]}, "actors": {}, "cameras": {}}
    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout({"map": "a"})
    recorder.poses(0.0, pose)
    first = recorder.dir
    mkdir = Path.mkdir

    def full(self, *args, **kwargs):
        if self.name.startswith("rollout_"):
            raise OSError(28, "No space left on device")
        return mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", full)
    recorder.new_rollout({"map": "b"})        # does not raise
    recorder.poses(0.0, pose)
    recorder.put("rgb", range(0, 1), np.zeros((1, 1, 48, 80, 3), np.uint8))
    recorder.flush()
    assert (first / "poses.jsonl").read_text().count("\n") == 1   # nothing of the second rollout in the first
    assert sorted(p.name for p in first.iterdir()) == ["meta.json", "poses.jsonl"]
    monkeypatch.setattr(Path, "mkdir", mkdir)
    recorder.new_rollout()                     # the next one records again
    recorder.poses(0.0, pose)
    assert recorder.dir.name == "rollout_001" and (recorder.dir / "poses.jsonl").exists()


def test_an_actor_is_not_placed_at_or_after_the_tick_it_is_gone(tmp_path) -> None:
    import json

    from cosmos_canvas.sim_auto.record import Poses

    def tick(t, actors):
        return {"t": t, "ego": {"pose": [0, 0, 0, 0, 0, 0]}, "cameras": {},
                "actors": {k: {"type_id": "vehicle.x", "pose": [x, 0, 0, 0, 0, 0]} for k, x in actors.items()}}

    path = tmp_path / "poses.jsonl"
    path.write_text("".join(json.dumps(tick(t, a)) + "\n" for t, a in
                            [(0.0, {"7": 1.0}), (0.1, {}), (0.2, {"8": 5.0}), (0.3, {"8": 6.0})]))
    poses = Poses(path)
    assert poses.at(0.0, "actor", "7") == [1.0, 0, 0, 0, 0, 0]
    assert poses.at(0.05, "actor", "7") == [1.0, 0, 0, 0, 0, 0]  # there until the tick it is gone
    assert poses.at(0.1, "actor", "7") is None
    assert poses.at(0.15, "actor", "8") is None                  # not before the tick it appears
    assert poses.at(0.2, "actor", "8")[0] == 5.0 and abs(poses.at(0.25, "actor", "8")[0] - 5.5) < 1e-9


def test_a_frame_time_finds_the_tick_written_at_it(tmp_path) -> None:
    from cosmos_canvas.sim_auto.record import Poses

    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout()
    for k, actors in enumerate([{"7": 1.0}, {"7": 2.0}, {"8": 5.0}, {"8": 6.0}]):  # ticks at 30 Hz
        recorder.poses(k / 30, {"ego": {"id": 1, "type_id": "vehicle.x", "pose": [0, 0, 0, 0, 0, 0]}, "cameras": {},
                                "actors": {a: {"type_id": "vehicle.x", "pose": [x, 0, 0, 0, 0, 0]}
                                           for a, x in actors.items()}})
    poses = Poses(recorder.dir / "poses.jsonl")
    assert poses.at(2 / 30, "actor", "7") is None            # gone at frame 2's tick
    assert poses.at(2 / 30, "actor", "8")[0] == 5.0          # there from it


def test_frames_past_99999_are_found(tmp_path) -> None:
    from cosmos_canvas.sim_auto.record import recorded_frames

    for name in ("rgb_camera_front_wide_120fov_99999.jpg", "rgb_camera_front_wide_120fov_100000.jpg",
                 "wsm_camera_front_wide_120fov_100000.jpg", "rgb_camera_front_tele_30fov_00003.jpg"):
        (tmp_path / name).write_bytes(b"")
    assert recorded_frames(tmp_path) == (["camera_front_tele_30fov", "camera_front_wide_120fov"], [3, 99999, 100000])


def test_closing_stops_the_writer_and_a_later_frame_starts_it_again(tmp_path) -> None:
    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout()
    recorder.put("rgb", range(0, 1), np.zeros((1, 1, 48, 80, 3), np.uint8))
    thread = recorder._thread
    recorder.close()
    assert not thread.is_alive() and (recorder.dir / "rgb_camera_front_wide_120fov_00000.jpg").exists()
    recorder.put("rgb", range(1, 2), np.zeros((1, 1, 48, 80, 3), np.uint8))
    recorder.close()
    assert (recorder.dir / "rgb_camera_front_wide_120fov_00001.jpg").exists()


def test_the_video_is_laid_out_with_a_pillow_without_sized_default_fonts(tmp_path, monkeypatch) -> None:
    from PIL import ImageFont

    from cosmos_canvas.sim_auto.record import frame_phase

    load_default = ImageFont.load_default

    def old_pillow(*args, **kwargs):  # Pillow < 10.1 has no size
        if args or kwargs:
            raise TypeError("load_default() got an unexpected keyword argument 'size'")
        return load_default()

    monkeypatch.setattr(ImageFont, "load_default", old_pillow)
    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout()
    recorder.put("rgb", range(0, 1), np.full((1, 1, 48, 80, 3), 128, np.uint8))
    recorder.close()
    assert compose(recorder.dir, 0, ["camera_front_wide_120fov"]).shape == (48, 2 * 3 * 80 + 8, 3)
    assert frame_phase(np.zeros((200, 400, 3), np.uint8), 1.0, [(0.0, "warm-up")]).shape == (200, 400, 3)


def test_a_frame_put_while_closing_is_written(tmp_path, monkeypatch) -> None:
    import threading
    import time

    from PIL import Image

    save, release = Image.Image.save, threading.Event()

    def slow(self, *args, **kwargs):
        release.wait(10)
        return save(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", slow)
    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout()
    recorder.put("rgb", range(0, 1), np.zeros((1, 1, 48, 80, 3), np.uint8))   # the writer is busy with it
    closing = threading.Thread(target=recorder.close)
    closing.start()
    deadline = time.monotonic() + 10
    while recorder._queue.qsize() == 0 and time.monotonic() < deadline:     # close() has queued its stop
        time.sleep(0.01)
    putting = threading.Thread(target=recorder.put,
                               args=("rgb", range(1, 2), np.zeros((1, 1, 48, 80, 3), np.uint8)))
    putting.start()   # the renderer's last frame, while close() runs
    time.sleep(0.2)
    release.set()
    closing.join(10)
    putting.join(10)
    recorder.close()
    assert (recorder.dir / "rgb_camera_front_wide_120fov_00001.jpg").exists()


def test_a_phase_is_labelled_with_a_font_that_has_no_text_box(monkeypatch) -> None:
    from PIL import ImageDraw, ImageFont

    from cosmos_canvas.sim_auto.record import PHASE_COLORS, frame_phase

    def no_box(self, *args, **kwargs):  # Pillow < 9.2 measures only TrueType fonts so
        raise ValueError("Only supported for TrueType fonts")

    monkeypatch.setattr(ImageDraw.ImageDraw, "textbbox", no_box)
    monkeypatch.setattr(ImageFont.FreeTypeFont, "getsize", lambda self, text: (6 * len(text), 11), raising=False)
    out = frame_phase(np.zeros((200, 400, 3), np.uint8), 1.0, [(0.0, "warm-up")])
    assert tuple(out[199, 0]) == PHASE_COLORS[0]


def test_a_record_dir_that_cannot_be_made_leaves_the_renderer_running(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    root = tmp_path / "record"
    mkdir = Path.mkdir

    def full(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "mkdir", full)
    recorder = Recorder(root, ["camera_front_wide_120fov"], (48, 80))   # does not raise
    recorder.new_rollout()
    recorder.put("rgb", range(0, 1), np.zeros((1, 1, 48, 80, 3), np.uint8))
    recorder.close()
    assert recorder.dir is None and not root.exists()
    monkeypatch.setattr(Path, "mkdir", mkdir)
    recorder.new_rollout()                     # recorded once the disk has room again
    assert recorder.dir == root / "rollout_000"


def test_the_video_times_its_phases_by_the_stream_not_its_own_frame_rate(tmp_path, monkeypatch) -> None:
    """``--fps`` sets how fast the video plays; frame 30 is still 1 s into the rollout."""
    import json
    import sys
    import types

    from cosmos_canvas.sim_auto import record

    recorder = Recorder(tmp_path, ["camera_front_wide_120fov"], (48, 80))
    recorder.new_rollout({"map": "Town10HD_Opt", "fps": 30.0, "cameras": {}})
    recorder.put("rgb", range(30, 31), np.zeros((1, 1, 48, 80, 3), np.uint8))
    recorder.close()

    class Writer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def append_data(self, image):
            pass

    v2 = types.SimpleNamespace(get_writer=lambda *a, **k: Writer())
    monkeypatch.setitem(sys.modules, "imageio", types.SimpleNamespace(v2=v2))
    monkeypatch.setitem(sys.modules, "imageio.v2", v2)
    seen = []
    monkeypatch.setattr(record, "frame_phase", lambda image, t, phases: seen.append(t) or image)
    record.main([str(recorder.dir), str(tmp_path / "out.mp4"), "--fps", "10", "--phase", "0:a"])
    assert seen == [1.0]
    assert json.loads((recorder.dir / "meta.json").read_text())["fps"] == 30.0
