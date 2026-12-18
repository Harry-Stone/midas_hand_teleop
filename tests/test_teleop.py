import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from midas_hand_retargeter.cli import _synthetic_open_hand_landmarks
from midas_hand_retargeter.human import mediapipe_world_to_mano_landmarks
from midas_hand_teleop import BimanualTeleopPipeline, MidasTeleopPipeline
from midas_hand_teleop.backends import MujocoBackend
from midas_hand_teleop.detector import MediaPipeHandDetector
from midas_hand_teleop.webcam_demo import parse_args

RGB = np.zeros((16, 16, 3), dtype=np.uint8)


def detector_for(monkeypatch, backend="tasks", mode="Both", selfie=False):
    mp = NS(
        Image=Mock(),
        ImageFormat=NS(SRGB=1),
        tasks=NS(vision=NS(HandLandmarksConnections=NS(HAND_CONNECTIONS=[]))),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", mp)

    hands = Mock()
    if backend == "solutions":
        factory = Mock(return_value=hands)
        monkeypatch.setattr(mp, "solutions", NS(hands=NS(Hands=factory)), raising=False)
    else:
        factory = Mock(return_value=hands)
        monkeypatch.setattr(MediaPipeHandDetector, "_create_tasks_landmarker", factory)
    detector = MediaPipeHandDetector(hand_type=mode, selfie=selfie)
    key = "num_hands" if backend == "tasks" else "max_num_hands"
    assert factory.call_args.kwargs[key] == (2 if mode == "Both" else 1)
    return detector


def feed(detector, *detections):
    worlds = [[NS(x=x, y=y, z=z) for x, y, z in points] for _, points in detections]
    if detector._backend == "tasks":
        method = detector._hands.detect_for_video
        method.return_value = NS(
            handedness=[[NS(category_name=label)] for label, _ in detections],
            hand_world_landmarks=worlds,
            hand_landmarks=worlds,
        )
    else:
        method = detector._hands.process
        method.return_value = NS(
            multi_handedness=[NS(classification=[NS(label=label)]) for label, _ in detections],
            multi_hand_world_landmarks=[NS(landmark=w) for w in worlds],
            multi_hand_landmarks=worlds,
        )
    return method


@pytest.mark.parametrize("backend", ["solutions", "tasks"])
@pytest.mark.parametrize("selfie", [True, False])
def test_routes_corrected_labels_once_and_ignores_ambiguity(monkeypatch, backend, selfie):
    detector = detector_for(monkeypatch, backend, selfie=selfie)
    p = _synthetic_open_hand_landmarks()
    left = ("Left" if selfie else "Right", p * [-1, 1, 1])
    right = ("Right" if selfie else "Left", p)
    inference = feed(detector, right, left)
    frames = detector.detect_hands_rgb(RGB)
    assert inference.call_count == 1
    assert frames["left"].input_hand_type == "Left"
    assert frames["right"].input_hand_type == "Right"
    assert not any(f.mirrored for f in frames.values())
    feed(detector, left, right)
    reordered = detector.detect_hands_rgb(RGB)
    for side in ("left", "right"):
        np.testing.assert_array_equal(frames[side].landmarks, reordered[side].landmarks)
    feed(detector, left)
    assert set(detector.detect_hands_rgb(RGB)) == {"left"}
    for bad in [
        (right, right),
        (),
        (("Unknown", p),),
        (("Left", p[:20]),),
        (("Left", p * np.nan),),
    ]:
        feed(detector, *bad)
        assert not detector.detect_hands_rgb(RGB)
    detector.close()


def test_default_right_and_opposite_input(monkeypatch):
    args = parse_args([])
    assert args.hand_type == "Right" and args.ports == {"right": "/dev/ttyUSB0"}
    detector = detector_for(monkeypatch, mode="Right", selfie=True)
    points = _synthetic_open_hand_landmarks()
    feed(detector, ("Left", points))
    frame = detector.detect_rgb(RGB)
    assert frame.mirrored and frame.robot_hand_type == "Right"
    expected = mediapipe_world_to_mano_landmarks(points, hand_type="Left")
    np.testing.assert_allclose(frame.landmarks, expected * [1, -1, 1])
    feed(detector, ("Right", points))
    assert detector.detect_rgb(RGB) is None  # detector's single-hand lock
    detector.close()


def test_single_left_and_paired_simulation(monkeypatch):
    pytest.importorskip("mujoco")
    p = _synthetic_open_hand_landmarks()
    left = p * [-1, 1, 1]
    left[7:9, 2] -= [0.022, 0.042]
    left[8, 1] -= 0.06
    single = MidasTeleopPipeline(detector=detector_for(monkeypatch, mode="Left"))
    feed(single.detector, ("Right", left))
    assert single.process_rgb(RGB).retargeting.side == "left"
    single.close()

    pair = BimanualTeleopPipeline(
        detector=detector_for(monkeypatch), coupling_mode="pip_dip_lookup"
    )
    feed(pair.detector, ("Left", p), ("Right", left))
    frames = pair.process_rgb(RGB)
    sims = {s: MujocoBackend(side=s, steps_per_frame=3) for s in frames}
    try:
        for side, sim in sims.items():
            assert sim.model.nu == 13
            sim.send(frames[side].retargeting)
            assert sim.data.time > 0 and np.isfinite(sim.data.qpos).all()
        assert not np.allclose(sims["left"].data.ctrl, sims["right"].data.ctrl)
        with pytest.raises(ValueError, match="Cannot send"):
            sims["right"].send(frames["left"].retargeting)
        before = sims["left"].data.ctrl.copy()
        pair.pipelines["left"].calibrate_neutral_from_last_frame()
        assert not pair.pipelines["right"].retargeter.neutral_joint_offsets
        feed(pair.detector, ("Left", p))
        assert set(pair.process_rgb(RGB)) == {"right"}
        sims["left"].hold()
        np.testing.assert_array_equal(before, sims["left"].data.ctrl)
    finally:
        for sim in sims.values():
            sim.close()
        pair.close()
