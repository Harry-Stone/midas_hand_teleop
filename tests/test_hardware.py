from types import SimpleNamespace as NS
from unittest.mock import Mock
import threading

import numpy as np
import pytest

api = pytest.importorskip("midas_hand_api")
from midas_hand_api.actuators.control_table import XM335_T323_MODEL_NUMBER
from midas_hand_teleop import webcam_demo as demo


@pytest.fixture
def buses(tmp_path, monkeypatch):
    devices = {}
    args = ["--hand-type", "Both", "--backend", "hardware", "--no-show"]
    for side in ("left", "right"):
        path = tmp_path / f"{side}.yaml"
        api.HandConfig(side=side, home_offsets=(0.25,) * 13).save(path)
        args += [f"--{side}-hardware-port", f"/bus/{side}", f"--{side}-hardware-config", str(path)]
        hand = devices[side] = Mock()
        hand.ping.return_value = {i: XM335_T323_MODEL_NUMBER for i in range(13)}
        hand.read_hardware_error_status.return_value = dict.fromkeys(range(13), 0)
        hand.read_pos.return_value = np.zeros(13)
        hand.clip_positions.side_effect = lambda x: np.clip(x, -1, 1)

    def connect(config, autoconnect):
        assert config.port == "/bus/" + config.side
        return devices[config.side]

    monkeypatch.setattr(api, "MidasHand", connect)
    return args, devices


def test_require_two_distinct_ports_and_calibrations(buses):
    opts, devices = buses
    for bad in (
        ["--hand-type", "Left"],
        ["--hand-type", "Both"],
        opts + ["--hardware-port", "/bus/left"],
        opts + ["--left-hardware-port", "/bus/right"],
        opts + ["--right-hardware-config", opts[8]],
        opts + ["--input-hand", "Right"],
    ):
        with pytest.raises(SystemExit):
            demo.parse_args(bad)
    assert not any(d.mock_calls for d in devices.values())


def test_failed_second_read_closes_both_before_torque(monkeypatch, buses):
    opts, devices = buses
    devices["right"].read_pos.side_effect = OSError("lost bus")
    cap, detector = Mock(), Mock()
    monkeypatch.setattr(demo.cv2, "VideoCapture", lambda idx: cap)
    monkeypatch.setattr(demo, "MediaPipeHandDetector", lambda **kw: detector)
    monkeypatch.setattr(
        demo, "BimanualTeleopPipeline", lambda **kw: NS(pipelines={"left": Mock(), "right": Mock()})
    )
    with pytest.raises(OSError, match="lost bus"):
        demo.run(demo.parse_args(opts))
    for d in devices.values():
        d.read_pos.assert_called_once_with(strict=True)
        d.enable_torque.assert_not_called()
        d.set_positions.assert_not_called()
        d.shutdown.assert_called_once()
    cap.release.assert_called_once()
    detector.close.assert_called_once()


def test_two_command_loops_hold_and_stop_independently(buses):
    opts, devices = buses
    args = demo.parse_args(opts)
    backends = {side: demo._build_backend(args, side) for side in devices}
    events = {side: threading.Event() for side in devices}
    try:
        for side, backend in backends.items():
            devices[side].enable_torque.assert_not_called()
            devices[side].set_positions.side_effect = lambda cmd, clip, s=side: (
                events[s].set() if np.any(cmd) else None
            )
            backend.start()
        with pytest.raises(ValueError, match="Cannot send"):
            backends["right"].send(NS(side="left"))
        for side, value in (("left", 0.8), ("right", -0.8)):
            backends[side].send(NS(side=side, hardware_motor_positions=np.full(13, value)))
        assert all(event.wait(2) for event in events.values())
        backends["left"].hold()
        left = backends["left"]._last_command.copy()
        events["right"].clear()
        assert events["right"].wait(2)
        assert np.all(left > 0) and np.all(backends["right"]._last_command < 0)
        np.testing.assert_array_equal(backends["left"]._last_command, left)
    finally:
        for backend in backends.values():
            backend.close()
            assert not backend._command_thread.is_alive()
            backend.hand.shutdown.assert_called_once()


def test_legacy_single_right_synchronous_output(buses):
    opts, devices = buses
    args = demo.parse_args(
        [
            "--hardware-port",
            "/bus/right",
            "--hardware-config",
            opts[-1],
            "--hardware-rate-hz",
            "0",
            "--hardware-command-scale",
            "0.5",
        ]
    )
    backend = demo._build_backend(args, "right")
    try:
        original = np.full(13, 0.4)
        backend.send(NS(side="right", hardware_motor_positions=original))
        np.testing.assert_allclose(devices["right"].set_positions.call_args.args[0], 0.08)
        np.testing.assert_allclose(original, 0.4)
        assert not devices["left"].mock_calls
    finally:
        backend.close()


def test_motor_fault_blocks_startup(buses):
    opts, devices = buses
    hand = devices["left"]
    hand.read_hardware_error_status.return_value[7] = 4
    with pytest.raises(OSError, match="hardware status"):
        demo._build_backend(demo.parse_args(opts), "left")
    hand.configure.assert_not_called()
    hand.enable_torque.assert_not_called()
    hand.shutdown.assert_called_once()


def test_webcam_loop_dispatches_only_current_detections(buses, monkeypatch):
    opts, devices = buses
    args = demo.parse_args(opts + ["--hardware-rate-hz", "0", "--no-debug-targets"])
    cap, detector = Mock(), Mock()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    cap.read.side_effect = [(True, image), (True, image), (False, None)]
    monkeypatch.setattr(demo.cv2, "VideoCapture", lambda idx: cap)
    monkeypatch.setattr(demo, "MediaPipeHandDetector", lambda **kw: detector)

    def frame(side, value):
        result = NS(side=side, hardware_motor_positions=np.full(13, value))
        return NS(retargeting=result, hand_frame=Mock())

    pair = Mock(pipelines={"left": Mock(), "right": Mock()})
    pair.process_rgb.side_effect = [
        {"right": frame("right", -0.3), "left": frame("left", 0.1)},
        {"right": frame("right", -0.4)},
    ]
    monkeypatch.setattr(demo, "BimanualTeleopPipeline", lambda **kw: pair)
    demo.run(args)
    assert pair.process_rgb.call_count == 2
    assert devices["left"].set_positions.call_count == 2  # startup plus one detection
    assert devices["right"].set_positions.call_count == 3
    np.testing.assert_allclose(devices["left"].set_positions.call_args.args[0], 0.04)
    np.testing.assert_allclose(devices["right"].set_positions.call_args.args[0], -0.232)
    for hand in devices.values():
        hand.shutdown.assert_called_once()


def test_legacy_left_mount_cannot_start_either_bus(buses):
    from pathlib import Path
    import yaml
    opts, devices = buses
    path = Path(opts[opts.index("--left-hardware-config") + 1])
    data = yaml.safe_load(path.read_text())
    assert data.pop("mount") == "horns_out_fixed_base_v1"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit):
        demo.parse_args(opts)
    assert not any(device.mock_calls for device in devices.values())
