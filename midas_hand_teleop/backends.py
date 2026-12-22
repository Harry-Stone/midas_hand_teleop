"""Optional teleop command sinks for printing, MuJoCo, and hardware."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from midas_hand_retargeter.paths import default_mjcf_path, normalized_side
from midas_hand_retargeter.retargeter import RetargetingResult


def _check_side(result: RetargetingResult, side: str) -> None:
    if result.side != side:
        raise ValueError(f"Cannot send {result.side} targets to the {side} hand")


class TeleopBackend(Protocol):
    def hold(self) -> None:
        ...

    def send(self, result: RetargetingResult) -> None:
        ...

    def close(self) -> None:
        ...


@dataclass
class PrintBackend:
    interval_s: float = 0.5
    side: str = "right"
    paired: bool = False

    def __post_init__(self) -> None:
        self.side = normalized_side(self.side)
        self._last_print = 0.0

    def send(self, result: RetargetingResult) -> None:
        _check_side(result, self.side)
        now = time.monotonic()
        if now - self._last_print < self.interval_s:
            return
        self._last_print = now
        compact = {
            name: round(value, 3)
            for name, value in result.active_joint_positions.items()
        }
        print({self.side: compact} if self.paired else compact)

    def hold(self) -> None:
        pass

    def close(self) -> None:
        pass


class MujocoBackend:
    """Send active joint targets to the MIDAS MuJoCo model."""

    def __init__(
        self,
        *,
        side: str = "right",
        xml_path: str | None = None,
        mujoco_repo: str | None = None,
        render: bool = False,
        steps_per_frame: int = 30,
    ):
        import mujoco

        self._mujoco = mujoco
        self.side = normalized_side(side)
        path = xml_path or default_mjcf_path(mujoco_repo, side=self.side)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.steps_per_frame = int(steps_per_frame)
        self._actuator_id = {
            joint_name: self._find_actuator_for_joint(joint_name)
            for joint_name in self._active_actuated_joint_names()
        }
        self.viewer = None
        if render:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def send(self, result: RetargetingResult) -> None:
        _check_side(result, self.side)
        for joint_name, value in result.active_joint_positions.items():
            actuator_id = self._actuator_id.get(joint_name)
            if actuator_id is None:
                continue
            lower, upper = self.model.actuator_ctrlrange[actuator_id]
            self.data.ctrl[actuator_id] = float(np.clip(value, lower, upper))
        self.hold()

    def hold(self) -> None:
        for _ in range(self.steps_per_frame):
            self._mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()

    def _active_actuated_joint_names(self) -> list[str]:
        names = []
        for actuator_id in range(self.model.nu):
            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            names.append(self._mujoco.mj_id2name(self.model, self._mujoco.mjtObj.mjOBJ_JOINT, joint_id))
        return names

    def _find_actuator_for_joint(self, joint_name: str) -> int:
        joint_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"Could not find MuJoCo joint {joint_name!r}")
        for actuator_id in range(self.model.nu):
            if int(self.model.actuator_trnid[actuator_id, 0]) == joint_id:
                return actuator_id
        raise RuntimeError(f"No MuJoCo actuator found for joint {joint_name!r}")


class HardwareBackend:
    """Send 13 active motor positions to ``midas_hand_api``.

    Vision/retargeting frames can arrive with irregular timing, so hardware
    commands are sent from a fixed-rate loop. ``send`` only updates the latest
    desired target; the command loop interpolates from the previous command
    toward that target at ``update_rate_hz``.
    """

    def __init__(
        self,
        *,
        side: str = "right",
        paired: bool = False,
        configure: bool = False,
        autoconnect: bool = True,
        config_path: str | None = None,
        port: str | None = None,
        baudrate: int | None = None,
        current_limit_ma: int | None = None,
        command_scale: float = 1.0,
        max_step_rad: float = 0.05,
        update_rate_hz: float = 50.0,
        interpolation_alpha: float = 0.35,
    ):
        from midas_hand_api import HandConfig, MidasHand, default_config_path

        self.side = normalized_side(side)
        self._configure = configure
        if self.side == "left":
            from midas_hand_api import config as api_config
            if getattr(api_config, "LEFT_MOUNT", None) != "horns_out_fixed_base_v1":
                raise ValueError("Left hardware requires the fixed-base horns-out MIDAS API")
        strict = paired or self.side == "left"
        if not strict and config_path is None and not default_config_path().exists():
            print("No saved MIDAS config. Using zero calibration for right hand.")
        config = HandConfig.for_motion(side=self.side, port=port, path=config_path, paired=paired)

        self.command_scale = float(command_scale)
        self.max_step_rad = float(max_step_rad)
        self.update_rate_hz = float(update_rate_hz)
        self.interpolation_alpha = float(np.clip(interpolation_alpha, 0.0, 1.0))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started = False
        self._loop_error: Exception | None = None
        self._command_thread: threading.Thread | None = None
        updates = {}
        if baudrate is not None:
            updates["baudrate"] = int(baudrate)
        if current_limit_ma is not None:
            updates["goal_current_limit"] = int(current_limit_ma)
        if updates:
            config = replace(config, **updates)

        self.hand = MidasHand(config=config, autoconnect=autoconnect)
        try:
            if strict:
                from midas_hand_api.actuators.control_table import XM335_T323_MODEL_NUMBER
                expected = {i: XM335_T323_MODEL_NUMBER for i in range(13)}
                if self.hand.ping() != expected:
                    raise OSError(f"Expected 13 XM335 motors on {self.side} port {port}")
                status = self.hand.read_hardware_error_status()
                if set(status) != set(expected) or any(status.values()):
                    raise OSError(f"Check {self.side} motor hardware status: {status}")
            if configure:
                self.hand.configure(enable_torque=False)
            if strict:
                positions = self.hand.read_pos(strict=True)
                if (positions.shape != (13,) or not np.isfinite(positions).all()
                        or not np.array_equal(positions, self.hand.clip_positions(positions))):
                    raise ValueError(f"Check {self.side} calibration and initial joint limits")
                self._last_command = positions.copy()
            else:
                self._last_command = self._read_start_positions()
            self._target_command = self._last_command.copy()
            if not paired:
                self.start()
        except BaseException:
            self.close()
            raise

    def start(self) -> None:
        """Arm only after both buses have passed startup checks in paired mode."""
        if self._started or self._stop.is_set():
            raise RuntimeError("Hardware already started or closed")
        self.hand.set_positions(self._last_command, clip=True)
        if self._configure:
            self.hand.enable_torque()
        self._started = True
        if self.update_rate_hz > 0:
            thread = threading.Thread(
                target=self._run_command_loop,
                name=f"midas-{self.side}-command-loop",
                daemon=True,
            )
            thread.start()
            self._command_thread = thread

    def _check_running(self) -> None:
        if self._loop_error is not None:
            raise RuntimeError(f"{self.side} command loop failed") from self._loop_error
        if not self._started or self._stop.is_set():
            raise RuntimeError("Hardware is not running")

    def send(self, result: RetargetingResult) -> None:
        self._check_running()
        _check_side(result, self.side)
        target = np.asarray(result.hardware_motor_positions, dtype=np.float64) * self.command_scale
        if target.shape != (13,) or not np.isfinite(target).all():
            raise ValueError("Expected 13 finite motor targets")
        target = self.hand.clip_positions(target)
        with self._lock:
            if self.update_rate_hz <= 0:
                self._send_interpolated_command(target)
            else:
                self._target_command = target

    def hold(self) -> None:
        """Stop interpolation on tracking loss without changing the other hand."""
        self._check_running()
        with self._lock:
            self._target_command = self._last_command.copy()

    def close(self) -> None:
        self._stop.set()
        if self._command_thread is not None:
            self._command_thread.join()
        self.hand.shutdown()

    def _run_command_loop(self) -> None:
        period_s = 1.0 / self.update_rate_hz
        while not self._stop.is_set():
            start = time.monotonic()
            try:
                with self._lock:
                    self._send_interpolated_command(self._target_command)
            except Exception as exc:
                self._loop_error = exc
                self._stop.set()
                return
            self._stop.wait(max(0.0, period_s - (time.monotonic() - start)))

    def _send_interpolated_command(self, target: np.ndarray) -> None:
        delta = target - self._last_command
        if self.interpolation_alpha < 1.0:
            delta *= self.interpolation_alpha
        if self.max_step_rad > 0:
            delta = np.clip(delta, -self.max_step_rad, self.max_step_rad)
        command = self._last_command + delta
        self.hand.set_positions(command, clip=True)
        self._last_command = command

    def _read_start_positions(self) -> np.ndarray:
        try:
            return self.hand.clip_positions(self.hand.read_pos())
        except Exception as exc:
            print(f"Could not read current motor positions; starting from zeros: {exc}")
            return np.zeros(len(self.hand.motor_ids), dtype=np.float64)
