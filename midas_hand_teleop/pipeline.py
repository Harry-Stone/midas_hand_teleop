"""Composable MediaPipe -> MIDAS retargeting pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from midas_hand_retargeter import MidasHandRetargeter, RetargetingResult

from .detector import HandLandmarkFrame, MediaPipeHandDetector


@dataclass(frozen=True)
class TeleopFrame:
    hand_frame: HandLandmarkFrame
    ref_vectors: np.ndarray
    retargeting: RetargetingResult

    @property
    def landmarks(self) -> np.ndarray:
        return self.hand_frame.landmarks

    @property
    def active_joint_positions(self) -> dict[str, float]:
        return self.retargeting.active_joint_positions

    @property
    def hardware_motor_positions(self) -> np.ndarray:
        return self.retargeting.hardware_motor_positions


class MidasTeleopPipeline:
    """Owns detection and retargeting, but not simulation or hardware."""

    def __init__(
        self,
        *,
        detector: MediaPipeHandDetector | None = None,
        retargeter: MidasHandRetargeter | None = None,
    ):
        side = retargeter.config.side if retargeter else "right"
        self.detector = detector or MediaPipeHandDetector(hand_type=side)
        if self.detector.paired and retargeter is None:
            raise ValueError("Use BimanualTeleopPipeline for Both")
        self.retargeter = retargeter or MidasHandRetargeter.create(side=self.detector.hand_type)
        if not self.detector.paired and self.detector.hand_type.lower() != self.retargeter.config.side:
            raise ValueError("Detector and retargeter sides must match")

    def process_rgb(self, rgb: np.ndarray) -> TeleopFrame | None:
        hand_frame = self.detector.detect_rgb(rgb)
        if hand_frame is None:
            return None
        return self.process_landmark_frame(hand_frame)

    def process_landmark_frame(self, hand_frame: HandLandmarkFrame) -> TeleopFrame:
        if hand_frame.robot_hand_type.lower() != self.retargeter.config.side:
            raise ValueError("Frame routed to the wrong robot hand")
        retargeting = self.retargeter.retarget_landmarks(hand_frame.landmarks)
        return TeleopFrame(
            hand_frame=hand_frame,
            ref_vectors=retargeting.ref_vectors,
            retargeting=retargeting,
        )

    def calibrate_neutral_from_last_frame(self) -> dict[str, float]:
        """Use the latest retargeted pose as the neutral command reference."""

        return self.retargeter.calibrate_neutral_from_last_frame()

    def clear_neutral_offsets(self) -> None:
        """Clear retargeter neutral calibration references."""

        self.retargeter.clear_neutral_offsets()

    def close(self) -> None:
        self.detector.close()


class BimanualTeleopPipeline:
    """One camera inference with independent solvers, filters and neutral poses."""

    def __init__(self, *, detector: MediaPipeHandDetector | None = None, **config):
        self.detector = detector or MediaPipeHandDetector(hand_type="Both")
        if not self.detector.paired:
            raise ValueError("Bimanual teleoperation requires a Both detector")
        try:
            self.pipelines = {
                side: MidasTeleopPipeline(
                    detector=self.detector,
                    retargeter=MidasHandRetargeter.create(side=side, **config),
                )
                for side in ("left", "right")
            }
        except BaseException:
            if detector is None:
                self.detector.close()
            raise

    def process_rgb(self, rgb: np.ndarray) -> dict[str, TeleopFrame]:
        return {
            side: self.pipelines[side].process_landmark_frame(frame)
            for side, frame in self.detector.detect_hands_rgb(rgb).items()
        }

    def close(self) -> None:
        self.detector.close()
