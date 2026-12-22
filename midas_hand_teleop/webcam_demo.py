"""Realtime webcam demo entrypoint."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import cv2

from midas_hand_retargeter import MidasHandRetargeter
from midas_hand_retargeter.adaptor import PIP_DIP_LOOKUP_MODE, SUPPORTED_COUPLING_MODES
from midas_hand_retargeter.tuning import DEFAULT_TUNING, RetargeterTuning

from .backends import HardwareBackend, MujocoBackend, PrintBackend
from .detector import MediaPipeHandDetector
from .pipeline import BimanualTeleopPipeline, MidasTeleopPipeline


DEFAULT_BACKEND = "hardware"
DEFAULT_CONFIGURE_HARDWARE = True
DEFAULT_DEBUG_TARGETS = True
DEFAULT_HARDWARE_PORT = "/dev/ttyUSB0"
DEFAULT_HARDWARE_CURRENT_LIMIT = 350
DEFAULT_HARDWARE_COMMAND_SCALE = 1.0
DEFAULT_HARDWARE_MAX_STEP_RAD = 0.15
DEFAULT_HARDWARE_RATE_HZ = 50.0
DEFAULT_HARDWARE_INTERPOLATION_ALPHA = 0.4
DEFAULT_LOCK_INPUT_HAND = False
DEFAULT_SHOW = True


def _build_backend(args, side):
    paired = args.hand_type == "Both"
    if args.backend == "print":
        return PrintBackend(side=side, paired=paired)
    if args.backend == "mujoco":
        return MujocoBackend(
            side=side,
            xml_path=args.mujoco_xml,
            mujoco_repo=args.mujoco_repo,
            render=args.mujoco_viewer,
            steps_per_frame=args.mujoco_steps,
        )
    if args.backend == "hardware":
        return HardwareBackend(
            side=side,
            paired=paired,
            configure=args.configure_hardware,
            config_path=args.configs[side],
            port=args.ports[side],
            baudrate=args.hardware_baudrate,
            current_limit_ma=args.hardware_current_limit,
            command_scale=args.hardware_command_scale,
            max_step_rad=args.hardware_max_step_rad,
            update_rate_hz=args.hardware_rate_hz,
            interpolation_alpha=args.hardware_interpolation_alpha,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def _compact_joint_values(values: dict[str, float]) -> dict[str, float]:
    return {
        name: round(value, 3)
        for name, value in values.items()
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run MIDAS webcam teleop.")
    parser.add_argument("--camera", default=0, help="OpenCV camera index or video path.")
    parser.add_argument(
        "--hand-type",
        type=str.title,
        choices=["Right", "Left", "Both"],
        default="Right",
        help="Robot hand type to retarget onto.",
    )
    parser.add_argument(
        "--input-hand",
        choices=["auto", "Right", "Left"],
        default="auto",
        help="Physical human hand to accept after MediaPipe handedness correction.",
    )
    parser.add_argument(
        "--selfie",
        action="store_true",
        help="Treat webcam frames as mirrored selfie input for MediaPipe handedness.",
    )
    parser.add_argument(
        "--no-mirror-input",
        action="store_true",
        help="Disable mirroring when the physical hand side differs from the robot hand.",
    )
    parser.add_argument(
        "--no-lock-input-hand",
        dest="lock_input_hand",
        action="store_false",
        help="Allow auto input handedness to switch while running.",
    )
    parser.add_argument(
        "--lock-input-hand",
        dest="lock_input_hand",
        action="store_true",
        help="Lock onto the first accepted physical input hand side.",
    )
    parser.add_argument(
        "--mirror-axis",
        choices=["x", "y", "z", "xy", "xz", "yz", "xyz", "none"],
        default="y",
        help="MANO-frame axis to mirror for opposite-side input.",
    )
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SHOW,
        help="Show webcam landmarks.",
    )
    parser.add_argument(
        "--backend",
        choices=["print", "mujoco", "hardware"],
        default=DEFAULT_BACKEND,
    )
    parser.add_argument(
        "--hand-landmarker-model",
        default=None,
        help="Optional MediaPipe Tasks hand_landmarker.task path.",
    )
    for side in ("left", "right"):
        parser.add_argument(f"--{side}-hardware-port", help=f"{side.title()} bus in Both mode.")
        parser.add_argument(f"--{side}-hardware-config", help=f"{side.title()} YAML in Both mode.")
    parser.add_argument("--mujoco-repo", default=None)
    parser.add_argument("--mujoco-xml", default=None)
    parser.add_argument("--mujoco-viewer", action="store_true")
    parser.add_argument("--mujoco-steps", type=int, default=30)
    parser.add_argument(
        "--coupling-mode",
        choices=SUPPORTED_COUPLING_MODES,
        default=PIP_DIP_LOOKUP_MODE,
        help="Passive PIP-DIP coupling model used by the retargeter.",
    )
    parser.add_argument(
        "--configure-hardware",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIGURE_HARDWARE,
    )
    parser.add_argument(
        "--hardware-config",
        default=None,
        help="Optional midas_hand_api calibration config. Defaults to the selected side’s YAML.",
    )
    parser.add_argument(
        "--hardware-port",
        default=None,
        help="Optional Dynamixel serial port override, for example /dev/ttyUSB0.",
    )
    parser.add_argument(
        "--hardware-baudrate",
        type=int,
        default=None,
        help="Optional Dynamixel baudrate override.",
    )
    parser.add_argument(
        "--hardware-current-limit",
        type=int,
        default=DEFAULT_HARDWARE_CURRENT_LIMIT,
        help="Optional current limit in mA to apply when --configure-hardware is used.",
    )
    parser.add_argument(
        "--hardware-command-scale",
        type=float,
        default=DEFAULT_HARDWARE_COMMAND_SCALE,
        help="Scale hardware commands around calibrated zero; use 0.3-0.5 for first bring-up.",
    )
    parser.add_argument(
        "--hardware-max-step-rad",
        type=float,
        default=DEFAULT_HARDWARE_MAX_STEP_RAD,
        help="Maximum per-hardware-tick motor target change in radians; use 0 to disable slew limiting.",
    )
    parser.add_argument(
        "--hardware-rate-hz",
        type=float,
        default=DEFAULT_HARDWARE_RATE_HZ,
        help="Fixed hardware command update rate in Hz; use 0 to send directly from the vision loop.",
    )
    parser.add_argument(
        "--hardware-interpolation-alpha",
        type=float,
        default=DEFAULT_HARDWARE_INTERPOLATION_ALPHA,
        help="Fraction of remaining target distance to move each hardware tick; lower is smoother.",
    )
    parser.add_argument("--scaling-factor", type=float, default=1.15)
    parser.add_argument("--finger-curl-gain", type=float, default=DEFAULT_TUNING.finger_curl_gain)
    parser.add_argument("--finger-abad-gain", type=float, default=DEFAULT_TUNING.finger_abad_gain)
    parser.add_argument("--finger-smoothing-alpha", type=float, default=DEFAULT_TUNING.finger_smoothing_alpha)
    parser.add_argument("--thumb-cmc-gain", type=float, default=DEFAULT_TUNING.thumb_cmc_gain)
    parser.add_argument("--thumb-cmc-side-gain", type=float, default=DEFAULT_TUNING.thumb_cmc_side_gain)
    parser.add_argument("--thumb-cmc-roll-gain", type=float, default=DEFAULT_TUNING.thumb_cmc_roll_gain)
    parser.add_argument("--thumb-flexion-gain", type=float, default=DEFAULT_TUNING.thumb_flexion_gain)
    parser.add_argument("--thumb-smoothing-alpha", type=float, default=DEFAULT_TUNING.thumb_smoothing_alpha)
    parser.add_argument("--finger-abad-alpha", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--finger-abad-limit", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--finger-abad-deadzone", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--finger-abad-curl-damping", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-open", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-oppose", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-angle-neutral", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-angle-span", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-angle-deadzone", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-sign", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-roll-signed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--thumb-curl-opposition-gain", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-open", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-min", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-max", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-angle-neutral", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-angle-gain", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-deadzone", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-sign", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-alpha", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-mcp-closed", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-dip-closed", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-cmc-side-oppose", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--thumb-pinch-gain", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--debug-targets",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_DEBUG_TARGETS,
        help="Print detected handedness and active joint targets while running.",
    )
    parser.set_defaults(lock_input_hand=DEFAULT_LOCK_INPUT_HAND)
    args = parser.parse_args(argv)
    if args.hand_type == "Both":
        if args.input_hand != "auto" or args.lock_input_hand:
            parser.error("Both requires automatic input with no single-hand lock")
        if args.hardware_port or args.hardware_config or args.mujoco_xml:
            parser.error("Both needs separate hardware options and a two-model --mujoco-repo")
        args.ports = {"left": args.left_hardware_port, "right": args.right_hardware_port}
        args.configs = {"left": args.left_hardware_config, "right": args.right_hardware_config}
    else:
        if any((args.left_hardware_port, args.right_hardware_port,
                args.left_hardware_config, args.right_hardware_config)):
            parser.error("Use --hardware-port and --hardware-config for a single hand")
        side = args.hand_type.lower()
        args.ports = {side: args.hardware_port or (DEFAULT_HARDWARE_PORT if side == "right" else None)}
        args.configs = {side: args.hardware_config}
    if args.backend == "hardware" and args.hand_type != "Right":
        from midas_hand_api import HandConfig, default_config_path, validate_ports
        try:
            from midas_hand_api import config as api_config
            if getattr(api_config, "LEFT_MOUNT", None) != "horns_out_fixed_base_v1":
                parser.error("Left hardware requires the fixed-base horns-out MIDAS API")
            validate_ports(**args.ports)
            paths = {s: Path(p or default_config_path(s)).expanduser().resolve()
                     for s, p in args.configs.items()}
            if len(set(paths.values())) != len(paths):
                parser.error("Each hand needs a separate calibration file")
            for side, path in paths.items():
                HandConfig.load(path, side=side, require_calibrated=True)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.finger_abad_alpha is not None:
        args.finger_smoothing_alpha = args.finger_abad_alpha
    if args.thumb_cmc_alpha is not None:
        args.thumb_smoothing_alpha = args.thumb_cmc_alpha
    legacy_thumb_gains = []
    if args.thumb_mcp_closed is not None:
        legacy_thumb_gains.append(args.thumb_mcp_closed / -0.88)
    if args.thumb_dip_closed is not None:
        legacy_thumb_gains.append(args.thumb_dip_closed / -0.72)
    if legacy_thumb_gains:
        args.thumb_flexion_gain = max(0.0, sum(legacy_thumb_gains) / len(legacy_thumb_gains))

    return args


def _retargeter_options(args):
    return dict(
        mujoco_repo=args.mujoco_repo,
        scaling_factor=args.scaling_factor,
        coupling_mode=args.coupling_mode,
        tuning=RetargeterTuning(
            finger_curl_gain=args.finger_curl_gain,
            finger_abad_gain=args.finger_abad_gain,
            finger_smoothing_alpha=args.finger_smoothing_alpha,
            thumb_cmc_gain=args.thumb_cmc_gain,
            thumb_cmc_side_gain=args.thumb_cmc_side_gain,
            thumb_cmc_roll_gain=args.thumb_cmc_roll_gain,
            thumb_flexion_gain=args.thumb_flexion_gain,
            thumb_smoothing_alpha=args.thumb_smoothing_alpha,
        ),
    )


def run(args) -> None:
    camera = int(args.camera) if str(args.camera).isdigit() else args.camera
    with ExitStack() as stack:
        cap = cv2.VideoCapture(camera)
        stack.callback(cap.release)
        if not cap.isOpened():
            raise OSError(f"Could not open camera/video: {args.camera}")
        if args.show:
            stack.callback(cv2.destroyAllWindows)
        detector = MediaPipeHandDetector(
            hand_type=args.hand_type,
            input_hand_type=args.input_hand,
            selfie=args.selfie,
            mirror_input=not args.no_mirror_input,
            mirror_axis=args.mirror_axis,
            lock_input_hand=args.lock_input_hand,
            model_path=args.hand_landmarker_model,
        )
        stack.callback(detector.close)
        options = _retargeter_options(args)
        paired = args.hand_type == "Both"
        if paired:
            pair = BimanualTeleopPipeline(detector=detector, **options)
            pipelines = pair.pipelines
        else:
            side = args.hand_type.lower()
            pipeline = MidasTeleopPipeline(
                detector=detector, retargeter=MidasHandRetargeter.create(side=side, **options)
            )
            pipelines = {side: pipeline}

        backends = {}
        for side in pipelines:
            backend = _build_backend(args, side)
            stack.callback(backend.close)
            backends[side] = backend
        if paired and args.backend == "hardware":
            for backend in backends.values():
                backend.start()

        last_debug_print = 0.0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if paired:
                frames = pair.process_rgb(rgb)
            else:
                frame = pipeline.process_rgb(rgb)
                frames = {args.hand_type.lower(): frame} if frame is not None else {}

            now = time.monotonic()
            debug = args.debug_targets and frames and now - last_debug_print >= 0.5
            for side, backend in backends.items():
                if side not in frames:
                    backend.hold()
                    continue
                frame = frames[side]
                backend.send(frame.retargeting)
                hand = frame.hand_frame
                if debug:
                    last_debug_print = now
                    print(f"hand MP={hand.mediapipe_hand_type} input={hand.input_hand_type} "
                          f"robot={hand.robot_hand_type} mirrored={hand.mirrored}: "
                          f"{_compact_joint_values(frame.active_joint_positions)}")
                if args.show:
                    detector.draw_landmarks(bgr, hand)
            if args.show:
                cv2.imshow("midas_hand_teleop", bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    if not frames:
                        print("No hand frame available for neutral calibration.")
                    for side in frames:
                        offsets = pipelines[side].calibrate_neutral_from_last_frame()
                        print(f"Captured {side} neutral offsets: {_compact_joint_values(offsets)}")
                if key == ord("r"):
                    for pipeline in pipelines.values():
                        pipeline.clear_neutral_offsets()
                    print("Cleared retargeter neutral offsets.")


def main() -> None:
    try:
        run(parse_args())
    except KeyboardInterrupt:
        pass
