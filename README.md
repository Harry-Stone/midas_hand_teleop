# MIDAS Hand Teleop

Use one camera with the right robot (default), the left robot, or both.
The existing no-argument command still selects **right-hand hardware** on
`/dev/ttyUSB0`. Start with `--backend print` to check routing without motors.

## Setup

Use sibling checkouts of [the API](https://github.com/Harry-Stone/midas_hand_api/tree/add-bimanual),
[the retargeter](https://github.com/Harry-Stone/midas_hand_retargeter/tree/add-bimanual)
and [the two MuJoCo models](https://github.com/Harry-Stone/midas_hand_mujoco/tree/add-left-hand).
Run these commands from `midas_hand_teleop`. The default `pip_dip_lookup`
coupling uses the table in the API even for simulation. CPU Torch suffices.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --config-settings editable_mode=compat -e ../midas_hand_api -e ../midas_hand_retargeter -e ".[mujoco,hardware,dev]"
source .venv/bin/activate
python -m pytest -q
```

For a ROS 2 Jazzy workspace, run these commands from the workspace root
after creating the venv there and building the workspace.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages:$PYTHONPATH"
```

## Verify routing and simulation

```bash
midas-hand-teleop --backend print
midas-hand-teleop --hand-type Left --input-hand Left --backend print
midas-hand-teleop --hand-type Both --backend print
midas-hand-teleop --hand-type Both --backend mujoco --mujoco-viewer
```

Use `--mujoco-repo PATH` for an alternate model checkout. In Both mode the demo runs two
independent MuJoCo models, one viewer per hand. Use `--camera video.mp4`
and `--no-show` for headless playback without the viewer. MediaPipe Tasks
downloads `hand_landmarker.task` to `~/.cache/midas_hand_teleop/` on first
use. Supply `--hand-landmarker-model PATH` for offline use.

Show just your left hand, then just your right, then move each differently.
Check the overlay's corrected input and robot labels. Use `--selfie` for
already mirrored video. For a single robot, either physical hand can drive
it with opposite-side mirroring by default. Use `--input-hand Left` or
`--input-hand Right` to filter, or `--lock-input-hand` to keep the first side.

In Both mode, `BimanualTeleopPipeline.process_rgb` runs one detection and
returns frames keyed by `left` and `right`. The corrected label selects the
robot even when the detection order changes. A missing or duplicated label
holds that side's last command while the other can keep moving. MediaPipe
can still misclassify hands, particularly when they overlap. Keep them
visible and separated. Press `c` to capture independent neutral poses for
visible hands, `r` to reset neutral offsets and `q` to quit. Neutral poses
do not replace motor homing.

## Hardware

The [CAD sweep](https://github.com/Harry-Stone/midas_hand_cad/blob/horns-out-fixed-thumb/README.md#motion-check)
found palm contact near 2.06 rad of thumb roll and interference in some
combined poses. Nominal model bounds do not guarantee clearance. Verify
the usable range with torque off before homing or replaying targets.

Use the fixed-base horns-out API and model together. Rehome the left
hand with a new calibration tagged `mount: horns_out_fixed_base_v1`.
Left and Both modes reject the previous left calibration. Commands stay
in logical coordinates until the API applies the per-ID directions.
Check inter-digit and palm clearance manually. The command rate and
per-axis limits do not prevent collisions.

Follow the API's encoder direction checks and home each hand separately.
Verify both adapter identities and use stable serial paths. Both hands keep
IDs 0–12, so plugging the cables into the wrong adapters can swap the hands.
Keep a power cutoff within reach. Holding a position leaves torque enabled.

After bench checks, substitute the actual adapter paths and start slowly.

```bash
midas-hand-teleop --backend hardware --hand-type Left --input-hand Left \
  --hardware-port /dev/serial/by-id/LEFT \
  --hardware-command-scale 0.3 --hardware-max-step-rad 0.02

midas-hand-teleop --backend hardware --hand-type Both \
  --left-hardware-port /dev/serial/by-id/LEFT \
  --right-hardware-port /dev/serial/by-id/RIGHT \
  --hardware-command-scale 0.3 --hardware-max-step-rad 0.02
```

The default calibration files are `~/.midas_hand/config_left_horns_out.yaml` and
`~/.midas_hand/config.yaml` (legacy right). Override them with
`--left-hardware-config` and `--right-hardware-config` in Both mode, or
`--hardware-config` for one hand. Left and paired startup require saved
calibration, matching motor models, clear hardware status and fresh positions on all 13 motors.
Both buses must pass before the demo enables torque. Each hand has its own
50 Hz command loop. The default current setting is 350 mA per motor.
Quit with `q` or Ctrl+C to shut down both buses.

Use `--hardware-rate-hz 0` for synchronous output, `--coupling-mode fixed_passive`
for fixed passive joints and `--no-debug-targets` to suppress debug output.
Persistent retargeting defaults live in `midas_hand_retargeter/tuning.py`.
