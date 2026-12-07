# Protocol: offset into a rigid stop at two servo P gains (SO-101)

Motivation: RAI Institute's CoRL 2026 workshop paper "An Empirical Analysis of Controller Selection for Safe
Execution of UMI-Style Policies" (simulation, Franka). They shifted oracle trajectories by delta in
{0, 5, 10, 20} mm toward contact surfaces and compared stiff position control with compliant controllers. At
20 mm, stiff position control fell to 0 % on bottle tasks. Their stated future work is validation on physical
robots. This is a small physical analogue on the SO-101.

## What this does and does not show

It shows how the steady-state tracking error and the motor current of an SO-101 change when a scripted
end-effector reference is pushed 0, 5, 10, 20 mm into a fixed stop, at two settings of the STS3215 position-loop
P coefficient on the three pitch joints. That is joint-level position control at different proportional gains. It is
NOT Cartesian impedance control: the stiffness at the end effector changes with arm pose and is not set directly,
the gain is a single unitless register, gravity and servo dead zones are uncompensated, and motor current is an
unsigned proxy for force, not a calibrated measurement. There is no policy, no task success rate, and no
comparison with an actual compliant controller. Five trials per cell on one arm and one stop give a pilot, not a
statistic. Say exactly that in the letter.

## Files (all in experiments/rai_offset_compliance/)

| file | use |
|---|---|
| capture_pose.py | torque off, jog by hand to touch the stop, prints `contact_joints_deg` |
| run_trial.py | one trial |
| run_matrix.py | all trials, one connection, random order, resumable |
| analyse.py | metrics, plots, markdown table |
| test_offline.py | offline end-to-end test (no arm) |
| config.py, config.example.json | defaults and overrides |
| API_NOTES.md | what lerobot 0.5.1 does, with source lines |

## Before the day: offline check (no arm)

```
.venv\Scripts\activate
python -m experiments.rai_offset_compliance.test_offline --quick
```

Takes about 30 s (the full 40-trial version about 2 min). The fake servo is qualitative: its numbers mean nothing.

## Setup (about 45 min)

1. Stop. A rigid vertical face clamped to the table: a steel or thick aluminium block, or a stack of books under a
   G-clamp is not enough. It must not move under about 10 N. Put it at roughly the middle of the arm's reach, at the
   height of the end effector push line. Clamp it at both ends of its base.
2. Box (if you choose the box task). A light rigid box, 100 to 200 g, with a flat face against the stop. Foam or
   cardboard adds compliance of its own and will mask the servo P effect. Mark its position with tape so every
   reset is identical.
3. Direction. The default pushes along +x of the URDF frame (forward from the base), horizontal, with shoulder_pan = 0.
   Place the stop face perpendicular to the arm's forward direction. If you want another direction, set `direction`
   in the config; check it with `python -m experiments.rai_offset_compliance.trajectory --delta-mm 20 --set "contact_xyz_m=[x,y,z]"`.
4. Tool tip. Close the gripper (`gripper_pos` 0). The fixed jaw tip or the box face is what touches.
5. Cable and area: nothing else within reach of the arm, power supply stable, you within reach of the power switch.
6. Camera (optional): nothing is implemented. `camera_hook` in the config accepts `"pkg.module:fn"`, called as
   `fn("trial_start" | "trial_end", ctx)`. Leave it unset.

## Define the contact pose (about 10 min)

Run `python -m experiments.rai_offset_compliance.capture_pose --port COM3 --robot-id jlo`.
The arm goes limp (no goal is commanded first), so hold it. With the box against the stop, bring the end effector to just touch the box
face (light contact, no pressing), press Enter. Repeat 3 to 5 times, re-approaching each time. Type q. The script prints
the spread of your touches and a line `{"contact_joints_deg": [...]}`. Copy it into
`experiments/rai_offset_compliance/my_config.json` (start from config.example.json). If the FK spread is more than
about 2 mm, your delta = 0 is no better than that; note it.

The start pose is computed for you: `approach_dist_m` (80 mm) back from the contact pose along `-direction`. Check it
is clear of the box and the stop and inside the arm's reach before the first trial.

## Smoke tests on the real arm (about 20 min)

Do these with the stop and box removed or moved away, arm clear, hand near the power switch.

```
python -m experiments.rai_offset_compliance.run_trial --port COM3 --robot-id jlo --config experiments/rai_offset_compliance/my_config.json --delta-mm 0 --gain soft --trial 0 --out outputs/rai_offset/smoke
python -m experiments.rai_offset_compliance.run_trial --port COM3 --robot-id jlo --config experiments/rai_offset_compliance/my_config.json --delta-mm 0 --gain stiff --trial 0 --out outputs/rai_offset/smoke
```

First check the sign of `Present_Current` on your firmware: with torque on and the arm free in the air, push a joint each way by
hand and print the raw register (`robot.bus.sync_read("Present_Current")`). The code decodes it as Feetech does (low 15 bits are the
magnitude, bit 15 is the sign) and aborts on the magnitude, so a reverse current reads as a small negative number, never as 200+ A.
If you ever see a raw value of 32768 or more, that is the sign bit. The CSV logs signed mA; the analysis uses the magnitude.

Look at the CSVs: the loop rate (`mean_rate_hz` in the JSON), the tracking error in free space at P = 8 (gravity sag), and
the free-air current. If the soft gain cannot reach the start pose (message "could not reach the start pose"), raise
`start_tol_deg` or raise the soft P (for example 12). Do not run contact trials until free air looks sane.
Then restore the stop and box, run one `--delta-mm 5 --gain soft` trial, watch the current against your limit.

## Trial matrix

Default: 2 gains x 4 deltas x 5 trials = 40 trials, fully randomised order (seed 1), written to `matrix.csv` before the first trial.

| gain | P | I | D |
|---|---|---|---|
| stiff | 32 | 0 | 32 |
| soft | 8 | 0 | 32 |

(lerobot normally runs P = 16; `lerobot_default` is available as a third name.) deltas = 0, 5, 10, 20 mm.

```
python -m experiments.rai_offset_compliance.run_matrix --port COM3 --robot-id jlo --config experiments/rai_offset_compliance/my_config.json --gains stiff,soft --deltas 0,5,10,20 --trials 5 --seed 1 --out outputs/rai_offset/session1
```

Before each trial it asks you to confirm the box is reset against the stop. It stops after any aborted trial; rerun the same
command with `--resume` to continue (it skips every trial whose JSON exists, whatever its status, and prints that status; it
refuses to continue if `matrix.csv` no longer matches the flags). Each trial: arm resting at park (gain written if it changed,
torque off for a moment) -> ramp to start pose -> 1 s hold -> approach at 30 mm/s -> 1 s hold at the shifted target -> retreat ->
end of trial. **By default torque is then switched OFF and the arm goes limp** (see Safety notes). The next trial re-arms it from
wherever it came to rest, which must be within 10 degrees of park, then writes the gain if it changed and ramps to the start pose.
Set `ramp_to_park_on_success` to `true` in the config to ramp to park with torque on instead (same current and temperature checks).
P/I/D go back to 16/0/32 once, when the matrix exits, not after every trial (one EEPROM write per gain change).

Estimated time: about 10 s of motion plus about 10 s of ramps per trial plus your box reset, roughly 45 to 60 s per
trial, so 30 to 40 min for 40 trials. Add 45 min setup, 10 min pose capture, 20 min smoke tests: 2 to 2.5 h in total.
Let the arm rest for 5 minutes at the halfway point (motor temperature is logged and limited).

## Analysis (about 1 min)

```
python -m experiments.rai_offset_compliance.analyse outputs/rai_offset/session1
```

Writes `outputs/rai_offset/session1/analysis/`: `results.md` (table), `summary.csv`, `trial_metrics.csv`,
`current_vs_delta.png`, `error_vs_delta.png`. Look at one raw CSV per condition before trusting the table.

## Safety notes

- **The arm goes limp whenever the script stops, for any reason.** On an abort, a Ctrl+C, a serial error or any other exception, and
  (by default) at the normal end of every trial, torque is disabled on all six motors at once (one broadcast-style sync write, then
  per-motor retries so one dead motor cannot block the rest). The script does NOT ramp to park with torque on after a failure. So
  the arm falls to its gravity pose: **hold it, or keep a soft surface (foam, folded towel) under it, for every trial, and keep the box,
  stop and your hands clear of the collapse path.** Start from a low pose where a drop is harmless. Be within reach of the power supply.
- A trial or ramp that cannot disable torque on a motor says so in the log and in the JSON (`torque_disable_failed`); cut the power.
- The one exception: a refusal before any motion (for example "arm is not in the park pose" when a gain write is needed) leaves
  torque as it was, because disabling it there would drop an arm that is not at park.
- Aborts: current magnitude above `current_limit_mA` on any arm joint for 2 consecutive samples (default 1200 mA, a placeholder, see
  open decision), temperature at or above 55 C, tracking error above 20 deg, and a watchdog: one control-loop period longer than
  `max_tick_dt_s` (default 0.5 s). The same current, temperature and tracking checks run during the ramps to the start pose and to
  park (ramps move faster than the trial, 3 deg per 30 ms, so if a ramp trips the limit in free air lower `ramp_step_deg` before
  raising the limit). A ramp also gives up after `ramp_stall_s` (2 s) without closing the gap by 0.2 deg. Time in contact per trial is
  limited by construction to 3 s (default plan: about 2.3 s at 20 mm) and checked when the plan is built.
- `wrist_roll_deg` must stay 0: the plan builder refuses anything else (rolling moves the gripper frame and the IK does not hold it).
- Writing P needs torque off for about a second. The script only does this when the arm is within 10 degrees of the park pose.
- The park pose is reached by a joint-space closed-loop ramp. Check it does not sweep through the box or stop. If it does, move the stop.
- A crash or Ctrl+C: torque is disabled first, then P = 16 is restored if the bus still answers, and Ctrl+C is re-raised (a second
  Ctrl+C is never swallowed). Whatever happens, the next lerobot `connect()` writes P = 16, I = 0, D = 32 again on every motor.
- First real run: use a lower `current_limit_mA` than you believe you need, and raise it only if the first 5 mm trial is nowhere near it.
- STS3215 protection current (EEPROM) is a separate hardware limit; lerobot only sets it for the gripper (`API_NOTES.md`).

## Reporting honestly

Quote P values, deltas, n per cell, the contact-pose repeatability, and that current is a proxy. If stiff and soft look the
same, say so; it is a legitimate result for a position loop with a sloppy contact pose.
