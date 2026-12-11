# Servo lag logged run: runbook (D7.5, D7.6)

Script: `experiments/servo_lag/logged_run.py`. Analysis: `experiments/servo_lag/analyse_logged_run.py`.
All commands run from the repo root on Windows with the .venv active. Outputs go to
`outputs/servo_lag/` (gitignored): one `<stamp>_<mode>_P<p>_M<m>.csv` per run plus its `.json`
header, `<stamp>_registers.json` for the dump, and `analysis/` for the comparison.

## Before you start

- Supply: use the **5V 4A** adapter for every run in this list. D7.4 requires it for P=32 and for
  teleop; keeping one supply for all runs keeps them comparable. The script prints a warning for P=24/32.
- The arm rests limp at PARK (folded rest pose) and is powered. Clear the area the arm sweeps:
  up and forward to about 35 cm above the base, forward and low to about 10 cm above the base
  frame. The jaw tip reaches further than the end-effector frame, so watch the low target on the first run.
- Optional offline self-check (no hardware, stubs lerobot for that process only):
  `python -I experiments/servo_lag/test_offline.py`
- Every run asks for ENTER before it connects. Ctrl+C at that prompt sends nothing to the arm.

## How to stop

- **Ctrl+C** in the terminal: the run stops, the arm ramps back to PARK (closed loop, current check on),
  P=16 is restored, torque goes off. Expected exit line: `shutdown: parked=True ... P restored=True`.
- **Ctrl+C a second time** while it parks: torque is disabled at once on every motor and the arm
  drops limp. Support it.
- Teleop: **'q'** in the camera window ends the run the same way as the first Ctrl+C.
- Automatic abort: |current| above 1200 mA on any arm joint for 2 ticks in a row, or any servo at
  55 C or more. The script parks; if the park ramp itself trips on current, it drops torque.
- Last resort: pull the supply. Afterwards P may still read 32 in the servo EEPROM; run step 1
  again to check, and note that any normal lerobot connect (main.py, lerobot-record) writes P=16.

## What to watch

- **Shaking / buzzing** at rest or after a stop, especially at P=32 (wrist_flex is at the new P too;
  wrist_roll and gripper stay at 16). If it oscillates, Ctrl+C.
- **Heat**: the end-of-run summary prints the peak temperature. If any servo is close to 55 C, let
  it cool before the next run.
- **Brownouts**: the arm suddenly going limp or twitching, `Failed to sync read` / `Failed to write`
  errors, or the summary's min voltage dropping well below the 5.2 V seen at rest. Stop and check the supply.
- Lerobot prints `Relative goal position magnitude had to be clamped` on every clamped tick. At
  M=10 and P=16 that is expected; it is what the log is measuring.
- The summary line after each run: loop rate (should be about 30 Hz), `dt > dt_max` (should be 0)
  and `ticks with work > DT` (should be 0). Non-zero means the bus reads stretched the tick.

## Order

### 1. Register dump (read-only, no motion)

    python -m experiments.servo_lag.logged_run --dump-registers

Prints a table of Goal_Velocity, Acceleration, Torque_Limit, Max_Torque_Limit, CW/CCW dead zones,
Minimum_Startup_Force, P/D/I, firmware major/minor, Model_Number, Present_Voltage and some context
registers for all six servos. Check the last line says `torque state unchanged: True`.
The values are what the servos hold now (lerobot's connect writes P/I/D, Acceleration and
Maximum_Acceleration; SRAM registers reset at power-up). Each scripted/teleop run also stores the
same registers read right after its connect, in its JSON header (`registers_after_connect`).

### 2. Scripted runs (the arm moves on its own, about 20 s of motion each)

Same trajectory every run: PARK, reach up and forward (big lift and elbow move, elbow at its
126.6 deg/s cap), swing low and high, two sharp reversals, back to PARK.

    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 16 --max-relative-target 10
    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 16 --max-relative-target 20
    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 32 --max-relative-target 10
    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 32 --max-relative-target 20

Optional, same supply:

    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 24 --max-relative-target 10
    python -m experiments.servo_lag.logged_run --mode scripted --p-gain 24 --max-relative-target 20

Do the first one (P=16, M=10) with a hand near the arm and watch the low target's clearance.

### 3. Short teleop runs (feel and shakiness), about 1 minute each

    python -m experiments.servo_lag.logged_run --mode teleop --p-gain 16 --max-relative-target 10
    python -m experiments.servo_lag.logged_run --mode teleop --p-gain 32 --max-relative-target 10

Same flow as `python main.py --control-law velocity`: extend the RIGHT arm and press ENTER to
calibrate, wait for the ramp to PARK, bring the hand to the ready pose until `teleop ARMED`. Then:
a few large fast reach moves, a few sharp reversals, and about 10 s holding still (for shaking).
'q' in the window to finish. Flags `--camera-index N` and `--control-law position` work as in main.py.

### 4. Analysis

    python -m experiments.servo_lag.analyse_logged_run

Reads every run in `outputs/servo_lag/` and writes `outputs/servo_lag/analysis/results.md`
(comparison table plus per-run detail), `summary.csv` and `analysis.json`. Per run and joint:
command-minus-present lead (max, p95), clamp count, lag (pure delay), reversal coast, top joint
speed reached in each direction, current/temperature peaks, min voltage and loop pacing.
To analyse a subset, pass the JSON files: `python -m experiments.servo_lag.analyse_logged_run outputs/servo_lag/<stamp>_scripted_P16_M10.json ...`
