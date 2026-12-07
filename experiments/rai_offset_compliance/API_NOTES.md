# lerobot 0.5.1 API notes (SO-101 follower, Feetech bus)

Source: `lerobot-0.5.1-py3-none-any.whl`, downloaded with
`pip download lerobot==0.5.1 --no-deps --python-version 3.12 --only-binary=:all:` into a scratch
dir outside the repo and unzipped. Paths below are inside the wheel, relative to `lerobot/`.
Line numbers are for that exact wheel. Nothing here was run against real hardware.
Note: 0.5.1 requires Python >= 3.12 (pip on the 3.10 build VM refused it), so the Windows .venv
must be 3.12 or newer. The VM never imported lerobot; the dry run uses a fake that copies the
interface below.

Items marked (web) come from the Feetech/Waveshare STS memory table, not from lerobot:
https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation (retrieved 2026-12-06).

## Connecting

- `SO101Follower` is an alias of `SOFollower` (`robots/so_follower/so_follower.py:232-233`).
  Config class `SO101FollowerConfig` = `SOFollowerRobotConfig` (`config_so_follower.py:44-53`) with
  fields `port`, `disable_torque_on_disconnect=True`, `max_relative_target=None`, `cameras`, `use_degrees=True`
  (`config_so_follower.py:24-42`). `id` comes from `RobotConfig`.
- `connect(calibrate=True)` (`so_follower.py:88-105`): `bus.connect()`, optional `calibrate()`, cameras,
  then **`self.configure()`**. The repo's scripts call `connect(calibrate=False)` (tests/joint_check.py,
  tests/teleop_live.py), which skips calibration and loads the file calibration for `id` at construction.
- Calibration file: `<HF_LEROBOT_CALIBRATION>/robots/so_follower/<id>.json`
  (`robots/robot.py:49-55`, `utils/constants.py:73-75`; default root `~/.cache/huggingface/lerobot/calibration`).
- Motors: ids 1-6 `sts3215`, joints shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll in
  `MotorNormMode.DEGREES` when `use_degrees=True`; gripper in `RANGE_0_100` (`so_follower.py:49-62`).
- Bus defaults: protocol 0, 1 000 000 baud, timeout 1000 ms (`motors/feetech/feetech.py:35-37`).
  Needs `scservo_sdk` from the `feetech-servo-sdk` pip package (`feetech.py:125`; extra `lerobot[feetech]`).

## What lerobot sets by default (this matters for the gains)

`SOFollower.configure()` (`so_follower.py:155-169`), run on EVERY `connect()`:

```
with bus.torque_disabled():
    bus.configure_motors()                      # Return_Delay_Time=0, Maximum_Acceleration=254, Acceleration=254 (feetech.py:221-229)
    for motor: Operating_Mode = POSITION(0)
               P_Coefficient = 16     # comment in source: "Set P_Coefficient to lower value to avoid shakiness (Default is 32)"
               I_Coefficient = 0
               D_Coefficient = 32
    gripper only: Max_Torque_Limit=500, Protection_Current=250, Overload_Torque=25
```

So: factory P is 32 (per the lerobot comment), lerobot runs 16, and every `connect()` resets all six motors
to P=16/I=0/D=32 with torque briefly disabled. Consequence for this experiment: gains must be written AFTER
connect, and a reconnect undoes them (a safety net, since a crash leaves P=16 after the next connect).
`torque_disabled()` re-enables torque in its `finally` (`motors/motors_bus.py:663-678`).

## P/I/D registers

`motors/feetech/tables.py:41-101` (`STS_SMS_SERIES_CONTROL_TABLE`, used for `sts3215`, `tables.py:180`):

| name | address | bytes |
|---|---|---|
| P_Coefficient | 21 | 1 |
| D_Coefficient | 22 | 1 |
| I_Coefficient | 23 | 1 |
| Torque_Enable | 40 | 1 |
| Acceleration | 41 | 1 |
| Goal_Position | 42 | 2 |
| Torque_Limit | 48 | 2 |
| Lock | 55 | 1 |
| Present_Position | 56 | 2 |
| Present_Velocity | 58 | 2 |
| Present_Load | 60 | 2 |
| Present_Voltage | 62 | 1 |
| Present_Temperature | 63 | 1 |
| Present_Current | 69 | 2 |
| Max_Temperature_Limit | 13 (EEPROM) | 1 |
| Protection_Current | 28 (EEPROM) | 2 |

- Write one value: `robot.bus.write("P_Coefficient", "elbow_flex", 8)` (`motors_bus.py:1051-1085`, acknowledged write,
  raises on comm error). Read back: `robot.bus.read("P_Coefficient", "elbow_flex")`.
- Range (web): P, I, D are 0-254, I default 0. P is in EEPROM; `disable_torque()` writes Torque_Enable=0 AND Lock=0,
  `enable_torque()` writes 1 and Lock=1 (`feetech.py:295-309`). With Lock=0 the value is saved to flash (web), so a
  gain written while torque is disabled persists across power cycles until the next lerobot `connect()` rewrites 16.
  EEPROM endurance is not documented in what I read, so `run_trial.set_gains` skips the write when the registers already hold the target.
- lerobot only ever writes P with torque disabled. I copied that pattern (arm resting at park, same as `configure()`).
  Whether the STS3215 accepts a P write with torque enabled was not verified, so it is not used.

## Reading state

- `robot.get_observation()` (`so_follower.py:178-193`) = `bus.sync_read("Present_Position")` plus camera frames, keys `"<joint>.pos"`.
- `bus.sync_read(data_name, motors=None, *, normalize=True, num_retry=0)` (`motors_bus.py:1112-1150`): one group-sync-read
  packet for all motors, returns `{motor_name: value}`. Only `Goal_Position` and `Present_Position` are normalised
  (`feetech.py:39`, `NORMALIZED_DATA`); every other register comes back as the raw integer after sign decoding.
- **Present_Position** in DEGREES mode: `(raw - mid) * 360 / 4095`, `mid = (range_min + range_max)/2` from the calibration
  (`motors_bus.py:838-865`). Sign-magnitude bit 15 decoded (`tables.py:207-216`, `encoding_utils.py:29-36`).
- **Present_Current**: address 69, 2 bytes. It is NOT in the sign-magnitude table (`tables.py:207-216`), so lerobot returns
  the raw unsigned count. Unit (web): 6.5 mA per count. So direction of force is not in this signal. lerobot itself uses it
  only in `rl/joint_observations_processor.py:166`.
- **Present_Load**: address 60, 2 bytes, bit 10 is the direction bit and lerobot decodes it (`tables.py:208`), so it is signed.
  Unit (web): 0.1 %. It reports drive duty, not measured torque.
- **Present_Temperature**: address 63, 1 byte, deg C (web). **Present_Voltage**: 62, 0.1 V (web).
- Cost: each `sync_read` is one serial round trip for 6 motors. The trial loop does 1 write + 3 reads per tick
  (position, current, load) and 1 temperature read every 0.5 s. A single raw read of registers 56-70 would be faster but
  needs private methods (`_setup_sync_reader`, `sync_reader.getData`, `motors_bus.py:1160-1190`), so it is not used.
  Achieved rate on the real arm is unmeasured; the dry run reports a simulated ~142 Hz which means nothing for hardware.

## Sending goals

- `robot.send_action({"shoulder_lift.pos": deg, ...})` (`so_follower.py:196-221`). With `max_relative_target=None` it
  goes straight to `bus.sync_write("Goal_Position", goal_pos)` (no readback, one packet). With a float it first does an extra
  `sync_read("Present_Position")` and clamps (`robots/utils.py:83-110`; must be a float, an int raises TypeError). The experiment
  uses `None` and does its own tracking-error abort.
- `sync_write` un-normalises DEGREES with `int(val*4095/360 + mid)` (`motors_bus.py:867-890`): truncation, so the goal
  resolution is one encoder step, about 0.088 deg.
- Gripper takes 0-100, not degrees.

## Torque, disconnect

- `bus.disable_torque(motors=None, num_retry=0)` / `bus.enable_torque(...)` (`feetech.py:295-309`), `bus.torque_disabled()` context manager.
- `robot.disconnect()` (`so_follower.py:224-229`) -> `bus.disconnect(disable_torque_on_disconnect=True)` which calls
  `disable_torque(num_retry=5)` (`motors_bus.py:534-548`). The arm goes limp, so it falls to its gravity equilibrium
  (the repo treats PARK as that pose, see CLAUDE.md).

## Things I could not confirm from the code

1. What the servo does at the instant torque is re-enabled at the end of `configure()`: goal register content is whatever was
   last written, so a stale goal could cause a jerk. The repo's scripts have the same exposure; `run_trial.connect_and_hold`
   sends the present position as a goal immediately after connect to shorten the window, it cannot remove it.
2. (Handled in code since 2026-12-07: `common.decode_present_current` decodes bit 15 as sign, abort uses the magnitude. Still check the raw register on the arm.) Whether `Present_Current` is really unsigned on the STS3215 firmware in Jaime's arm. The web table states no sign bit; lerobot
   applies none. Check by pushing the arm both ways with torque on and watching the raw numbers.
3. Servo dead zones (CW/CCW_Dead_Zone, registers 26-27, `tables.py:63-64`) are not set by lerobot; their values on this arm are unread.
   They add a position band where P produces no force, which would bias the low-gain results. `capture_pose`/trial scripts do not read them.
