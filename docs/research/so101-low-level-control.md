# SO-101 low-level control: can the coursework controllers run on the real arm?

Research date: 2026-12-06. Scope: hardware feasibility and published practice only. Nothing here derives or solves any part of the coursework (no equations of motion, control laws or MATLAB).

Conventions: "Verified" means I read it in the cited source. "Community claim" means a single GitHub issue, README or blog that I could not cross-check. "Unverified" means I could not confirm it. "My estimate" is arithmetic or inference by me, not from a source.

## Summary

The STS3215 has no torque or current command mode. It has four operating modes (position, closed-loop speed, open-loop PWM, step). The only way to get something torque-like is PWM mode (mode 2): you write a signed duty cycle, which is a voltage command, so motor torque is roughly proportional to (duty * supply voltage - back-EMF) / winding resistance, with a 345:1 gearbox in between. The servo reports position, speed, load, voltage, temperature and current, but current is coarse (6.5 mA per count) and there is no torque sensor, so you control torque open loop and cannot close a torque loop. A host loop at roughly 200-300 Hz for 3 to 6 servos looks achievable at 1 Mbaud; one community project runs 250 Hz on 6-servo arms in PWM mode and reports a 1.16 ms state read. There is at least one public repo doing gravity compensation and impedance control on SO-101 arms through PWM mode, which is the best evidence that the idea works at all. Its own write-up says the arm feels "lighter, not fully weightless" because static friction is 0.3 to 0.6 N·m per joint. That friction, plus the high reduction ratio, is the main obstacle: the servo gear train dominates the dynamics, so the arm is far from an ideal rigid-link, torque-driven plant. PD plus gravity compensation is realistic in PWM mode. Computed torque and passivity-based schemes are possible as a software exercise but will mostly demonstrate friction and model-error handling, not the clean rigid-body behaviour the coursework simulations show. Sliding mode is feasible in structure but chattering through a 250 Hz PWM command and gear backlash makes it a poor showcase. Position mode with a shaped reference is safe and easy but is not torque control, and the servo's own P/D loop sits inside your loop.

## 1. Torque-like control on the STS3215

### 1.1 Operating modes (verified)

- Waveshare's ST servo memory map lists Mode at address 33 with values 0 to 3: position, constant speed, PWM open-loop, step. Source: [Waveshare ST Servo memory map](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation).
- The translated Feetech datasheet lists the same four modes (angle servo default, speed closed-loop, speed open-loop, step relative to current position). Source: [STS3215 datasheet (translated)](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf). The translation is garbled in places and gives no register map.
- lerobot exposes the same four as an enum: POSITION (default), VELOCITY, PWM (open-loop), STEP. Source: local installed `lerobot` 0.5.1 `motors/feetech/feetech.py` (the previously cited Mintlify mirror at `mintlify.com/huggingface/lerobot/motors/feetech` returns HTTP 410 Gone).
- lerobot's SO follower configures POSITION mode with P=16, I=0, D=32 (defaults in config_so_follower.py). Sources: [config_so_follower.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/robots/so_follower/config_so_follower.py), [so_follower.py](https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/robots/so_follower/so_follower.py). An NVIDIA Isaac doc quotes the same P=16, I=0, D=32 for real SO-101 hardware: [Isaac so101 sinus motion](https://docs.nvidia.com/isaac-os/reference/applications/so101-sinus-motion).
- The follower code sets Max_Torque_Limit=500, Protection_Current=250 and Overload_Torque=25 on the gripper only. The code comments describe 500 as 50% of max torque and 250 as 50% of max current.

I did not read the lerobot version you run (0.5.1) line by line; the files above are the main branch as served on the fetch date. Check your installed copy before relying on exact defaults.

### 1.2 Relevant registers (Waveshare table, verified; STS series)

| Register | Address | Bytes | Unit |
|---|---|---|---|
| Mode | 33 | 1 | 0 position, 1 speed, 2 PWM, 3 step |
| P coefficient | 21 | 1 | scaled by 1/4 per Waveshare |
| D coefficient | 22 | 1 | scaled by 1/8 per Waveshare |
| I coefficient | 23 | 1 | none |
| Acceleration | 41 | 1 | 8.7 deg/s^2, 0 = maximum |
| Goal position | 42 | 2 | 0.087 deg (4096 steps/rev) |
| PWM open-loop speed (called Goal_Time in lerobot/community code) | 44 | 2 | 0.1% duty |
| Goal speed | 46 | 2 | 0.732 RPM or 0.0146 RPM per count (phase byte) |
| Torque limit | 48 | 2 | 0.1% |
| Overload torque | 36 | 1 | 1% of max torque |
| Protection current | 28 | 2 | 6.5 mA |
| Present position | 56 | 2 | 0.087 deg |
| Present speed | 58 | 2 | 0.732 RPM or 0.0146 RPM per count (phase byte) |
| Present load | 60 | 2 | 0.1% |
| Present voltage | 62 | 1 | 0.1 V |
| Present temperature | 63 | 1 | deg C |
| Present current | 69 | 2 | 6.5 mA |

Source: [Waveshare ST Servo memory map](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation). That page says there is no separate "Goal time" register and that address 44 is the PWM open-loop speed, explicitly listing `Value: 0 - 1000`, `Initial Value: 1000`, `Unit: 0.1%`, `BIT10 is the direction bit` (confirmed also in the [Mantech STS3215 datasheet](https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf) p. 3: "full scale is 1000 = 100% torque output"). The xlerobot gravity-compensation repo writes the PWM duty to `Goal_Time` at address 44 with a sign bit at bit 10. Verified in local `lerobot` 0.5.1 `motors/feetech/tables.py`: `Goal_Time` is `(44, 2)` in `STS_SMS_SERIES_CONTROL_TABLE`, but `Goal_Time` is NOT in `STS_SMS_SERIES_ENCODINGS_TABLE` (nor added by PR 2223), so `lerobot` 0.5.1 does not auto-encode bit 10 for negative PWM values and you must sign-magnitude encode them manually.

Resolution and gearing: 12-bit magnetic encoder, 0.088 deg per step, gear ratio 1/345, 1 Mbps default baud ([datasheet translation](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf)). The SO-101 follower uses all 1/345 (C001) servos; the leader uses a mix of 1/147, 1/191 and 1/345 ([TheRobotStudio SO-ARM100 repo](https://github.com/TheRobotStudio/SO-ARM100)). The 7.4 V version has stall torque of 16.5 kg.cm at 6 V per the same repo; a 12 V version is 30 kg.cm. Protection thresholds from the datasheet: overload above 80% of locked-rotor torque for 2 s, overcurrent above 2 A for 2 s, torque cut above 70 deg C.

### 1.3 Can you command something proportional to torque?

Yes, only through PWM mode (mode 2), and only in the voltage sense.

- The PWM duty sets average motor voltage. Torque is then roughly proportional to (V_applied - back-EMF) / R, so at standstill torque is roughly proportional to duty, and falls as speed rises. This is the physics you described; it is my framing, but the xlerobot repo states the same working assumption: torque is about duty times stall torque at low speed.
- There is no documented torque or current command mode. The xlerobot README says the STS3215 "has no current/torque mode, but it has an open-loop PWM mode". Source: [PrinceP/xlerobot-gravity-compensation](https://github.com/PrinceP/xlerobot-gravity-compensation) (community claim, consistent with the register map above).
- Torque_Limit (0.1% units) caps output in either mode and is used by that repo as a safety cap equal to its max PWM.
- Current sensing: Present_Current at address 69, 6.5 mA per count, so a 2 A overcurrent limit is about 300 counts. The xlerobot repo does not use Present_Current and reads "pos/speed/load" only. Present_Load (address 60) IS explicitly documented in both the Waveshare memory map ("Current control output voltage duty cycle driving the motor; BIT10 is the direction bit", 0.1% units) and Mantech datasheet p. 3 ("the current control output drives the voltage duty cycle of the motor"): it reports commanded output duty cycle, not a torque measurement. For a different servo family, the TinyARM-X authors state that "current readings saturate at commanded values and do not indicate motor torque" ([arXiv 2611.24554](https://arxiv.org/pdf/2611.24554)); that is about Dynamixel XL330, so do not assume it transfers.
- Consequence: you can identify a "PWM per N·m" scale empirically (the xlerobot repo does this with break-away tests) but you cannot verify delivered torque with a sensor. Torque accuracy is limited by supply voltage sag, temperature, friction and the voltage-dependent PWM-to-torque map.

### 1.4 Documented projects

- Gravity compensation, impedance control and compliant two-arm board hold on XLeRobot SO-101 arms, in Rust on a Jetson, PWM mode: [PrinceP/xlerobot-gravity-compensation](https://github.com/PrinceP/xlerobot-gravity-compensation). Key reported facts (community claim, single repo, I read the README only): 250 Hz default (4 ms per arm, one thread and bus per arm); gravity from a URDF tree walk, checked against Pinocchio; `make identify` runs break-away PWM tests to estimate sign, friction PWM and PWM per N·m; static friction 0.3 to 0.6 N·m per joint; arm feels "lighter, not fully weightless"; safety faults above 4 rad/s, more than 5 deg outside calibrated range, or 3 consecutive readings above 60 deg C or below 10.5 V; a virtual wall within 6 deg of each range end; start at scale 0.5 with ramp-in; every exit path holds the arm; a kill -9 leaves motors at their last PWM; the arms ran at 12 V, not the usual 7.4 V SO-101 supply; and two critical firmware 3.10 PWM-mode caveats: switching to PWM mode makes `Present_Position` drop its homing offset (measured +1164-step jump on `wrist_roll` where offset was 1163), and modes must be switched with torque ON and EEPROM lock closed (turning torque off first dropped the loaded elbow and hung the motor). The repo does not say whether any torque is verified against an external sensor.
- Sensorless bilateral teleoperation with identified nonlinear dynamics compensation and a disturbance observer: [arXiv 2507.06174](https://arxiv.org/abs/2507.06174). The hardware is the CRANE-X7 with a 1 kHz loop, not an SO-101 or Feetech arm (read from the HTML version). Useful as the standard recipe, not as evidence about STS3215.
- Torque-controlled desktop arms built on purpose with Dynamixel XL330 because "preliminary testing found that the Dynamixel actuators possess significantly less backdriving torques", and describing the SO-101 as having "only rigid position control with high gearreduction servos": [TinyARM-X, arXiv 2611.24554](https://arxiv.org/pdf/2611.24554). This is the clearest published statement of why STS3215 arms are a poor torque-control platform.
- Leader-arm gravity compensation or force-feedback teleop specifically on SO-100/SO-101: I searched repeatedly and found no mature, documented project beyond the xlerobot repo. FACTR ([arXiv 2502.17432](https://arxiv.org/pdf/2502.17432)) uses a gravity-compensated leader but on Dynamixel hardware (not read in detail; unverified for Feetech). Koch arms use Dynamixel, which has a current mode; I did not verify lerobot's Koch implementation.

## 2. Achievable loop rate and safety

### 2.1 Bus

- 1 Mbps half-duplex TTL, 8N1, so 10 bits per byte and 10 microseconds per byte on the wire ([datasheet translation](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf); local `lerobot` 0.5.1 `motors/feetech/feetech.py` defines `DEFAULT_BAUDRATE = 1_000_000`).
- My estimate of wire time, protocol-0 packets: a sync read of 2-byte Present_Position from 3 servos is roughly 35 bytes in total, about 0.35 ms; a sync write of 2-byte goals to 3 servos is about 19 bytes, about 0.2 ms, with no reply. For 6 servos about double. Adding Present_Speed and Present_Load in one block read grows replies only modestly. This ignores USB-serial latency and per-servo return delay, which usually dominate.
- Measured numbers (community): a 6-motor state read takes 1.16 ms at 1 Mbaud, and the same author says the bus, not the scheduler, sets the rate, with a Holoscan graph capping at about 300-400 Hz ([xlerobot repo](https://github.com/PrinceP/xlerobot-gravity-compensation)). TinyARM-X reports about 1000 Hz for chains of up to 7 Dynamixel actuators reading only positions (different servo family, [arXiv 2611.24554](https://arxiv.org/pdf/2611.24554)). The NVIDIA Isaac application runs the real SO-101 at 100 Hz ([docs](https://docs.nvidia.com/isaac-os/reference/applications/so101-sinus-motion)). Standard lerobot teleop targets 60 Hz; one issue log shows 16.74 ms per iteration ([lerobot issue 3131](https://github.com/huggingface/lerobot/issues/3131)), though that log ran with `'cameras': {}` (no cameras) and Hiwonder HX-30HM / HX-10HM servos rather than genuine Feetech STS3215.
- Reliability: that issue reports intermittent "Incorrect status packet" failures on an SO-101 bus (Hiwonder servos, no cameras), worked around with a 5-attempt retry and 2 ms sleep, and lowering to 30 Hz helped but did not eliminate them. Genuine Feetech STS3215 buses also see corrupted status packets: `lerobot` `main` `config_so_follower.py` adds `num_read_retries = 2`, and xlerobot notes a corrupted reply once read 62 deg C on a 35 deg C elbow, so it requires 3 consecutive readings before faulting. Any torque-mode loop must tolerate dropped or corrupt reads, which is a much harder requirement in PWM mode than in position mode, because a stale PWM command keeps driving the motor.
- lerobot's `configure_motors` sets `return_delay_time=0` to minimise response delay (confirmed in local `lerobot` 0.5.1 `motors/feetech/feetech.py`; the Mintlify docs mirror returns HTTP 410).

### 2.2 Is a host-side computed-torque loop plausible?

Rate-wise, yes: 100 to 250 Hz for the 3 joints you care about (plus holding pan, roll and gripper in position mode) is consistent with the evidence. Python with lerobot's bus would likely sit nearer 100 Hz with jitter (my estimate; not measured). Jitter, not mean rate, is the risk: an operating-system scheduling hiccup leaves the last PWM applied. Also, with the servo's firmware and a 345:1 gear train, bandwidth is limited by the plant, not the bus.

Latency in position mode is large: one issue reports real followers lag their goal stream by 110-190 ms under the default acceleration setting ([mujoco_menagerie issue 368](https://github.com/google-deepmind/mujoco_menagerie/issues/368), community claim, firmware acceleration profile). That is for position mode with the default acceleration of 254; PWM mode bypasses the profile.

### 2.3 Safety measures in use

- Torque_Limit, Overload_Torque and Protection_Current registers (lerobot sets them on the gripper), plus firmware protection at 2 A for 2 s and 70 deg C (datasheet).
- Host-side: velocity limit, range limit with margin, temperature and voltage faults with debounce, virtual walls, torque scaled up from 0.5, ramped gravity term, hold-in-place on any exit (xlerobot repo).
- lerobot: `max_relative_target` caps goal steps (default None).
- Gap: a hard-crash host leaves the last PWM applied. A hardware watchdog is not documented for the STS3215 in anything I found; treat that as unverified and keep a physical power cutoff within reach.

## 3. Model parameters

### 3.1 The URDF in this repo (verified by reading it)

File: `urdf/so101_new_calib.urdf` in the repo. It has inertial tags with non-trivial values on every real link, with mass, centre of mass and a full inertia tensor, derived (judging by the structure) from CAD. Masses in kg:

| Link | Mass |
|---|---|
| base_link | 0.147 |
| shoulder_link | 0.100006 |
| upper_arm_link | 0.103 |
| lower_arm_link | 0.104 |
| wrist_link | 0.079 |
| gripper_link | 0.087 |
| moving_jaw | 0.012 |

The total is about 0.63 kg (my sum). The gripper_frame_link has a placeholder 1e-9 mass. Joint limits carry `effort="10" velocity="10"` on every joint, which is a placeholder, not a servo spec (the servo stalls near 1.6 N·m at 6 V, from 16.5 kg.cm; my conversion). There are no `<dynamics>` tags, so no damping or friction is given.

Plausibility: the numbers are CAD-based point estimates assuming one material and fill density, as is standard for CAD-exported URDFs. Servos sit inside the links, so servo and printed-part masses are lumped together. I found no published check of these masses against a physical weighing. Treat them as plausible starting values with unknown error (probably tens of percent on centres of mass; this is a guess). The xlerobot repo uses these inertials for gravity and checks only that its code matches Pinocchio, which verifies software, not physical accuracy. A general discussion of why 3D-printed part inertia is hard to get right is at [discourse.openrobotics.org](https://discourse.openrobotics.org/t/does-anyone-else-struggle-to-get-accurate-inertia-and-mass-values-for-3d-printed-parts-in-sim/56201) (not read in detail).

### 3.2 Published identification of the servo/arm

- No peer-reviewed system identification of the SO-100/SO-101 that I could find.
- Community, MuJoCo Menagerie issue 368: an opt-in STS3215 actuator model with joint damping 1.5616, frictionloss 0.1905, armature 0.02392, a kp of 21.61 (servo P loop acting on PWM duty), slew limit 2.871 and force range of plus or minus 7.152 (12 V duty limit), measured on one bench servo at 12 V with lerobot default registers; a later commenter's independent 50 Hz step-response identification gave kp 18.33, kd 1.34, frictionloss 0.20, armature 0.0211. Reported tracking improvements: joint RMSE 2.23 to 1.25 deg, tip RMS while moving 25.1 to 9.0 mm on one arm. Source: [issue 368](https://github.com/google-deepmind/mujoco_menagerie/issues/368). This is a single community issue, units are MuJoCo joint-side units, and I could not see the method details. Treat as indicative only. It was measured at 12 V, so it does not map directly to a 7.4 V arm.
- The so101-sim2real repo does sysid of kp, kd and latency, but only on synthetic data from its own model; the README says it is not validated on hardware ([Aron0709/so101-sim2real](https://github.com/Aron0709/so101-sim2real)). Do not cite it as evidence about real servos.
- xlerobot's friction estimate is 0.3 to 0.6 N·m static per joint ([repo](https://github.com/PrinceP/xlerobot-gravity-compensation)).
- Gear ratio: 1/345 for all follower joints; leader differs (SO-ARM100 repo above).

Inference (mine, from the numbers above, not from a source): an armature of about 0.02 against link inertias on the order of 1e-4 to 1e-3 kg m^2 in the URDF suggests reflected rotor inertia exceeds link inertia by roughly an order of magnitude, and static friction of 0.3-0.6 N·m is comparable to or larger than typical gravity torques on a 0.6 kg arm with link lengths around 0.1 m. If true, inertial coupling between joints is a small part of the real dynamics, which matters for what a model-based controller can show. This needs checking by your own measurement.

### 3.3 Standard identification methods and cost

- Linear-in-parameters regressor form, identify the base (identifiable) parameter set, least squares or weighted least squares, on data from an optimised excitation trajectory; friction as Coulomb plus viscous (sometimes Stribeck); torque from motor current via a torque constant. Refs: Gautier and Khalil excitation trajectories and base parameters; Swevers et al. periodic Fourier-series excitation. Entry points I found (not read in full): [Fourier-based optimal excitation trajectories (Robotica)](https://www.cambridge.org/core/journals/robotica/article/fourierbased-optimal-excitation-trajectories-for-the-dynamic-identification-of-robots/C828D37408E35D40FF4E5070E129960D), [convex-optimisation identification for the dVRK, arXiv 1902.10875](https://arxiv.org/pdf/1902.10875), [excitation optimisation, arXiv 2401.16566](https://arxiv.org/pdf/2401.16566).
- Cost on this arm: the usual method needs a torque or current measurement. Here you have only a PWM command and a coarse 6.5 mA current reading, so you would identify "PWM-referred" parameters (a lumped scale factor per joint) rather than physical masses. Expect a few days: write a data logger, a Fourier excitation trajectory within limits, filtering of position-derived velocity and acceleration from 0.088 deg quantised encoders, and verification on held-out trajectories. Time estimate is mine.
- Practical shortcut seen in the field: break-away PWM tests for friction and PWM-per-torque scale, combined with the CAD gravity model (xlerobot repo).

## 4. Feasibility verdict

(a) PWM mode with a host loop; (b) position mode with a shaped reference.

| Controller family | (a) PWM + host loop | (b) Position mode, shaped reference | What it would and would not demonstrate |
|---|---|---|---|
| PD + gravity compensation | Realistic. The xlerobot repo is a close precedent. Needs friction handling and a PWM-per-torque scale. | Possible as a position offset that cancels gravity sag through the servo's P gain; the servo P gain becomes your Kp, you do not choose it freely. | (a) shows gravity compensation vs friction with real hardware limits. (b) shows only a static sag correction, not torque control. |
| Inverse dynamics (computed torque) | Possible in software at 100-250 Hz. Likely to be dominated by friction and motor dynamics, with an inertial model that adds little (see 3.2 inference). Needs identification first. | Not meaningful: the servo's inner loop is not a torque source, so the model-based decoupling has nothing to act on. A shaped-trajectory feed-forward is the nearest thing. | (a) shows the sensitivity of model-based control to unmodelled friction, a useful but different lesson. (b) shows nothing about computed torque. |
| Sliding mode | Structurally feasible. Switching term through a 100-250 Hz loop, backlash and 345:1 gears will give chatter and heating. Use a boundary layer. | Not meaningful. | (a) mainly demonstrates chattering and its mitigation, not robustness to parameter error in the clean sense. |
| Passivity-based (plain, robust, adaptive) | Plain and robust versions are possible with the same caveats as computed torque. The adaptive damping-estimate version is plausible for a viscous term. | Not meaningful. | (a) the adaptive estimate of friction/damping is arguably the most natural fit, since friction dominates; but with no torque ground truth you cannot say if the estimate is right. |

Verdict (my judgement): do (a) for PD plus gravity compensation first, as a small side project with a clear safety plan; it has a published precedent and fits the hardware. Treat the model-based families as a comparison exercise between simulation and a hardware plant that violates the ideal assumptions, not as a replication of the coursework results. Option (b) is safe but is only position control with extra steps. A cheap check before committing: measure holding PWM versus pose and static break-away PWM per joint, then compare with gravity torque from the URDF to see how large friction is against gravity.

## 5. How others teach or demo these controllers on cheap servo arms

- Computed torque on a low-cost heavy cast-aluminium arm using an Arduino, compared with PID and cascade PID, on the shoulder joint: [JITEKI paper](https://journal.uad.ac.id/index.php/JITEKI/article/view/24646). Abstract only read; the actuators are not stated there.
- Open-source torque-controlled desktop arms (TinyARM-X) were built partly because hobby servos are hard to backdrive: [arXiv 2611.24554](https://arxiv.org/pdf/2611.24554).
- Dynamixel-based gravity compensation controllers exist (the ROS open_manipulator gravity compensation controller, which computes holding torques with KDL): [ROS index](https://index.ros.org/p/om_gravity_compensation_controller/). I did not confirm how it commands torque.
- I found no course or lab that teaches computed torque, sliding mode or passivity control specifically on STS3215/SO-100 arms. Searches were broad, but absence of results is not proof of absence.

## Decisions for Jaime (suggestions, not instructions)

1. Do it at all? Option A: skip, finish coursework in simulation. Option B: run a small PD plus gravity compensation test in PWM mode. Evidence suggests B is achievable (xlerobot precedent) but only after a short friction characterisation, so the time cost is moderate.
2. Which arm? Option A: the follower you use for the FYP-adjacent teleop project. Option B: a spare or leader arm. Suggestion (revised after G1): avoid the arm the main project depends on, because PWM mode can leave a motor driving on a crash and stripped gears have been reported on 30 kg.cm SO-101 STS3215 servos under stalls above 15% torque limit ([hbrobotics thread](https://groups.google.com/g/hbrobotics/c/wMPp7it97i4), verified in G1; the poster also confirmed metal gears inside).
3. First experiment (revised after G1): measure break-away PWM, holding PWM versus pose, and Present_Current versus PWM on the three pitch joints, before any controller. Present_Load (addr 60) is documented as commanded output voltage duty cycle rather than a torque measurement, so do not treat it as torque feedback; this test tells you quickly whether friction swamps gravity and whether Present_Current (6.5 mA/count) is usable as a torque proxy.
4. Which families on hardware? Suggestion: PD plus gravity compensation, then adaptive passivity-style friction estimation as the second target; leave computed torque and sliding mode to simulation unless the friction test shows the arm is better behaved than the literature suggests.
5. Language and loop: Python via lerobot's bus (simplest, about 100 Hz, jitter) versus a small C++/Rust loop (xlerobot style, 250 Hz). Suggestion: start in Python at 100 Hz with conservative gains, move only if jitter is the observed problem.
6. Safety layer before any run (revised after G1): Torque_Limit cap, velocity and range faults, temperature and voltage debounce, scaled start, hold-on-exit, hand on the power switch (mirroring xlerobot). In addition, account for three PWM-mode pitfalls found in G1: (a) `lerobot` 0.5.1 does not auto-encode bit 10 for `Goal_Time` (addr 44), so encode negative PWM values manually; (b) on STS3215 firmware 3.10, entering PWM mode drops the homing offset from `Present_Position` (+1164-step jump observed); and (c) switch operating mode with torque ON and EEPROM lock closed, not torque off.
7. Supply voltage: your arm is probably 7.4 V (check); the community identification numbers above came from 12 V arms, so do not reuse their PWM scales or gains.
8. Academic integrity: keep this project separate from the coursework submission, do not reuse coursework code or derivations for it without checking the module's rules, and say so in any write-up. (This report deliberately contains no coursework derivations.)

## Open items I could not verify

- Accuracy of Present_Current (6.5 mA/count) as a torque proxy on STS3215 (resolved in G1: `lerobot` 0.5.1 `tables.py` was checked locally and omits `Goal_Time` from bit-10 sign encoding; `Present_Load` is documented as commanded output voltage duty cycle; full-scale PWM count is explicitly 1000 = 100%).
- Any hardware watchdog on the STS3215.
- Physical accuracy of the URDF masses and centres of mass.
- Whether the 7.4 V SO-101 behaves like the 12 V arms in the community data.

## Sources

- Waveshare ST servo memory map: https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
- STS3215 datasheet (translated): https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf
- Mantech STS3215 datasheet: https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf
- Waveshare ST3215 docs (both 12 V and 7.4 V variants): https://docs.waveshare.com/ST3215_Servo (replaces https://waveshare.com/wiki/ST3215_Servo which returns HTTP 403)
- lerobot Feetech implementation (local `lerobot` 0.5.1 `motors/feetech/feetech.py` and `tables.py`; previously cited Mintlify mirror https://www.mintlify.com/huggingface/lerobot/motors/feetech returns HTTP 410 Gone)
- lerobot so_follower.py: https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/robots/so_follower/so_follower.py
- lerobot config_so_follower.py: https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/robots/so_follower/config_so_follower.py
- lerobot PR 2223 (sign-bit encodings): https://github.com/huggingface/lerobot/pull/2223
- lerobot issue 3131 (sync_read errors, 60 Hz): https://github.com/huggingface/lerobot/issues/3131
- TheRobotStudio SO-ARM100 repo: https://github.com/TheRobotStudio/SO-ARM100
- xlerobot gravity compensation: https://github.com/PrinceP/xlerobot-gravity-compensation
- NVIDIA Isaac so101 sinus motion: https://docs.nvidia.com/isaac-os/reference/applications/so101-sinus-motion
- MuJoCo Menagerie issue 368: https://github.com/google-deepmind/mujoco_menagerie/issues/368
- so101-sim2real: https://github.com/Aron0709/so101-sim2real
- TinyARM-X: https://arxiv.org/pdf/2611.24554
- Sensorless bilateral teleoperation: https://arxiv.org/abs/2507.06174 (HTML: https://arxiv.org/html/2507.06174v5)
- FACTR: https://arxiv.org/pdf/2502.17432
- Computed torque on a low-cost arm (JITEKI): https://journal.uad.ac.id/index.php/JITEKI/article/view/24646
- ROS om_gravity_compensation_controller: https://index.ros.org/p/om_gravity_compensation_controller/
- Fourier excitation trajectories (Robotica): https://www.cambridge.org/core/journals/robotica/article/fourierbased-optimal-excitation-trajectories-for-the-dynamic-identification-of-robots/C828D37408E35D40FF4E5070E129960D
- dVRK identification: https://arxiv.org/pdf/1902.10875
- Excitation optimisation: https://arxiv.org/pdf/2401.16566
- OSRF discourse on 3D-printed inertia: https://discourse.openrobotics.org/t/does-anyone-else-struggle-to-get-accurate-inertia-and-mass-values-for-3d-printed-parts-in-sim/56201
- Repo URDF read locally: urdf/so101_new_calib.urdf

## Changes after audit (G1, 2026-12-06)

- Confirmed full-scale PWM count (1000 = 100%, BIT10 sign) and `Present_Load` meaning (commanded output voltage duty cycle, not torque) from Waveshare ST Servo Memory Map and Mantech datasheet (Sec 1.2, 1.3, Decisions #3, Open items).
- Added local `lerobot` 0.5.1 `tables.py` finding (Sec 1.2, Decisions #6): `Goal_Time` (44, 2) is not in `STS_SMS_SERIES_ENCODINGS_TABLE`, so negative PWM requires manual bit-10 encoding.
- Added `PrinceP/xlerobot-gravity-compensation` firmware 3.10 PWM-mode caveats (Sec 1.4, Decisions #6): `Present_Position` drops homing offset in PWM mode (+1164-step jump) and mode switches must keep torque ON with EEPROM lock closed.
- Replaced dead URLs (Sec 1.1, 2.1, Sources): `mintlify.com/huggingface/lerobot/motors/feetech` (HTTP 410) replaced by local `lerobot` 0.5.1 `feetech.py`; `waveshare.com/wiki/ST3215_Servo` (HTTP 403) replaced by `docs.waveshare.com/ST3215_Servo`.
- Corrected `lerobot#3131` context (Sec 2.1): that 60 Hz log ran with `'cameras': {}` and Hiwonder HX-30HM/HX-10HM servos; noted `lerobot` `main` `num_read_retries = 2` for genuine Feetech buses.
- Added phase-byte unit note to `Present speed` (Table 1.2) and verified `hbrobotics` thread details (Decisions #2).
