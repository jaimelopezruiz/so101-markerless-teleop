# Servo tracking lag under the T3 velocity law: mechanism, measurements, options

Decision brief for STATUS.md queue item 9. Research and offline analysis only; nothing that runs the robot was changed. Written 2026-12-08. Jaime decides; this document does not choose.

## 0. The finding, and the short answer

On 2026-12-07 (hardware A/B, set C caps, P=16), large teleop moves made the integrated velocity-law command lead the servos' present position by up to about 19 deg (elbow_flex) and 22 deg (shoulder_lift) while the commanded joint speeds were only about 50 to 70 deg/s. lerobot's `max_relative_target=10` clamped repeatedly, and lerobot 0.5.1 records the unclamped action.

What the analysis below supports:

1. The servo runs a proportional position loop whose output duty is, on Jaime's arm, about **3.1 x P (0.1 % duty) per degree of error** (measured, R2 >= 0.99; BAM's oscilloscope constant gives 2.9 x P). A P loop following a ramp lags by a constant error, error = load offset + speed x tau, with tau inversely proportional to P.
2. The clamp makes this worse than the loop alone. `max_relative_target` caps goal minus present at 10 deg, so at P=16 it caps the duty at about 49 %. Under gravity part of that duty is spent holding the arm, so while the clamp is active the joint cannot move faster than roughly `v_nl x (490 - duty_g) / 1000`. If the command ramps faster than that, the lead keeps growing for as long as the ramp lasts. With plausible parameters this ceiling is 30 to 85 deg/s on a lifting joint, which is the range Jaime commanded. The model reproduces leads of 20 to 39 deg in that case (Section 3). It is a model, not a validation: there is no log of the A/B run.
3. Without the clamp (lerobot's default `max_relative_target=None`), the same model gives a lead of 10 to 18 deg at P=16 and 70 deg/s, and the arm arrives up to 1 s sooner on a 60 deg move (0 to 1.0 s across the cases in Section 3). At P=32 the clamp never fired in the simulated grid.
4. Only four things lift the clamp-imposed ceiling: higher P, a larger `max_relative_target`, less load duty, or a higher motor speed constant (supply voltage). Velocity feedforward and gravity feedforward do not lift it while the clamp is active. A lead limit inside the teleop does not make the arm faster, but it stops the command running ahead, makes recorded equal sent, and cuts how far the arm keeps going after the operator reverses.

## 1. Mechanism

### 1.1 What the servo firmware does

- **Control law.** The STS3215 in Position mode (Operating_Mode 0) runs a PID position loop. The memory map lists P_Coefficient (address 21, "scaled by 1/4"), D_Coefficient (22, "1/8") and I_Coefficient (23) ([Waveshare ST memory table](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation); same content on the secondary [AIFITLAB wiki](https://wiki.aifitlab.com/feetech-servo-motor-docs/feetech-sts-servo-memory-table-analysis)). BAM (Rhoban's identified actuator models, ICRA 2025 paper arXiv 2410.08650) models the STS3215 7.4 V firmware as: an internal target rate-limited to `max_velocity` (default 3400 steps/s, about 299 deg/s), then `duty = (q_target_smooth - q) x kp x 0.166` per rad, clamped to 0.97, the constant "determined using an oscilloscope" ([Rhoban/bam, bam/feetech/actuator.py](https://github.com/Rhoban/bam/blob/main/bam/feetech/actuator.py); [BAM API docs](https://bam.readthedocs.io/en/stable/autoapi/bam/feetech/actuator/index.html)). 0.166 per rad is 2.90 per deg in 0.1 % duty units, per unit of P. BAM's model has no D term.
- **Present_Load** (address 60) is the PWM duty driving the motor, 0.1 % units, bit 10 the direction bit (Waveshare). It is not a torque measurement.
- **Registers lerobot writes** (lerobot 0.5.1, `motors/feetech/feetech.py::configure_motors` and `robots/so_follower/so_follower.py::configure`, called from `connect()` on every connect): Return_Delay_Time 0, Maximum_Acceleration 254 and Acceleration 254, Operating_Mode 0, P_Coefficient 16, I_Coefficient 0, D_Coefficient 32 on every motor; gripper only: Max_Torque_Limit 500, Protection_Current 250, Overload_Torque 25. The comment at `so_follower.py:160` reads "Set P_Coefficient to lower value to avoid shakiness (Default is 32)". lerobot does not write Goal_Velocity (46) or Torque_Limit (48).
- **Acceleration** unit is 8.7 deg/s2 ("0 indicates maximum acceleration"), so 254 is about 2200 deg/s2: a 0 to 60 deg/s ramp in under 30 ms, at most about 1 deg of extra lag. **Running speed** 0 "is the maximum speed by default" (Waveshare). Neither the profile nor the internal rate limit (about 299 deg/s per BAM) is the bottleneck at 50 to 70 deg/s. The values on Jaime's servos have not been read back (UNVERIFIED; see question 10).

### 1.2 Following error of a P loop on a ramp

Model per joint (unsaturated, inertia neglected):

    duty  = k (goal - pos),  k = c P,  c about 3.1 (0.1 % per deg, measured)
    speed = v_nl (duty - duty_g) / 1000

with v_nl the effective no-load speed at full duty and duty_g the duty needed to hold the load (gravity, friction). On a ramp of speed v the steady error is

    e = duty_g / k + v tau,   tau = 1000 / (k v_nl)

This is the textbook type-1 result: a ramp input leaves a constant error 1/Kv per unit slope ([CTM steady-state error table, CMU/UMich](https://www.ece.ualberta.ca/~tchen/ctm/extras/ess/ess.html)), with Kv = 1/tau here.

- **P** sets both terms: doubling P halves the load sag and halves tau.
- **D=32** does nothing on a steady ramp if it acts on the error derivative (error constant). If the firmware applies it to measured velocity it would add a speed-proportional term. Which one it does is UNVERIFIED (BAM omits D).
- **Gravity** enters as duty_g. It is pose dependent and sign dependent: it opposes lifting and assists lowering.
- **Saturation.** Duty tops out at about 97 % (BAM), so the motor's own ceiling is `v_nl (970 - duty_g) / 1000`.
- **Time lag.** At P=16 (k about 49), tau = 1000 / (49 v_nl): 0.17 s at v_nl = 120 deg/s, 0.11 s at 180, 0.08 s at 250. v_nl is the weakest number here (Section 2.4). At 60 deg/s that is 5 to 10 deg of speed lag plus the load sag.

### 1.3 Why the clamp turns a lag into a runaway

`SOFollower.send_action` (lerobot 0.5.1, `so_follower.py:214-217`) reads Present_Position and clips each goal to present +- `max_relative_target` (`robots/utils.py::ensure_safe_goal_position`). So goal - pos <= M, hence duty <= k M. At P=16, M=10: k M is about 490 (49 %). While the clamp is active the joint's speed is at most

    v_clamp = v_nl (min(k M, 970) - duty_g) / 1000

The velocity law integrates its command from its own previous command (`RobotArm.velocity_step`: `theta_prev` advances every tick, independent of the arm). If its commanded speed exceeds v_clamp, the gap grows at (v_cmd - v_clamp) for as long as the ramp lasts. That fits the observation that the lead reached about 20 deg at only 50 to 70 deg/s, far below set C's lift and elbow caps (120.2 and 126.6 deg/s). This is an inference from the model and the A/B notes; the A/B run was not logged.

The c6 dataset (position law, P=16) gives a sanity bound: its observed_state p95 on shoulder_lift is 65.9 deg/s (`docs/research/velocity-caps-evidence.md`, section 2), so this arm can move the lift at about 66 deg/s in some poses and directions. That c6 was recorded with `max_relative_target=10` is likely (it is the record command in CLAUDE.md) but UNVERIFIED for that dataset.

## 2. Measurements from existing data

Script: `experiments/servo_lag/rai_following_error.py` (offline, numpy). Outputs: `rai_following_error_session1.json`, `rai_following_error_smoke_d00.json`, `rai_following_error.json` (pooled), figure `docs/media/tests/servo_lag_static_gain.png`.

### 2.1 Data used, and its limits

- **session1:** 40 trials (P=8 "soft" and P=32 "stiff" on shoulder_lift, elbow_flex, wrist_flex; D=32, I=0; other joints at lerobot's P=16), one protocol: approach 40 mm, orientation locked, plan joint speeds at most 10.8 deg/s.
- **Matched smoke triplet:** `outputs/rai_offset/smoke/g-{lerobot_default,soft,stiff}_d00_t00`, P=16, 8 and 32, 0 mm press, same plan (approach 80 mm, plan max 12.2 deg/s), run 11:29 to 11:38 UTC. This is the only P=16 data.
- **Pooled:** all 54 status-ok trials, used for the static gain only (the other smoke trials were debugging runs with varying approach and orientation settings).
- **Phases:** static windows = last half of pre_hold and hold, and post; moving windows = approach and retreat at least 15 mm before nominal contact (free air), |v_cmd| >= 1 deg/s.
- **Limits.** (1) All moves are slow: at most 12 deg/s, against the 50 to 70 deg/s of the finding, so no measured point is in the regime that matters. (2) The timed synchronised ramps (30 deg/s) are not logged; `run_trial.py` appends rows only inside the plan loop. (3) Each row is stamped after the position, current, load and temperature reads, a few ms after the command was sent, so lags read a few ms low. (4) One arm, one pose family. (5) No P=16 trial in session1.

### 2.2 Static loop gain (strong result)

Present_Load against position error, window means, OLS per gain and joint:

| P | shoulder_lift k/P | elbow_flex k/P | wrist_flex k/P | data |
|---|---|---|---|---|
| 8 | 3.26 | 3.04 | 3.20 | session1, n=60 windows each, R2 0.99 to 1.00 |
| 16 | 3.04 | 3.10 | 3.41 | smoke, n=3 windows each |
| 32 | 2.94 | 3.02 | 2.97 | session1, n=60 each, R2 1.00 |

So k is about 3.1 P (0.1 % duty per deg), linear over errors up to 11 deg (the largest seen). BAM's independent oscilloscope constant gives 2.90 P. At P=16 that is about 49 % duty per 10 deg of error; linearity beyond 11 deg is untested.

### 2.3 Load sag at the start pose (strong result)

cmd - pos, deg, matched smoke triplet:

| | P=8 | P=16 | P=32 |
|---|---|---|---|
| elbow_flex, held after the ramp | -7.45 | -3.58 | -1.64 |
| shoulder_lift, held after the retreat | -9.69 | -5.38 | -2.21 |
| wrist_flex, held after the ramp | 0.91 | 0.21 | 0.21 |

Roughly inverse in P, as the model says (sag = duty_g / k). shoulder_lift shows direction-dependent offsets (after the ramp up vs after the retreat): about 4.7 deg apart at P=16 and 1.6 to 2.4 at P=32, which is friction or backlash on top of gravity. Session1 (n=5 per gain) agrees: elbow -6.99 at P=8 and -1.68 at P=32. This matches the RAI result already in STATUS.md (static tracking error 6.0 deg at P=8 vs 1.0 deg at P=32 at 0 mm).

### 2.4 Following error while moving (weak, slow-speed only)

Free-air windows, error by command direction and an offset-free pure-delay fit (C3), matched triplet:

| joint | apparent delay P=8 | P=16 | P=32 | note |
|---|---|---|---|---|
| wrist_flex | 0.170 s | 0.105 s | 0.060 s | lightest load, measured/commanded speed 0.89 to 1.00 |
| shoulder_lift | 0.450 s | 0.275 s | 0.155 s | mixed with a 1.2 to 6.7 deg direction-dependent offset |
| elbow_flex | (0.000) | (0.495) | (0.370) | elbow barely moves (measured/commanded speed 0.01 to 0.68): not usable |

Session1 (n=20 per cell) gives wrist_flex 0.135 s (P=8) and 0.062 s (P=32), shoulder_lift 0.315 and 0.255 s.

Reading: the delays fall roughly as 1/P plus a few tens of ms (fit to the triplet: wrist_flex 0.023 + 1.17/P s, shoulder_lift 0.057 + 3.15/P s; two-parameter fits through three points, illustrative). At these speeds the error is dominated by load and friction offsets, not by speed x tau, so the "delay" partly absorbs those offsets. Taken at face value, 0.275 s at 60 deg/s would be 16 deg plus about 5 deg of sag on the lift, close to the 22 deg observed, but that extrapolation from 10 deg/s to 60 deg/s is not justified by the data.

**v_nl is not pinned.** A direct fit of measured speed against Present_Load (section D of the script) gives 106 to 147 deg/s per 100 % duty for wrist_flex (R2 0.33 to 0.55) and nothing usable for the loaded joints. The 1/P scaling of the wrist delay implies several hundred deg/s. The datasheet no-load speed at 6 V is 0.238 s/60 deg (about 252 deg/s; [Core Electronics translated datasheet](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf)) and linear scaling to 5.25 V gives about 220 (UNVERIFIED, as in decisions.md). The simulation therefore brackets v_nl at 120, 180 and 250 deg/s.

### 2.5 Current, heat and shakiness in the RAI logs

- **Holding current is not a function of P.** Free-air pre_hold, median |Present_Current| shoulder_lift/elbow/wrist: P=8 9/83/4 mA, P=32 11/75/3 mA. In steady state the duty needed to hold the arm is fixed; P only changes the error needed to produce it.
- **Transient current is.** Peak |current| in the free moving windows, median over trials: P=8 78/104/6 mA, P=16 (one trial) 240/162/13 mA, P=32 344/130/13 mA.
- **Temperature:** the maximum over the session was 39/29/33 C (lift/elbow/wrist) in P=8 trials and 30/29/28 C in P=32 trials, against the experiment's 55 C limit. Gains were interleaved and trials were short (about 15 s), so this says nothing about sustained teleop heating at P=32.
- **Shakiness:** in the 0.7 s static pre_hold windows no position oscillation was seen at any gain (peak-to-peak 0 counts median, at most 1 count = 0.088 deg). That covers only the three pitch joints, static, one pose; wrist_roll and the gripper stayed at P=16.

## 3. Simulation of the clamp and of the candidate fixes (illustrative)

Script: `experiments/servo_lag/clamp_sim.py`; outputs `clamp_sim.json` (486 step and 486 reversal cases), figure `docs/media/tests/servo_lag_clamp_sim.png` (in the left panel the orange "today" curve sits under the green lead-limit curve). One joint, a 60 deg operator step, a joint-space stand-in for the T3 law (kp 10 1/s, cap v_cmd, 0.12 s acceleration ramp, 30 Hz), the servo model of 1.2 with k = 3.05 P, duty limit 970, duty_g applied against motion in both directions (right for lifting, pessimistic for lowering). Not modelled: inertia, backlash, Stribeck friction, D, bus latency. The reversal test sends the target back to 0 at 0.8 s and measures how far the arm keeps going ("coast").

Lifting joint, v_cmd 70 deg/s, duty_g 250 (shoulder_lift in the RAI pose reads 100 to 300), v_nl 120 / 180 / 250:

| case | v_clamp (deg/s) | max lead, recorded - present (deg) | recorded - sent (deg) | time to within 1 deg (s) | coast after reversal (deg) |
|---|---|---|---|---|---|
| P=16, no clamp (lerobot default) | n/a | 18.1 / 14.3 / 12.1 | 0 | 1.30 / 1.13 / 1.07 | 6.5 / 5.0 / 4.0 |
| P=16, M=10 (today) | 29 / 43 / 60 | 39.0 / 31.0 / 22.9 | 29.0 / 21.0 / 12.9 | 2.30 / 1.63 / 1.27 | 10.5 / 10.7 / 9.5 |
| P=16, lead limit 10, then M=10 | 29 / 43 / 60 | 10.0 / 10.0 / 10.0 | 0 | 2.33 / 1.67 / 1.33 | 0.8 / 1.2 / 1.7 |
| P=16, velocity feedforward, M=10 | 29 / 43 / 60 | 36.5 / 28.0 / 19.7 | 26.5 / 18.0 / 9.7 | 2.23 / 1.57 / 1.20 | 6.6 / 7.1 / 6.7 |
| P=16, gravity offset, M=10 | 29 / 43 / 60 | 36.9 / 28.1 / 19.2 | 26.9 / 18.1 / 9.2 | 2.43 / 1.70 / 1.30 | 11.4 / 11.6 / 10.2 |
| P=16, M=20 | 86 / 130 / 180 | 18.1 / 14.3 / 12.1 | 0 | 1.30 / 1.13 / 1.07 | 6.5 / 5.0 / 4.0 |
| P=32, M=10 | 86 / 130 / 180 | 9.7 / 7.8 / 6.7 | 0 | 1.07 / 1.00 / 0.97 | 4.1 / 3.1 / 2.5 |

(The command itself arrives at 0.93 s.) Across the whole grid (P 16/24/32, v_nl 120/180/250, duty_g 0/150/250, v_cmd 50/70, M 10/20): the clamp fired in 11 of 18 cases at P=16, M=10; 2 of 18 at P=24, M=10; none at P=32 or at M=20.

What the model says, with its parameters uncertain:
- The clamp, not the P loop alone, is what lets the lead pass 20 deg at 50 to 70 deg/s.
- Feedforward and gravity offsets cannot beat the clamp ceiling, because the clamp caps the duty regardless of what is asked for. With the clamp out of the way (M=20), feedforward cuts the lead to 4 to 6 deg and the arrival to about 0.9 s (the command's own), but the sent goal then differs from the integrated command by design (6 to 12 deg here), so "recorded" has to be defined.
- The lead limit does not speed the arm up (it arrives as late as with the clamp), but recorded equals sent, and the reversal coast drops from about 10 deg to 1 to 2 deg, less than with no clamp at all.

## 4. Options

Each option: what the arm does, evidence, smoothness, safety, dataset, cost. Options combine; several are partial.

### (a) Raise servo P on the arm joints

- **What changes:** write P_Coefficient (for example 32, the factory default per lerobot's own comment, or 24) on shoulder_lift, elbow_flex and possibly wrist_flex after connect. `configure()` rewrites 16 on every connect, so the write has to come after `connect()` (easy in `main.py`; on the `lerobot-record` path it needs a robot wrapper or plugin, or a patched lerobot).
- **Evidence:** load sag halves at P=32 (2.3); apparent delay falls about 1/P (2.4); k M reaches the duty limit, so the clamp ceiling is gone in the model (3). Community: [so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance) sets P=32 because "at 16 the arm sags and ignores 4-7 deg commands"; [TusharBajaj07/so101-lerobot-setup](https://github.com/TusharBajaj07/so101-lerobot-setup) reports streaming lag 7.0 / 4.4 / 2.7 deg at P=8 / 16 / 32 on an unloaded base, but on 12 V servos with the conditions unstated.
- **Smoothness:** should track closer with less lag. Risk of shakiness: lerobot lowered P to 16 "to avoid shakiness" ([so_follower.py:160]) without published data; [lerobot issue #1333](https://github.com/huggingface/lerobot/issues/1333) reports wrist_roll instability even at P=16 and an improvement at P=4. The RAI static holds at P=32 showed no oscillation on the pitch joints (2.5), which says nothing about teleop with a moving, noisy command.
- **Safety and heat:** higher transient current (2.5), stiffer response to a bad command, same holding current. Sustained heating at P=32 under teleop not measured.
- **Dataset:** reduces the action-state gap and how often the clamp fires; the recorded-vs-sent issue remains whenever it does fire. Gains become part of the dataset's hardware config.
- **Cost:** a few lines in `main.py` plus a record-path mechanism; a hardware check for shaking, heat and current; per-joint choice.

### (b) Lower the caps to what the servos follow

- **What changes:** reduce VEL_MAX_DPS for lift and elbow toward v_clamp.
- **Evidence:** v_clamp on a lifting joint is somewhere between about 30 and 85 deg/s at P=16, M=10 (3), depending on v_nl and pose, both unmeasured at speed. With uniform scaling (limiter (1) in `velocity_step`) a lower elbow or lift cap slows the whole task motion.
- **Smoothness / feel:** removes runaway on lifts but makes the arm slower, against Jaime's "slightly slow" verdict; D2.1 raised the caps for exactly that reason.
- **Safety:** lower lunge on a perception glitch.
- **Dataset:** fewer clamped frames; slower demos.
- **Cost:** constants only. Revisits D2.1. The right cap depends on direction and pose (lowering is not limited the same way), so a single number either wastes speed or still overruns.

### (c) Limit how far the integrated command may lead the measured position

- **What changes:** after each `velocity_step`, clip `theta_prev` to present +- L (L <= M), and set `qdot_prev` to the realised rate, the same pattern as the joint-limit clip (D1).
- **Evidence:** simulation (3): recorded = sent, lead <= L, reversal coast 1 to 2 deg instead of about 10, arrival unchanged vs today. PLAN.md's safeguard taxonomy calls `max_relative_target` a "backstop only" and leaned toward limiting inside the teleop "so recorded actions match executed motion"; today the backstop fires in normal use.
- **Smoothness:** expected smoother reversals and stops (no unwinding of a 20 deg lead). The clip is per joint, so on a lead-limited tick the joints stop moving in proportion, a path distortion like D1's clip (not uniform scaling); a uniform-scaling variant is possible. UNVERIFIED on hardware.
- **Safety:** better than today: the command can never sit more than L from the arm, also during a stall or collision.
- **Dataset:** recorded = sent on the teleop path when L is a little below M (the clamp reads Present_Position again a few ms later; at 60 deg/s the arm moves about 0.6 deg in 10 ms).
- **Cost and the record-path catch:** the teleop needs the measured position. `main.py` has it (it owns the follower and can call `get_observation()` or use `send_action`'s return; today it discards that return). In `lerobot-record` 0.5.1, `teleop.get_action()` takes no observation and `send_feedback` is only called for unitree_g1; the observation reaches only the processors (`teleop_action_processor((act, obs))`, built by `make_default_processors()` inside `record()`). So on the record path this needs a custom record entry point, a monkeypatched processor factory, or a lerobot change, and a processor alone clips the recorded action without resetting the teleop's integrator. Touches `bridge/` or `lerobot_teleoperator_markerless/` (agent-forbidden here; Jaime's call).

### (d) Velocity feedforward / lead compensation

- **What changes:** send goal = command + tau_hat x qdot (and optionally + estimated gravity sag).
- **Evidence:** in the model it removes most of the speed lag only when the clamp is not active (M=20 or P=32: lead 3 to 6 deg, arrival at the command's time). Under P=16, M=10 it barely helps (3). Needs tau per joint, which depends on v_nl (unknown, 2.4) and pose; gravity feedforward needs a gravity model of the arm.
- **Smoothness:** amplifies command noise by tau x d/dt; on the velocity law the command is already rate- and acceleration-limited, so this is moderate, but it is a second dynamic element to tune.
- **Safety:** goal deliberately ahead of the command; interacts with the clamp.
- **Dataset:** recorded (command) and sent (command + feedforward) differ by design; one must decide which to record.
- **Cost:** identification of tau per joint first (a logged step or ramp test), then code in the teleop. Highest cost of the list.

### (e) Record the sent (clipped) action, or clip so recorded == sent

- **What changes:** store `_sent_action` instead of `action_values`.
- **Evidence:** lerobot 0.5.1 `scripts/lerobot_record.py:456-463` computes `_sent_action` and records `action_values`, under a comment saying the sent action is saved and a TODO ("we should use a pipeline step to clip the action, so the sent action is the action that we input to the robot"). lerobot v0.3.3 recorded `sent_action` ([v0.3.3 record.py](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/record.py)); the current main still records `action_values` ([main lerobot_record.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_record.py), copy retrieved 2026-09-23). I did not find a filed issue for it in two searches (not proof that none exists).
- **Smoothness / safety:** no change at all on the arm. It fixes the dataset mismatch, not the lag, the runaway or the feel.
- **Dataset:** actions become what the servo was told; during clamped moves they read "present + 10", a saturated signal the policy then learns.
- **Cost:** a patched or wrapped record loop (lerobot is pinned to 0.5.1; patching site-packages is fragile), or an upstream issue or PR. "Clip inside the teleop so recorded == sent" is option (c).

### (f) Other credible options

- **f1. Raise `max_relative_target` (scalar or per joint).** The config accepts a per-motor dict (`config_so_follower.py:33-36`). Model: M=20 at P=16 behaves like no clamp in every case simulated. TusharBajaj07 reports 1.5 "far too tight" and 20 "works" (12 V arm). lerobot's default is None, so public leader-follower datasets were probably collected without a clamp (UNVERIFIED per dataset). Cost: a CLI and constant change. Safety: under the velocity law the command already cannot jump (per-tick step <= 8.4 deg at dt_max, D3.1), so the clamp mostly acts as a lead limit; under the position law it is the main guard against a jump (PLAN C1/C2a). It could differ per law in `main.py`.
- **f2. Supply voltage.** The arm runs at 5.2 to 5.3 V; the 7.4 V STS3215 is specified for 4 to 7.4 V (Core Electronics datasheet) and the SO-ARM100 BOM pairs it with a 5 V supply ("likely slightly less for a 5V power supply", [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)). A 6 V supply would raise v_nl and torque roughly in proportion (motor physics; magnitude UNVERIFIED), lifting every ceiling above. Hardware cost and a check of the bus board's rating.
- **f3. I_Coefficient > 0** to remove static sag. Feetech default 0, lerobot writes 0; no data here; windup and limit-cycle risk. Only after (a).
- **f4. Gravity feedforward offset** (goal += g(q)/k): removes the static sag (final position exact in the model) but not the ramp lag or the clamp ceiling.

## 5. Interaction with D2.1, D3.1, max_relative_target=10 and imitation learning

- **D2.1 (set C caps).** At P=16, M=10, lift and elbow caps of 120 to 127 deg/s sit above the clamp ceiling for lifting moves (about 30 to 85 deg/s in the model). Above that ceiling a higher cap adds lead, not speed. D2.1 was decided on operator speeds (leader-follower data), not on what this follower can track under the clamp.
- **D3.1 (dt_max 2.0, worst step 8.4 deg < 10).** That check bounds one tick's step of the command, but the clamp is against the present position, and the lead accumulates over many ticks. D3.1 keeps a single stalled tick from exceeding the clamp only when the arm has caught up; it does not bound the lead. The D3.1 rationale ("clips silently so the computed and executed actions differ") is the same concern as this finding, from the other side.
- **max_relative_target=10.** It was meant as a backstop (PLAN safeguard taxonomy). At P=16 it sets a duty ceiling of about 49 %, which on loaded joints is the speed ceiling. Raising P (a) or M (f1), or limiting the lead (c), all change how often it fires.
- **Imitation-learning data.** In leader-follower datasets the action (leader position) normally leads the follower's state by the servo's own lag, and policies learn that. The specific problems here are: (1) recorded actions differ from sent goals during clamped frames, by up to the excess lead (model 10 to 29 deg; observed lead 19 to 22 deg minus the 10 deg clamp, so about 9 to 12 deg); (2) the action-state gap is inflated by the runaway, so the same scene state maps to very different actions depending on how long the ramp ran; (3) replay or deployment with a different P or M produces different motion from the same actions; (4) any method that uses action minus state (delta actions, inverse-dynamics checks) sees errors the arm never executed. These are reasoning from the mechanism, not measured effects on a trained policy. How many frames are affected in a typical episode is unknown (no log).

## 6. Comparison table

| option | lag / lead | top speed on lifts | recorded == sent | reversal response | safety | cost | evidence quality |
|---|---|---|---|---|---|---|---|
| (a) P 24 to 32 on pitch joints | halves sag and tau | ceiling lifted | only if clamp stops firing | better | more transient current; shakiness risk untested in teleop | low in main.py, medium on record path; hardware check | measured (static, slow), model, community |
| (b) lower lift/elbow caps | less lead | lower (slower whole arm) | mostly | slightly better | lower lunge | constants; revisits D2.1 | model only for v_clamp |
| (c) lead limit L <= M | bounded at L | unchanged | yes (L a bit below M) | much better | better | main.py easy; record path needs a custom entry point or lerobot change; touches bridge/teleop | model |
| (d) velocity feedforward | small, if clamp inactive | unchanged under clamp | no, by design | better if unclamped | goal ahead of command | high (identify tau) | model |
| (e) record sent action | unchanged | unchanged | yes | unchanged | unchanged | wrapper/patch of lerobot or upstream | lerobot source |
| (f1) raise M (e.g. 20, per joint) | servo lag only (12 to 18 deg at 70 deg/s, P=16) | ceiling lifted | yes when not firing | better than today | weaker jump guard, mainly for the position law | trivial | model, community (12 V) |
| (f2) supply voltage | smaller | higher | n/a | better | hardware change | hardware | datasheet; magnitude UNVERIFIED |

## 7. Trade-offs and questions for Jaime

1. Which problem matters most to fix first: the feel (slow, lagging), the dataset (recorded vs sent), or both? (e) fixes only the dataset, (b) and (d) only the feel, (a), (c) and (f1) touch both.
2. Raise P on the pitch joints? If yes: 24 or 32, which joints (lift and elbow only, or wrist_flex too; wrist_roll and gripper stay at 16?), and where to write it on the record path (robot wrapper or plugin, patched lerobot)?
3. Is `max_relative_target` still a backstop for the velocity law, or a working limit? Keep 10, raise it (20, or a per-joint dict), or use different values per control law in `main.py`?
4. Lead limit (c): wanted? If yes, L relative to M (for example M - 1 deg), per-joint clip like D1 or uniform scaling, and is a custom record entry point acceptable so the record path gets the measured position?
5. Record path: record `_sent_action` (patch or wrapper), raise it upstream, or rely on (c) so the two cannot differ?
6. Does D2.1 stand once the clamp ceiling is known, or should the lift and elbow caps follow what the follower tracks (needs the measurement in question 9)?
7. D3.1's rationale assumes the arm has caught up. Reword it, or add a lead-based check?
8. Feedforward (d) is the most expensive and only pays off once the clamp no longer fires. Park it?
9. A logged hardware run would replace the model with data: `main.py` (or a copy under experiments/) logging per tick the integrated command, the sent action and Present_Position, at caps C, P=16 and P=32, M=10 and M=20. Run it before deciding? (Not built; agents do not touch main.py.)
10. Read back the registers this brief assumes (Goal_Velocity, Acceleration, Torque_Limit, Max_Torque_Limit, CW/CCW dead zones, Minimum_Startup_Force, firmware version) on all six servos? Read-only, no motion.
11. Supply voltage (f2): worth checking the bus board rating and trying 6 V, or out of scope?

## 8. Sources

lerobot 0.5.1 source in `.venv/Lib/site-packages/lerobot/`: `robots/so_follower/so_follower.py` (connect 88-104, configure 155-169, send_action 196-221), `robots/so_follower/config_so_follower.py` (33-36), `robots/utils.py` (83-118), `motors/feetech/feetech.py` (221-229), `motors/feetech/tables.py` (40-100), `scripts/lerobot_record.py` (365, 428-463, 500), `processor/factory.py` (28-63).

External: [Waveshare ST servo memory table](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation); [AIFITLAB STS memory table](https://wiki.aifitlab.com/feetech-servo-motor-docs/feetech-sts-servo-memory-table-analysis) (secondary); [Rhoban/bam actuator.py](https://github.com/Rhoban/bam/blob/main/bam/feetech/actuator.py) and [BAM docs](https://bam.readthedocs.io/en/stable/autoapi/bam/feetech/actuator/index.html), [BAM README](https://github.com/Rhoban/bam); [STS3215 datasheet, Core Electronics translation](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf); [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100); [lerobot issue #1333](https://github.com/huggingface/lerobot/issues/1333); [lerobot v0.3.3 record.py](https://github.com/huggingface/lerobot/blob/v0.3.3/src/lerobot/record.py); [lerobot main lerobot_record.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_record.py); [zecice/so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance); [TusharBajaj07/so101-lerobot-setup](https://github.com/TusharBajaj07/so101-lerobot-setup); [CTM steady-state error](https://www.ece.ualberta.ca/~tchen/ctm/extras/ess/ess.html).

Repo: `agent-tickets/decisions.md` (D2.1, D3.1, hardware facts), `agent-tickets/STATUS.md` (section 2, queue item 9), `PLAN.md` (safeguard taxonomy, limiter placement, C1/C2a), `docs/research/velocity-caps-evidence.md`, `experiments/rai_offset_compliance/SESSION-NOTES-2026-12-07.md`, `bridge/bridge.py::RobotArm.velocity_step`, `main.py`.

UNVERIFIED in this brief: the v_nl range; linearity of duty vs error beyond 11 deg; whether D acts on error or measured velocity; register values on Jaime's servos; that c6 was recorded with M=10; the voltage scaling magnitude; shakiness and heat at P=32 under teleop; the A/B lead mechanism (consistent with the model, no log).
