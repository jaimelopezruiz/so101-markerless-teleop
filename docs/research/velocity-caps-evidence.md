# T3 Velocity Caps: Hardware Ceilings and External Operator Evidence

Date: 2026-12-06. Decision support only (Ticket G7). Nothing here sets `VEL_MAX_DPS`; Section 5 lists candidate cap sets and Section 6 lists open questions for Jaime.

## 1. Hardware ceiling: STS3215 speed and torque by supply voltage

The SO-101 follower arm uses six Feetech STS3215 servos with a 1:345 metal (copper) gear reduction and a 12-bit magnetic encoder (4096 steps/rev, 0.088 deg/step). Two distinct motor windings exist under the STS3215 / ST3215 name (Waveshare ST3215 docs, SKU 33014 vs SKU 22414):

| Variant and supply voltage | Source | No-load speed (spec) | Output speed (deg/s) | Output speed (rad/s) | Stall torque | Rated torque |
|---|---|---|---|---|---|---|
| 7.4 V SKU (33014) at **7.4 V** | Waveshare, Mantech, Core Electronics datasheets | 0.192 s / 60 deg (52 RPM) | **312.0 deg/s** (312.5 from s/60 deg) | 5.45 rad/s | 19.5 kg.cm (1.91 N.m) | 5.0 kg.cm (0.49 N.m) |
| 7.4 V SKU (33014) at **6.0 V** | Core Electronics translated Feetech datasheet | 0.238 s / 60 deg (42 RPM) | **252.0 deg/s** (252.1 from s/60 deg) | 4.40 rad/s | 16.5 kg.cm (1.62 N.m) | 4.0 kg.cm (0.39 N.m) |
| 7.4 V SKU (33014) at **5.0 V** | **No datasheet row (UNVERIFIED)**; linear scaling from 6 V / 7.4 V specs | ~35 RPM (estimate: 5/6 x 42 = 35.0; 5/7.4 x 52 = 35.1) | **~210 deg/s** (estimate; slightly less after driver/brush drop) | ~3.67 rad/s | ~13.8 kg.cm (~1.35 N.m, estimate) | ~3.3 kg.cm (estimate) |
| 12 V SKU (22414) at **12.0 V** | Waveshare ST3215 docs | 0.222 s / 60 deg (45 RPM) | **270.0 deg/s** (270.3 from s/60 deg) | 4.71 rad/s | 30.0 kg.cm (2.94 N.m) | 10.0 kg.cm (0.98 N.m) |

Key physical notes:
- **Why 12 V is slower than 7.4 V:** The 12 V SKU (22414) uses a higher-torque, lower-Kv winding (`Kt = 11 kg.cm/A`, stall current 2.7 A) than the 7.4 V SKU (33014, `Kt = 7.8 kg.cm/A`, stall current 2.5 A) with the same 1:345 gearbox.
- **No-load vs loaded speed:** These figures are free-spinning no-load ceilings. Under rated load (roughly 1/3 to 1/5 of stall torque), a brushed DC servo runs roughly 20 to 33% slower than no-load, and the servo's onboard acceleration/PID settings (`P=16, D=32, Accel=254` in `lerobot`) further limit real slew rates. For reference, `mujoco_menagerie#368` identified a loaded/closed-loop slew ceiling of `2.871 rad/s` (`164.5 deg/s`) on a 12 V bench STS3215 under default `lerobot` registers.
- **Standard `lerobot` safety clamp:** `max_relative_target = 10.0` deg/tick at 30 Hz corresponds to `300 deg/s`, which sits near or above the no-load ceiling at 5 V, 6 V, and 12 V.

### Which variant the SO-101 follower normally ships with, and how to check yours

Per the official [TheRobotStudio/SO-ARM100 README](https://github.com/TheRobotStudio/SO-ARM100):
- The default SO-101 follower BOM lists **six 7.4 V STS3215 servos with 1/345 gearing (model code C001)** paired with a **5 V power supply** (the README notes: "The 7.4V has a stall torque of 16.5kg.cm at 6V (and likely slightly less for a 5V power supply)").
- Some kits and vendors ship the **12 V STS3215 30 kg.cm variant** paired with a **12 V power supply** instead (especially older SO-100 kits or upgraded follower kits).

Three quick ways Jaime can confirm which hardware is on his physical follower:
1. **Servo casing label:** Check the printed sticker on any follower servo for `7.4V` / `19.5kg.cm` / `C001` (Waveshare SKU 33014) versus `12V` / `30kg.cm` (Waveshare SKU 22414).
2. **Power supply brick label (and multimeter check):** Read the DC output label on the wall adapter feeding the follower bus board (`5V`, `6V`, `7.4V`, or `12V`).
3. **Firmware register read over the Feetech bus:** Read `Present_Voltage` (address `62` / `0x3E`, 1 byte, unit `0.1 V`): raw values around `50`, `60`, `74`, or `120` correspond to `5.0 V`, `6.0 V`, `7.4 V`, or `12.0 V`. You can also read `Max_Input_Voltage` (address `14` / `0x0E`, `0.1 V` units, configured near `80` on 7.4 V units vs `140` on 12 V units) and firmware version bytes at addresses `0-1` and `3-4` (Waveshare ST Servo Memory Map).

## 2. What other SO-100 / SO-101 operators do (Hugging Face Hub datasets)

To see how fast human operators move SO-100 and SO-101 arms during real leader-follower teleoperation, we downloaded **parquet and `meta/info.json` files only (no videos)** for four public Hugging Face LeRobotDatasets spanning both official `lerobot` datasets and community SO-101 pick-and-place/manipulation datasets, and ran the exact estimator logic from `experiments/c6_velocity_caps.py` via `experiments/velocity_caps_external/analyze_external_caps.py`.

### Data quality and unit checks (important)

Before computing speeds in `deg/s`, every candidate dataset was checked for two silent traps:
1. **Normalized `[-100, 100]` vs true degrees:** In `lerobot`, `MotorNormMode.DEGREES` produces quantization steps of `360 / 4096 = 0.08789 deg` (v2.x) or `360 / 4095 = 0.08791 deg` (v3.x) on every joint, whereas `MotorNormMode.RANGE_M100_100` rescales each joint to `[-100, +100]` percent of its calibrated range (giving a different step per joint). We inspected `lerobot/svla_so101_pickplace` (50 eps, 30 fps) and found its parquet columns use `RANGE_M100_100` (unique step sizes `0.0735, 0.0842, 0.0910, 0.0850, 0.0488`, meaning raw `wrist_roll` numbers are 1.8x smaller than true degrees!). It was therefore excluded from raw `deg/s` comparison.
2. **Duplicate frames / interleaved episodes:** We inspected `kmg0620/so101_bomb_pick_place_v1` and found 9,612 duplicate `(episode_index, frame_index)` rows across parquet files, which interleaves distinct episodes and produces fake >3000 deg/s spikes. It was excluded.

All four selected datasets below have **zero duplicate frames** and **verified true-degree encoder steps (`0.08789` or `0.08791 deg/step`)** on every joint:

| Dataset (HF repo ID) | Robot | FPS | Episodes | Frames | Hold ticks (%) | Median cmd gap |
|---|---|---|---|---|---|---|
| `JaimeLR/markerless_c6` (local baseline) | `so_follower` (SO-101) | 30 | 5 | 2,995 | 55.4% | 2 ticks (~15.0 Hz) |
| `lerobot/svla_so100_pickplace` | `so100` (leader-follower) | 30 | 50 | 19,631 | 18.3% | 1 tick (~30.0 Hz) |
| `lerobot/svla_so100_sorting` | `so100` (leader-follower) | 30 | 52 | 35,713 | 7.4% | 1 tick (~30.0 Hz) |
| `IlyaGusev/so101_pick_gum` | `so_follower` (SO-101) | 20 | 155 | 27,147 | 9.5% | 1 tick (~20.0 Hz) |
| `StrandsAgents/so101_arm1_fill_trim` | `so_follower` (SO-101) | 30 | 97 | 32,943 | 5.1% | 1 tick (~30.0 Hz) |

### Per-joint speed percentiles (deg/s, raw values without 1.2x margin, `change_to_change` estimator)

| Dataset | Pct | `shoulder_pan` | `shoulder_lift` | `elbow_flex` | `wrist_flex` | `wrist_roll` |
|---|---|---:|---:|---:|---:|---:|
| **`JaimeLR/markerless_c6`** | p50 | - | 15.9 | 7.4 | 11.7 | - |
| (markerless webcam) | p90 | - | 50.1 | 27.0 | 41.9 | - |
| | **p95** | **-** | **70.3** | **36.1** | **53.0** | **-** |
| | p99 | - | 102.1 | 62.4 | 88.7 | - |
| **`lerobot/svla_so100_pickplace`** | p50 | 5.3 | 10.5 | 5.3 | 7.9 | 5.3 |
| (official, careful demos) | p90 | 50.1 | 50.1 | 31.6 | 34.3 | 26.4 |
| | **p95** | **65.9** | **65.9** | **42.2** | **42.2** | **36.9** |
| | p99 | 100.2 | 108.1 | 68.6 | 58.0 | 58.0 |
| **`lerobot/svla_so100_sorting`** | p50 | 7.9 | 13.2 | 7.9 | 7.9 | 5.3 |
| (official, careful demos) | p90 | 44.8 | 47.5 | 31.6 | 29.0 | 23.7 |
| | **p95** | **58.0** | **60.6** | **42.2** | **36.9** | **29.0** |
| | p99 | 79.1 | 89.6 | 60.6 | 52.7 | 47.5 |
| **`IlyaGusev/so101_pick_gum`** | p50 | 5.3 | 14.1 | 5.3 | 3.5 | 1.8 |
| (community SO-101, fast) | p90 | 42.2 | 96.7 | 86.2 | 47.5 | 29.9 |
| | **p95** | **59.8** | **140.7** | **128.4** | **71.2** | **51.0** |
| | p99 | 89.7 | 207.5 | 244.4 | 131.9 | 100.2 |
| **`StrandsAgents/so101_arm1_fill_trim`** | p50 | 2.6 | 18.5 | 15.8 | 2.6 | 0.0 |
| (community SO-101, brisk) | p90 | 31.6 | 81.8 | 87.0 | 39.6 | 26.4 |
| | **p95** | **42.2** | **100.2** | **105.5** | **52.7** | **36.9** |
| | p99 | 60.7 | 137.1 | 142.4 | 87.0 | 71.2 |

Cross-check against `observed_state` p95 (what the physical follower servos actually achieved, deg/s):
- `c6`: `[-, 65.9, 34.3, 47.5, -]`
- `svla_so100_pickplace`: `[63.3, 60.6, 36.9, 36.9, 31.6]`
- `svla_so100_sorting`: `[55.4, 58.0, 39.6, 31.6, 29.0]`
- `so101_pick_gum`: `[52.7, 133.6, 116.0, 54.5, 42.2]` (p99 reaches `189.9` on lift and `221.5` on elbow)
- `so101_arm1_fill_trim`: `[39.6, 97.6, 102.9, 47.5, 31.6]`

Note that on all four leader-follower datasets, `observed_state` p95 closely tracks `change_to_change` p95 (within roughly 5 to 20%), confirming the physical STS3215 servos easily track `100 to 135 deg/s` on lift/elbow and up to `~220 deg/s` at p99.

## 3. Side-by-side comparison: c6 vs other operators vs hardware ceiling

See figure: `docs/media/tests/g7_velocity_caps_comparison.png`.

Per-joint findings:
1. **`shoulder_pan` (provisional V4 cap: `30.0 deg/s`, task budget `18.0 deg/s` after `12 deg/s` null reserve):**
   - `c6` has no data because the radial mapping holds pan fixed.
   - Across all four leader-follower datasets, pan p95 is **42.2 to 65.9 deg/s** (p99 **60.7 to 100.2 deg/s**).
   - **Verdict on the hunch:** The `30 deg/s` placeholder is clearly too low once pan is driven (1.4x to 2.2x below typical leader-follower p95, and its usable task speed after the 12 deg/s null cap is only 18 deg/s).
2. **`shoulder_lift` (provisional V4 cap: `84.3 deg/s`, task budget `72.3 deg/s`):**
   - `c6` p95 (`70.3 deg/s`) is actually slightly **higher** than the careful official `lerobot` `svla_so100` datasets (`60.6` and `65.9 deg/s`), so V4's `84.3 deg/s` cap does not throttle careful pick-and-place/sorting pace.
   - However, faster community SO-101 operators run at `100.2` to `140.7 deg/s` at p95 (`137.1` to `207.5 deg/s` at p99).
   - **Verdict on the hunch:** Adequate for careful demos; roughly 1.5x to 2x below brisk/fast SO-101 leader-follower pace.
3. **`elbow_flex` (provisional V4 cap: `43.4 deg/s`, task budget `31.4 deg/s`):**
   - This is the **tightest bottleneck** in the provisional V4 caps.
   - Even the careful official `svla_so100` datasets hit `42.2 deg/s` at p95 (right at V4's total cap, and well above the `31.4 deg/s` task budget after the null reserve!).
   - Faster SO-101 operators move `elbow_flex` at **105.5 to 128.4 deg/s** at p95 (`142.4 to 244.4 deg/s` at p99; observed servo p95 `102.9 to 116.0 deg/s`), which is **2.5x to 3.5x faster** than `c6` (`36.1 deg/s`).
   - Because `velocity_step` uses uniform box scaling, a tight cap on `elbow_flex` slows **every other joint** whenever an arm reach or fold needs rapid elbow motion.
4. **`wrist_flex` (provisional V4 cap: `63.6 deg/s`, task budget `51.6 deg/s`):**
   - `c6` p95 (`53.0 deg/s`) is actually **faster than or equal to** three of the four leader-follower datasets (`36.9, 42.2, 52.7 deg/s`) and only moderately below the fastest (`71.2 deg/s` commanded, `54.5 deg/s` observed).
   - **Verdict on the hunch:** `c6` was not unusually slow on `wrist_flex`.
5. **`wrist_roll` (provisional V4 cap: `30.0 deg/s`, task budget `18.0 deg/s`):**
   - `c6` has no data. Across all four external datasets, `wrist_roll` is the slowest joint (`p95 = 29.0 to 51.0 deg/s`, `p99 = 47.5 to 100.2 deg/s`).
   - **Verdict on the hunch:** `30 deg/s` sits at the bottom of real leader-follower p95, and after subtracting the 12 deg/s null cap leaves only `18 deg/s` for roll motion.
6. **Headroom to the hardware ceiling:**
   - Even the fastest community p95 (`140.7 deg/s` on lift, `128.4 deg/s` on elbow) is well below the hardware no-load ceilings (`~210 deg/s` estimated at 5 V, `252 deg/s` at 6 V, `270 deg/s` at 12 V, `312 deg/s` at 7.4 V). Only the 99th-percentile bursts of the fastest dataset (`244 deg/s` commanded, `222 deg/s` observed) approach the 5 V / 6 V ceiling.

## 4. Plain-language explanation of the three estimators (and why per-tick reads high on c6)

In `agent-reports/2026-12-06-t3-v3-v4.md` (and `experiments/c6_velocity_caps.py`), three main estimators measure speed from a recorded 30 fps dataset (plus `per_tick_moving`, a variant of `per_tick_all`):

1. **`per_tick_all` (plain per-tick finite difference):**
   - Looks at consecutive recorded frames `t` and `t+1` (1/30 s apart), takes `|action[t+1] - action[t]| * 30`.
   - On a leader-follower arm that updates nearly every tick (5 to 18% holds), this measures real commanded speed accurately (`per_tick_all` and `change_to_change` agree within ~5% on all four external datasets!).
   - **Why it reads high on `c6`:** In `c6`, the record loop runs at 30 Hz while the webcam/MediaPipe pipeline only delivers a new pose roughly every 2 ticks (~15 Hz, so 55.4% of ticks are exact holds). On tick 1, the command does not change (`0 deg/s`). On tick 2, the new camera frame arrives carrying **two ticks worth of hand motion** (`2/30 s` of movement), and the command jumps in a single `1/30 s` tick. Dividing 2 ticks of displacement by 1 tick of time **doubles the apparent speed** (~2x inflation on moving ticks). `per_tick_moving` drops the zero-hold ticks and keeps only the doubled jumps, so it reads highest of all (`152.3 deg/s` on lift vs `84.3 deg/s` for `change_to_change` at p95 x 1.2). Even `per_tick_all` (which keeps the zeros) still has an inflated upper tail (`p95 = 82.6` vs `70.3`, `p99 = 172.5` vs `102.1` on lift) because those doubled steps sit in the top 10% of ticks.
2. **`change_to_change` (displacement between actual updates divided by elapsed time between updates):**
   - Finds the ticks where the commanded action actually changed (ignoring intermediate held copies) and divides the angle change by the true elapsed time `k / fps` since the previous update.
   - On `c6`, if the command held for 1 tick and jumped on tick 2 (`k = 2`), it divides by `2/30 s` instead of `1/30 s`, undoing the 2x hold-and-step artifact and recovering the operator's true commanded speed.
   - On leader-follower datasets where commands change almost every tick (`k = 1`), it reduces to the same thing as `per_tick_moving` / `per_tick_all`.
3. **`observed_state` (finite difference of `observation.state`):**
   - Differentiates the actual encoder angles reported back by the follower servos (`|state[t+1] - state[t]| * fps`).
   - Because the servos physically move continuously between stair-stepped commands (and their own internal PD + inertia low-pass-filters the steps), `observed_state` has no stair-step doubling. It measures what the physical arm actually did, slightly smoothed by servo lag. On `c6`, `observed_state` p95 (`65.9, 34.3, 47.5 deg/s`) agrees within ~10% of `change_to_change` p95 (`70.3, 36.1, 53.0 deg/s`).

## 5. Candidate cap sets (for Jaime to choose from; none applied)

Remember that in `RobotArm.velocity_step`, `VEL_NULL_CAP_DPS = 12 deg/s` is reserved out of every joint's cap, so the maximum speed available to the **task** term on joint `i` is `v_max[i] - 12 deg/s`. All values below are in `deg/s`:

| Candidate set | `shoulder_pan` | `shoulder_lift` | `elbow_flex` | `wrist_flex` | `wrist_roll` | Reasoning / provenance |
|---|---:|---:|---:|---:|---:|---|
| **A. Current V4 provisional (`c6` c2c p95 x 1.2 + 30 placeholder)** | 30.0 | 84.3 | 43.4 | 63.6 | 30.0 | Directly from `c6` `change_to_change` p95 x 1.2; conservative; leaves only 18 deg/s task budget on pan/roll and 31.4 deg/s on elbow. |
| **B. Careful leader-follower (`svla_so100` max p95 x 1.2)** | 79.1 | 79.1 | 50.6 | 50.6 | 44.3 | Matches careful official `lerobot` pick-and-place/sorting demos (`max` of the two `svla_so100` datasets x 1.2). Still fairly slow on elbow (50.6) and slightly lower than `c6` on wrist_flex. |
| **C. Balanced SO-101 (`max(c6, svla, brisk arm1)` p95 x 1.2)** | 79.1 | 120.2 | 126.6 | 63.6 | 44.3 | Covers `c6`, both official `svla_so100` datasets, and brisk SO-101 (`StrandsAgents`) at p95 x 1.2. Removes the elbow bottleneck (~3x higher than V4) while staying at ~40-60% of a 5 V / 6 V ceiling. |
| **D. Fast SO-101 operator (`max` across all 4 external p95 x 1.2)** | 79.1 | 168.8 | 154.1 | 85.4 | 61.2 | Covers the fastest community dataset (`so101_pick_gum`) at p95 x 1.2. Approaches ~70-80% of a 5 V no-load estimate on lift/elbow, still well inside 6 V / 7.4 V / 12 V no-load limits (and matches `mujoco_menagerie#368`'s 164.5 deg/s 12 V slew ceiling). |
| **E. Hardware-fraction cap (~50% of 5 V est. / ~40% of 6-12 V ceiling, uniform)** | 105.0 | 105.0 | 105.0 | 105.0 | 105.0 | Simple hardware-referenced cap (half the ~210 deg/s 5 V estimate, or ~40% of 252-270 deg/s); avoids tying caps to any single dataset, though allows wrist_roll to move faster than typical operators (~51 deg/s p95). |

Note on `VEL_ACCEL_RAMP_S`: in V4, `a_max = v_max / ramp`. Raising `v_max` (for instance from 43 to 127 deg/s on `elbow_flex`) proportionally raises `a_max` unless `VEL_ACCEL_RAMP_S` is also reviewed.

## 6. Open questions for Jaime

1. **What STS3215 variant and supply voltage are on your physical SO-101 follower?** (Check the servo label, wall brick, or read `Present_Voltage` addr 62.) This pins down whether your real no-load ceiling is ~210 deg/s (5 V), 252 deg/s (6 V), 270 deg/s (12 V), or 312 deg/s (7.4 V).
2. **Which candidate cap philosophy fits how you want teleop to feel?** Conservative/careful (A or B, prioritizing safety and smooth slow demos), balanced brisk SO-101 (C, opening up `elbow_flex` and `shoulder_pan` while keeping clear hardware margin), fast operator (D, near loaded servo slew limits), or a uniform hardware-fraction cap (E)?
3. **Should `shoulder_pan` and `wrist_roll` caps be set now from leader-follower data (~60 to 80 deg/s for pan, ~45 to 60 deg/s for roll), or kept low while the whole-arm mapping holds them fixed and raised only when the hand-tracking mapping drives them?**
4. **If `v_max` is raised (especially on `elbow_flex`), do you want to keep `VEL_ACCEL_RAMP_S = 0.12 s` (snappier starts/stops) or lengthen it to keep peak joint acceleration similar?**
5. **Do you want `per_tick` vs `change_to_change` settled explicitly as `change_to_change` (or `observed_state`) for future cap scripts?** On `c6`, `change_to_change` and `observed_state` agree within ~10% and avoid the 2x camera-cadence inflation; on 30 Hz leader-follower data all three estimators nearly coincide.

## 7. Sources

- Waveshare ST3215 Servo specifications (12 V SKU 22414 and 7.4 V SKU 33014): https://docs.waveshare.com/ST3215_Servo
- Waveshare ST Servo Memory Map (voltage, model, firmware registers): https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
- Feetech STS3215 datasheet translation (6 V and 7.4 V specs): https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf
- Mantech STS3215 datasheet: https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf
- TheRobotStudio SO-ARM100 BOM and power supply notes: https://github.com/TheRobotStudio/SO-ARM100
- MuJoCo Menagerie #368 (12 V STS3215 closed-loop slew rate): https://github.com/google-deepmind/mujoco_menagerie/issues/368
- Public HF datasets analysed (parquet + `meta/info.json` only): `lerobot/svla_so100_pickplace`, `lerobot/svla_so100_sorting`, `IlyaGusev/so101_pick_gum`, `StrandsAgents/so101_arm1_fill_trim`.
- Local repo files read: `agent-reports/2026-12-06-t3-v3-v4.md`, `experiments/c6_velocity_caps.py`, `docs/media/tests/markerless_c6_velocity_caps.json`, `bridge/bridge.py`, `.venv/Lib/site-packages/lerobot/motors/motors_bus.py`.
