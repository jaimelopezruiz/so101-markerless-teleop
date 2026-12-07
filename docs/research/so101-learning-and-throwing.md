# SO-101: imitation learning, sim-to-real RL, and throwing

Research date: 2026-12-06. Prepared as decision support for Jaime. Everything marked "(unverified)" or "(my estimate)" was not confirmed in a primary source. Several pages were read through a fetch tool that returns summaries, so numbers should be spot-checked against the linked papers before they go into a write-up.

## 1. Summary

- Imitation learning (IL) on the SO-101 is well trodden. ACT with about 50 demos and two cameras (wrist + fixed scene) is the standard first policy. One 2026 study on an SO-101 found ACT going from 1/40 successes at 12 demos to 37/40 at 100 demos on ball-into-basket, so plan on 50 to 100 demos, not 10.
- lerobot 0.5.1 (your version) covers record, train, eval and DAgger-style correction well. v0.6.0 (July 2026) adds a `lerobot-rollout` CLI and more policies, so an upgrade is optional, not needed.
- Sim-to-real RL on SO-100/101 exists as tooling (Isaac Lab, MuJoCo Menagerie models, NVIDIA course), but I found no published, measured RL sim-to-real result on an SO-100/101 for a dynamic task. Treat plan B as research, not reproduction. Position-servo actuator modelling is the main unknown.
- Throwing: TossingBot (Zeng et al., RSS 2019 / IEEE T-RO 2020) used a UR5 and a ballistic model plus a learned residual; the residual idea fits your research thread. The STS3215 is slow (52 RPM / 5.4 rad/s no-load at 7.4 V, 45 RPM / 4.7 rad/s at 12 V, and 42 RPM / 4.4 rad/s at 6 V, lower still at 5 V), so a light ball lob of roughly 0.3 to 0.8 m is plausible (my estimate, tighter on a 5 V or 6 V supply), and a TossingBot-style throw beyond arm reach is not.
- Suggested path (options only): box pushing by ACT first, then a tossing or sliding stepping stone, then sim RL only if a clean actuator identification works.

## 2. Imitation learning on SO-100/SO-101

### 2.1 What people get working

- Official lerobot recipe: at least 50 episodes (10 per object location), default episode 60 s, two OpenCV cameras (`wrist` and `top`) at 640x480, 30 fps, `lerobot-train --policy.type=act`, "several hours", default 100k steps. Start with one task, keep cameras fixed, add variation gradually. Source: https://huggingface.co/docs/lerobot/il_robots
- SmolVLA paper: real SO-100 tasks used 50 demos each (10 per each of 5 start positions). Scores (partial credit): ACT single-task 70 pick-place, 50 stacking, 25 sorting; SmolVLA 75/90/70; pi0 100/40/45. SO-101 Pick-Place-Lego: ACT 70 in-distribution and 40 out-of-distribution; SmolVLA 90 and 50. Model is 0.45B parameters, claimed trainable on a single GPU and deployable on consumer GPUs. Source: https://arxiv.org/html/2506.01844v1
- Best scaling evidence on an SO-101: "From 12 to 200 Demonstrations" (arXiv 2610.37170). Ball into basket, 30 s limit, 10 fixed placements, front plus wrist USB cameras. Successes out of 40 at 12/25/50/100/200 demos: ACT 1, 11, 18, 37, 35; pi0.5 expert-only 16, 28, 27, 30, 29; SmolVLA 2, 4, 21, 14, 15; Diffusion Policy (trimmed) 0/20, 6/20, 25/50, 6/30, 12/30. Training time per run: ACT about 4.6 h on an A10G, Diffusion Policy about 13.4 h on an A10G, SmolVLA about 2.7 h and pi0.5 about 10.6 h on A100. Evaluation ran on an RTX 5070 Ti. Source: https://arxiv.org/pdf/2610.37170
- Practitioner write-up: Trelis ACT on SO-101, two cameras (wrist and front), 50+ examples recommended, 3,000 frames and 7,500 steps as an example, poor generalisation to new cube positions unless the data covers them, sensitivity to lighting and camera moves. Source: https://trelis.substack.com/p/train-an-act-policy-for-an-so-101
- Many community ACT/SmolVLA checkpoints exist on the Hub (search "so101 act"), for example https://huggingface.co/torrrir/act_so101_pick_place. These show it is routine, but model cards rarely give rigorous success rates.

### 2.2 Failure modes reported

From arXiv 2610.37170 (SO-101):
- Never starting (arm stays still): SmolVLA 94/200 episodes, untrimmed Diffusion Policy 106/110. Trimming the idle lead-in of demos removed most Diffusion Policy cases (15/150 after trimming). Lesson: trim dead time at the start of each recorded episode.
- Location failures (gripper closes with nothing between jaws), dominant for ACT at 12 demos.
- Grip failures (object lost in transit), the main pi0.5 problem.
- Collisions with object, basket, table, camera.
From lerobot docs: wrong timestamps if the control loop runs below target Hz make recorded motion look faster than reality; check the cadence report.
From Trelis: ensembling smooths but can reduce accuracy; lighting and camera position changes hurt.

### 2.3 Compute

- ACT: hours on a single mid-range GPU (about 4.6 h on an A10G in the 2026 study). Diffusion Policy is about 3x slower in the same study. A consumer card (your own, unspecified) should be adequate for ACT; check VRAM for pi0/pi0.5 (unverified for your GPU).
- Colab and HF Jobs (`--job.target=a10g-small`) are supported options in the lerobot docs.

### 2.4 Pushing versus grasping

- I found no controlled study on SO-100/101 comparing pushing with grasping. Evidence for pushing IL comes from Push-T in the Diffusion Policy paper (12 tasks across 4 benchmarks, 46.9 percent average improvement over prior methods): https://arxiv.org/abs/2303.04137. The abstract page I read did not give demo counts. lerobot ships a pusht Diffusion Policy example (I did not verify its current state in 0.5.1).
- Reasoning (my inference, not sourced): pushing avoids the grip-loss and "closes on nothing" failure modes, but it is contact-rich and multimodal (push left or right of the box), which is why Diffusion Policy is usually cited for it. ACT's chunking handles it for single consistent strategies. Pushing success depends on the box's friction and the servo's compliance when in contact.
- Practical relevance to you: your pusher demos are already webcam-driven and the box is ArUco-tracked, so the LeRobotDataset can carry the same state signal as a check or as an extra observation. Whether to include it as policy input is your call (see decisions).

### 2.5 What lerobot 0.5.x and 0.6 provide

- 0.5.1: ACT, Diffusion Policy, SmolVLA, pi0 family, record/train/eval, HIL-SERL for real-robot RL (SO-100/101 used as examples; needs a URDF for kinematics; SO-101 leader recommended for smoother takeover). Source: https://huggingface.co/docs/lerobot/hilserl . I did not verify the exact policy list shipped in 0.5.1; check `lerobot/policies` in your install.
- 0.6.0 (7 July 2026): `lerobot-rollout` with `dagger` strategy, FSDP, HF Jobs, depth recording on SO-100/101, new VLAs and world-model policies, async vectorised eval. To stay on N1.5 GR00T pin 0.5.1. Source: https://huggingface.co/blog/lerobot-release-v060

## 3. Sim-to-real RL on low-cost arms

### 3.1 Models and tooling

| Resource | What it is | Note |
|---|---|---|
| MuJoCo Menagerie | Folders `robotstudio_so101` (SO-101) and `trs_so_arm100` (SO-ARM100 v1.3), Apache-2.0 | Folder listing only; listed DoF counts inconsistent for the SO-100 entry. https://github.com/google-deepmind/mujoco_menagerie |
| isaac_so_arm101 | Isaac Lab reach tasks, RSL-RL | Sim2Real marked "work in progress", no transfer claims. https://github.com/MuammerBay/isaac_so_arm101 |
| NVIDIA SO-101 sim-to-real course | Vial pick-and-place with GR00T, domain randomisation, "actuator gap estimation" (SAGE + GapONet) | Course outline only; no results on the page. https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/ |
| SO-101 Bench (arXiv 2610.36420) | Isaac Lab digital twin, 4 tasks incl. "move an object until it hits a boundary" | Sim policy ranking matched real (Spearman 1.0 on 5 policies) but sim overstated success by 9 to 31 points. Wide intervals, one real setup. https://arxiv.org/pdf/2610.36420 |
| haller_ws notes | MuJoCo SO-101 using `trs_so_arm100` MJCF | Useful practical note: real TPU pads needed friction 2.0 versus 1.0 in the model. https://oscardvs.github.io/haller_ws/docs/sim/mujoco/ |

Your own "Where, Not How" MuJoCo SO-101 model is probably the quickest base.

### 3.2 What breaks in transfer (SO-101 evidence)

From an NVIDIA forum thread on SO-101 sim2real (https://forums.developer.nvidia.com/t/physical-modelling-of-sim2real-so101-arm-project/371627): calibration differences between nominally identical kits, camera placement and field of view, robot and mat colour, narrow object-position range in sim, and strong sensitivity to light. The thread did not cover actuator parameters.
From the haller_ws notes: contact friction mismatch.
Actuator gap: no peer-reviewed paper identifies the STS3215 in sim, but two independent 12 V STS3215 MuJoCo hardware identifications validated across 12 real SO-101 arms exist in `google-deepmind/mujoco_menagerie#368` (damping 1.5616, frictionloss 0.1905, armature 0.02392, kp 21.61, slew limit 2.871, forcerange +/-7.152; and an independent 50 Hz step-response fit kp 18.33, kd 1.34, frictionloss 0.20, armature 0.0211; cutting arm 1 moving tip RMS error from 25.1 to 9.0 mm). No 7.4 V / 5 V hardware identification was found. The NVIDIA course lists actuator gap estimation as a strategy.

### 3.3 Actuator modelling options (general method, not SO-101-specific results)

- PD matching: set sim position actuators with kp, damping and force limit fitted to logged step responses from the real servo. The STS3215 runs its own internal position loop (lerobot exposes P/I/D coefficients and acceleration registers; exact register behaviour not verified here), so the sim has to mimic the closed-loop response, not raw torque.
- Actuator net: a learned model of command history to torque or position, introduced for ANYmal (https://arxiv.org/abs/1901.08652). For a servo with unknown internal controller, the analogue is a model of commanded position history to measured position; this needs real excitation data (my inference).
- Domain randomisation of kp, delay, friction, mass. A 2026 humanoid paper warns that excessive randomisation yields conservative policies and that sim2real tuning can hurt learning: https://arxiv.org/pdf/2606.02636 (humanoid, so relevance to a small arm is indirect).
- Latency: you already log 30 fps recording; a control-loop delay of tens of ms matters for throws (see section 4).

## 4. Throwing

### 4.1 Prior work

- TossingBot (Andy Zeng, Shuran Song, Johnny Lee, Alberto Rodriguez, and Thomas Funkhouser; Princeton University, Google, Columbia University, MIT; RSS 2019 / IEEE Transactions on Robotics 2020; arXiv 1903.11239): UR5 plus RG2 gripper; ballistic release speed (45 degree launch) plus learned per-grasp residual; two RealSense D415 cameras (one side-mounted overlooking the picking bin, one overhead above landing boxes detecting landings by image differencing); trained on real robot with about 15,000 steps reported; 84.7 percent accuracy on seen objects (82.3 percent unseen), physics-only 61.3 percent in real (58.5 percent unseen); about 608 grasps per hour. Authors list limits: rigid objects, no aerodynamics in sim, visual-only sensing. Sources: https://arxiv.org/abs/1903.11239 and https://arxiv.org/pdf/1903.11239
- Whole-body throwing with legged manipulators (arXiv 2410.05681): PPO in Isaac Lab, reward from projectile equations at release, 50 Hz joint-position commands, simulated 100 ms hand-opening delay, mocap for landing in real, real humanoid error about 80 cm at 4 m over 5 trials. Shows RL throwing with a position-command interface works but is imprecise. https://arxiv.org/html/2410.05681v2
- Target-directed throwing on AILA (Wirkus, de Gea Fernandez, Kassahun; DFKI, ERLARS 2012): simplified physics model plus a small network trained on 17 target points (each target thrown several times to locate where to place the bin) reduced training-set fit RMS error from 0.388 m to 0.088 m (Sec 7.3; authors warn more RPROP iterations overfit; this is training-set fit error, not held-out test error). The head camera blob detection and ground-plane projection detected the manually placed bin position (Sec 7.2), not individual ball landings. In held-out real evaluation across 5 bin positions (28 cm bin diameter, 51 throws total: 7/11, 6/10, 1/10, 4/10, 6/10), average success was 0.46, with 0.08 m robot repeatability standard deviation. https://www.dfki.de/fileadmin/user_upload/import/6406_120823_Realizing_Target-Directed_Throwing_With_a_Real_Robot_Using_Machine_Learning_Techniques_ERLARS_Wirkus.pdf
- Dynamic Throwing with Robotic Material Handling Machines (arXiv 2405.19001): found in search, not read. Large machines, low relevance.

### 4.2 STS3215 limits

Datasheet-derived figures (Waveshare docs, Mantech datasheet, Core Electronics datasheet):
- Stall torque 19.5 kg.cm at 7.4 V (16.5 kg.cm at 6 V, lower at 5 V); 30 kg.cm at 12 V.
- No-load speed 0.192 s per 60 degrees (52 RPM) at 7.4 V (42 RPM / 0.238 s per 60 degrees at 6 V), versus 0.222 s per 60 degrees (45 RPM) at 12 V. This is not an inconsistency: the 12 V SKU (22414) and 7.4 V SKU (33014) use different motor windings (Kt 11 vs 7.8 kg.cm/A, stall current 2.7 A vs 2.5 A, same 1:345 gearing), so the 12 V motor legitimately runs slower with higher torque. Note also that standard SO-101 7.4 V kits often ship with a 5 V power supply (slower still than 42 RPM), and the Mantech PDF p. 1 mislabels 52 RPM as "Stall Speed" instead of no-load speed.
- Resolution 4096 steps per rev (0.088 degrees), magnetic encoder, gear ratio 1:345, metal (copper) gears in a plastic shell for both 7.4 V and 12 V variants. Sources: https://docs.waveshare.com/ST3215_Servo , https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf , and https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf

My estimate from those numbers: 52 RPM at 7.4 V is about 5.4 rad/s (42 RPM at 6 V is 4.4 rad/s; 45 RPM at 12 V is 4.7 rad/s; lower still at 5 V). Single-joint tip speed at 0.3 to 0.4 m reach is roughly 1.6 to 2.2 m/s no-load at 7.4 V, perhaps 2 to 3 m/s with two joints combined, and less under load, at 5 V or 6 V supply, and with the servo's acceleration limits. A 45 degree launch at 2 to 3 m/s gives a range v^2/g of about 0.4 to 0.9 m. These are upper bounds at 7.4 V; reality (especially on a 5 V or 6 V supply) will be lower. Gripper release timing adds jitter (the gripper is itself a servo with open time of order 100 ms or more, see the 100 ms delay modelled in 2410.05681).

### 4.3 Feasibility assessment (frank)

- TossingBot-scale (throw to boxes beyond reach, arbitrary objects): not feasible with the STS3215 arm.
- Lob of a light ball (ping-pong, foam) into a bin 0.3 to 0.7 m away, generalising across two or three bin positions: plausible but marginal. Expect centimetre-level scatter dominated by release timing and servo response, not by the policy.
- Open-loop physics plus a small learned residual (DFKI/TossingBot style) fits the hardware better than end-to-end sim RL, though budget more than 17 individual throws (DFKI trained on 17 multi-throw target points plus 51 eval throws, and its 0.088 m figure was training-set fit RMS) and build direct ball-landing measurement rather than bin-only detection.
- Safety and measurement: use a soft, light projectile; shield or clear the area; keep leader-arm kill-switch (torque disable) reachable; both 7.4 V and 12 V STS3215 variants have metal (copper) gears in a plastic shell (Waveshare, Mantech, Core Electronics datasheets), and fast stops or stalls still stress and can strip them. Landing can be measured with a fixed overhead webcam and a bin marked with ArUco (you already track ArUco), or frame differencing as in TossingBot.

### 4.4 Stepping stones

1. Push-to-target (box pushing to a goal): continuous with "Where, Not How".
2. Slide a puck or box so it stops at a target (release at speed, friction determines stopping distance). A direct "throw analogue" with a physics model (Coulomb friction) plus a learned residual, measured by your existing ArUco tracking.
3. Lob a ping-pong ball a short distance into a cup, open-loop with calibrated release.
4. Only then, sim-trained policy with actuator identification.

## 5. Options tables

### 5.1 IL policy choice for plan A

| Option | Pros | Cons | Effort (my estimate) |
|---|---|---|---|
| ACT | Best documented on SO-101; 37/40 at 100 demos; trains in hours | Weak out-of-distribution; needs coverage of positions | 1 to 2 weekends incl. 50 to 100 demos |
| Diffusion Policy | Suited to multimodal pushing | Slowest to train; "never start" failure unless idle lead-in trimmed | +1 weekend |
| SmolVLA | Good SO-100 results with 50 demos; language | Unstable across demo counts in the 2026 study | 1 weekend |
| pi0/pi0.5 | Strong at few demos (16/40 at 12) | Heavier compute; grip failures | Compute dependent |

### 5.2 Plan B variants

| Option | Real-robot risk | Sim effort | Fit to your thread |
|---|---|---|---|
| Residual on physics lob, real data only | Low to moderate | Low | High (TossingBot/DFKI style) |
| Sim PPO throw, zero-shot | High (actuator gap) | High | Medium |
| Sliding to target with friction model plus residual | Low | Low | High |
| Residual PPO pushing on real arm (HIL-SERL) | Moderate | Moderate | High, continues earlier work |

## 6. Suggested sequencing (options)

| Stage | Content | Rough effort (my estimate) |
|---|---|---|
| 0 | Calibrate, fix cameras, check loop rate and idle-trim of demos | 0.5 to 1 day |
| 1 | Plan A: ACT pick-and-place or box push, 50 then 100 demos, evaluate over at least 20 trials per variant | 1 to 2 weeks part-time |
| 2 | Servo identification: step and chirp responses, fit sim PD, measure delay and release time | 3 to 5 days |
| 3 | Stepping stone: slide-to-target or short lob with physics model plus learned residual | 1 to 2 weeks |
| 4 | Sim RL throw (plan B proper), evaluate sim-to-real gap | 3 to 6 weeks, uncertain |

## 7. Decisions for Jaime (labelled suggestions)

1. Suggestion: start plan A with ACT at 50 demos, then repeat at 100, and report success against demo count (mirrors arXiv 2610.37170).
2. Suggestion: pick box pushing for plan A only if you want continuity with "Where, Not How"; pick pick-and-place if you want the best-documented baseline. A short pushing run first is cheap either way.
3. Suggestion: trim idle lead-in from every demo and keep cameras (wrist plus fixed) and lighting fixed.
4. Suggestion: decide whether the ArUco-tracked box pose is a policy input or only an evaluation signal.
5. Suggestion: stay on lerobot 0.5.1 unless you need `lerobot-rollout` DAgger from 0.6.
6. Suggestion (revised after G1): before any sim RL, run a servo identification (step response, delay, release time) and decide go or no-go on plan B from that; if your follower runs 12 V STS3215 servos, `mujoco_menagerie#368` provides two hardware-validated 12 V starting parameter sets.
7. Suggestion (revised after G1): scope plan B down to a light-ball lob or slide-to-target of under 0.7 m with a physics model plus learned residual, not TossingBot scale; budget more than 17 individual throws and direct ball-landing sensing (DFKI's 0.088 m was training-set fit RMS on 17 multi-throw points with bin-only camera tracking, and held-out bin success was 0.46 with 0.08 m repeatability scatter).
8. Suggestion (revised after G1): confirm your STS3215 variant (7.4 V SKU 33014 vs 12 V SKU 22414) and actual supply voltage (5 V, 6 V, 7.4 V, or 12 V), and check real speed from your own logs. The 52 RPM (7.4 V) vs 45 RPM (12 V) datasheet specs are two different windings rather than a contradiction, and a 5 V or 6 V supply lowers the 7.4 V servo speed below 52 RPM (42 RPM at 6 V).
9. Suggestion: fix safety rules (soft projectile, clear zone, torque-off hotkey) before any fast motion.

## 8. Sources

- LeRobot imitation-learning docs: https://huggingface.co/docs/lerobot/il_robots
- LeRobot HIL-SERL docs: https://huggingface.co/docs/lerobot/hilserl
- LeRobot v0.6.0 blog: https://huggingface.co/blog/lerobot-release-v060
- SmolVLA paper: https://arxiv.org/html/2506.01844v1
- From 12 to 200 Demonstrations (ACT, DP, SmolVLA, pi0.5 on SO-101): https://arxiv.org/pdf/2610.37170
- Trelis ACT SO-101: https://trelis.substack.com/p/train-an-act-policy-for-an-so-101
- Diffusion Policy: https://arxiv.org/abs/2303.04137
- SO-101 Bench: https://arxiv.org/pdf/2610.36420
- MuJoCo Menagerie: https://github.com/google-deepmind/mujoco_menagerie and 12 V STS3215 hardware sysid issue: https://github.com/google-deepmind/mujoco_menagerie/issues/368
- isaac_so_arm101: https://github.com/MuammerBay/isaac_so_arm101
- NVIDIA SO-101 sim-to-real course: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/
- NVIDIA SO-101 keyboard typing: https://docs.nvidia.com/isaaclab/resources/sim-2-real-deployment-of-policies-trained-in-isaac-lab/so-101-keyboard-typing-with-isaac-lab
- NVIDIA forum SO101 sim2real: https://forums.developer.nvidia.com/t/physical-modelling-of-sim2real-so101-arm-project/371627
- haller_ws SO-101 MuJoCo notes: https://oscardvs.github.io/haller_ws/docs/sim/mujoco/
- Too Much of a Good Thing (sim2real, humanoid): https://arxiv.org/pdf/2606.02636
- Learning agile and dynamic motor skills (actuator net): https://arxiv.org/abs/1901.08652
- TossingBot (Zeng, Song, Lee, Rodriguez, Funkhouser; RSS 2019 / IEEE T-RO 2020): https://arxiv.org/abs/1903.11239 , https://arxiv.org/pdf/1903.11239
- Whole-body dynamic throwing with legged manipulators: https://arxiv.org/html/2410.05681v2
- DFKI target-directed throwing: https://www.dfki.de/fileadmin/user_upload/import/6406_120823_Realizing_Target-Directed_Throwing_With_a_Real_Robot_Using_Machine_Learning_Techniques_ERLARS_Wirkus.pdf
- Dynamic Throwing with Robotic Material Handling Machines (not read): https://arxiv.org/html/2405.19001v3
- STS3215 specs: https://docs.waveshare.com/ST3215_Servo , https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf , https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf

Gaps: no source found for IL pushing on SO-101, 7.4 V / 5 V STS3215 actuator identification (12 V community fits exist in `mujoco_menagerie#368`), or measured RL sim-to-real on SO-100/101; STS3215 acceleration and release timing not checked in the official Feetech datasheet.

## Changes after audit (G1, 2026-12-06)

- Added `google-deepmind/mujoco_menagerie#368` 12 V STS3215 hardware sysid fits (Sec 3.2, Decisions #6, Sources, Gaps).
- Added full TossingBot attribution (Zeng, Song, Lee, Rodriguez, Funkhouser; Princeton/Google/Columbia/MIT; RSS 2019 / IEEE T-RO 2020) and noted two RealSense D415 cameras plus unseen accuracy (Sec 1, 4.1, Sources).
- Corrected DFKI AILA throwing description (Sec 4.1, 4.3, Decisions #7): `0.388 m -> 0.088 m` is training-set fit RMS on 17 multi-throw target points, head camera tracked the manually placed bin rather than ball landings, and held-out evaluation was 51 throws across 5 bins (0.46 avg success, 0.08 m repeatability scatter).
- Corrected STS3215 speed/torque and gear claims (Sec 1, 4.2, 4.3, Decisions #8, Sources): 52 RPM @ 7.4 V vs 45 RPM @ 12 V reflects two different motor windings (SKU 33014 vs 22414), not an inconsistency; added 6 V (42 RPM / 16.5 kg.cm) and 5 V supply caveat; confirmed metal (copper) gears in both variants.
