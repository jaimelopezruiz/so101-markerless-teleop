# Hand-tracking teleoperation for the SO-101: state of the art and options

Written 2026-12-06. Decision support only. Nothing here is a design decision; Section 4 lists the open choices with a clearly labelled suggestion for each.

Conventions: "Verified" means I read it in the cited source during this research. "Unverified" means I could not confirm it. "My estimate" means my own arithmetic or inference, not a sourced number. Several pages were read through a fetch tool that returns a model-written digest rather than raw text, so exact numbers should be re-checked against the paper before you quote them.

## 1. Summary

MediaPipe Hand Landmarker gives accurate 2D image landmarks and a good hand-local 3D shape, but no absolute depth: its z is relative to the wrist and its world landmarks are metric but centred on the hand, so camera-frame position has to be recovered separately. The cheapest route with credible accuracy is apparent size (or PnP on the rigid palm points) using calibrated webcam intrinsics and a measured palm size; one RGB study reports median 3D position error under 1.75 cm below 75 cm when hand size is supplied, and an ICRA 2026 teleop paper recovers wrist depth with a 2D-3D fitting step at about 30 Hz on a laptop. MANO regressors (HaMeR, WiLoR, CS-ViT) give camera-frame translation but are GPU-bound, non-commercial licensed, and their best published wrist-translation error (about 3 cm on HO3D) is not clearly better than the size-based route. Almost every working hand-tracking arm teleop that I found uses relative (latched-reference, delta) mapping with an explicit engage control, and lerobot's own phone teleoperator is the closest template: hold-to-enable, latch reference on press, workspace clamp, step limit, IK. For gestures, published practice splits clutch (open/close hand, or pinch on a virtual handle) from gripper (pinch toggle or pinch distance); using pinch for both is the main conflict to avoid. Filtering is almost always EMA or One Euro. I found no direct evidence comparing hand-tracking demonstration data against leader-follower data for ACT or diffusion policy; the indirect evidence points to slower, noisier demos from gesture control and to idle segments (which a clutch creates) hurting diffusion policy unless trimmed.

## 2. Findings per question

### Q1. Absolute 3D hand position from a single RGB camera

#### 1.1 What MediaPipe Hand Landmarker outputs (verified)

Source: Google Hand Landmarker guide (the legacy MediaPipe Hands doc at `google-ai-edge/mediapipe/.../docs/solutions/hands.md` now returns HTTP 404, so legacy-doc-only details below could not be re-verified from that URL).

- `landmarks`: 21 points per hand. x and y are normalised to image width and height, in [0, 1]. z is "depth with the wrist as the origin"; the legacy doc (URL now 404, unverified) was cited for smaller z being closer to the camera and z using "roughly the same scale as x". No metric units are stated.
- `worldLandmarks`: 21 points "in real-world meters, with the origin at the hand's geometric center" (the legacy doc URL saying "approximate geometric center" now returns 404). So the hand shape is metric but its position in the camera frame is not given.
- `handedness`: label Left or Right with a score. The current Google Hand Landmarker guide states: "Left and Right handedness correspond to the subject's hands, not the viewer. Passing a horizontally mirrored image will invert these outputs." (Swapping labels on non-mirrored input applied only to the legacy `mp.solutions.hands` API, not the current MediaPipe Tasks Hand Landmarker API.)
- Options: `numHands`, `minHandDetectionConfidence`, `minHandPresenceConfidence`, `minTrackingConfidence` (default 0.5 each). In video and live-stream modes, a low presence score re-triggers palm detection.
- The MediaPipe Hands paper calls the output "2.5D". Depth is learned only from synthetic data, and landmark error is reported normalised by palm size (13.4% mean squared error combined, 16.1% real-world only). Per-frame times in the paper are for phones (Full model 16.1 ms on Pixel 3, 5.3 ms on iPhone 11); no CPU timing is given there. Chiche et al. (below) measured 23 ms per frame on CPU, while the OAT paper measured 10 to 19 ms on GPU (RTX A6000 10 ms, RTX 4060 16 ms, GTX 1650 18 ms, RTX 3080 19 ms; not CPU).
- Practical consequence (my inference from the above): z and world landmarks cannot be used as camera-frame depth. Use 2D landmarks plus intrinsics plus a size or model constraint, and use world landmarks only for hand-local geometry (finger angles, palm normal, pinch distance in metres).

#### 1.2 Methods to get camera-frame hand position

A. Apparent hand size (pinhole model).
- Idea: Z = f * L_real / l_pixels, using a known real length (for example index MCP to pinky MCP, or wrist to middle MCP) and calibrated focal length f.
- Evidence (verified, Frontiers in Virtual Reality 2023, "Evaluation and improvement of HMD-based and RGB-based hand tracking solutions in VR"): with a MediaPipe-based RGB method and measured hand size, median 3D position error was below 1.75 cm for distances under 75 cm (12.4 to 21.3 mm across 25 to 75 cm for the measured-hand and body-height variants). Without a supplied hand size the error was far worse (up to 28 cm at the far end). They note depth accuracy depends on the assumed hand length. They report no jitter metric, and mention that smoothing causes position errors right around tracking loss and reacquisition. In a two-user pilot where the users stood about 1.5 m apart facing each other with the camera mounted on User 1's HMD, User 1's hands (at arm's length) had a mean error of 5.1 cm and User 2's hands (about 1.5 m away) had a mean error of 8.21 cm.
- My estimate, not sourced: with a 640x480 webcam at about 60 degrees horizontal FOV (fx about 550 px), a 7.5 cm palm width at 0.5 m spans about 83 px. One pixel of landmark noise is then about 1.2% of depth, around 6 mm; realistic noise of 2 to 4 px gives 1.2 to 2.4 cm per frame, which is why filtering matters. 1080p cuts this by roughly 3x.
- Cost: low. Needs camera intrinsics (OpenCV checkerboard, 10 minutes) and a one-off palm-size measurement per operator. Pure Python, runs on Windows.
- Weakness: foreshortening. When the palm tilts toward or away from the camera, the projected palm width shrinks and depth is overestimated. Using several landmark pairs, or the full PnP below, reduces this.

B. PnP against a calibrated hand model (cv2.solvePnP with the world landmarks as the 3D model, or a fixed template of rigid palm points, IPPE for planar sets).
- Evidence (verified): AnyTeleop solves wrist pose with PnP when depth is available; for RGB-only it uses a FrankMocap-style network for weak-perspective scale and says the error is larger but "still sufficient". "From One Hand to Multiple Hands" (Qin, Su, Wang, UCSD 2022, arXiv 2204.12490; previously mislabelled DIME, which is a separate NYU paper, arXiv 2203.13251) uses PnP between a FrankMocap reconstruction and the detected keypoints. The ICRA 2026 OAT paper (Chen et al., Leeds and Shanghai Jiao Tong; one RGB laptop camera plus MediaPipe) fits 3D joints (relative to wrist) to 2D joints given intrinsics, starting from a 0.5 m depth guess; loop time about 31 ms on a laptop (about 30 Hz) and 17 to 22 ms on a desktop, MediaPipe being 10 to 19 ms of that on GPU (RTX A6000 10 ms, RTX 4060 16 ms, GTX 1650 18 ms, RTX 3080 19 ms).
- OAT accuracy on FreiHAND (verified, but a different dataset: tight crops, unknown camera): wrist position error 3.1 / 6.3 / 12.9 cm for 5 / 10 / 20% intrinsic error; 26.9 cm with guessed intrinsics; 4.3 cm with MediaPipe input after their calibration optimisation. Takeaway: intrinsics quality dominates. They also report only 15.3% of FreiHAND images had a detected hand and that precise calibration with MediaPipe input gave a surprisingly large 11.4 cm error that they do not fully explain, so treat these numbers as a warning, not a forecast for your desk setup.
- Cost: low to medium. Uses cv2 only. Planar palm points are near-degenerate for rotation about some axes (the usual PnP ambiguity for near-planar targets), so expect noisy orientation from PnP alone; use IPPE with the world-landmark model and check for pose flips.
- Windows: yes (OpenCV and MediaPipe wheels exist for Windows; I did not test).

C. MANO-based estimators (HaMeR, WiLoR, CS-ViT and similar).
- HaMeR (Pavlakos et al.): github.com/geopavlakos/hamer. Verified: MIT code licence, but needs MANO (registration, `MANO_RIGHT.pkl`), Python 3.10, PyTorch with CUDA (example uses CUDA 11.7), a ViTPose install; demo supports `--full_frame`. Unverified: speed, Windows support, the exact way it converts the cropped-image camera prediction to full-frame translation (my recollection is that it assumes a large default focal length unless you give one; check the code).
- WiLoR (Potamias et al., CVPR 2025): verified from the paper: the detector runs above 100 fps on an RTX 4090 (130 fps for the medium variant, 175 for the small), the reconstruction network regresses camera translation and scale with a weak-perspective projection, and the paper does not give a full-pipeline fps or a metric translation accuracy in the sections I could read. Verified from the repo: the models are CC-BY-NC-ND, depends on Ultralytics and MANO, tested with PyTorch 2.0 and CUDA 11.7, `--fast` flag gives up to 1.6x speedup. Unverified: Windows, full-pipeline fps on a consumer GPU.
- CS-ViT (Ren et al., ACM MM 2026, arXiv 2609.24424; code publicly released at github.com/Mine268/CS-ViT): predicts camera-space pose and wrist translation using ray-direction embeddings from the camera intrinsics. Verified from the paper (Table 1, HO3D, mm): the temporal multi-dataset model (MDT) achieves wrist translation error (RTE) 31.4 mm vs HaMeR ViT-H plus PnP lifting 36.0 mm, while single-frame Spatial (HO3D) is 44.3 mm. No speed reported.
- Reading of the evidence: the best published monocular wrist-translation errors on benchmarks are about 3 to 4.4 cm, with known intrinsics (31.4 mm for CS-ViT requires temporal multi-dataset training; single-frame HO3D is 44.3 mm). That is not clearly better than the size-based route in A under good conditions, though the datasets and metrics differ, so this is a loose comparison only. Chiche et al. (arXiv 2603.11383, Table VII) report WiLoR raised hand detection rate by 7.8% relative (+4.9 percentage points absolute, from 62.8% to 67.7% on 347 lab frames) over MediaPipe in lab conditions, at the cost of a GPU. MANO regressors also give a better wrist orientation under self-occlusion, which is useful for roll, but no one has published a teleop-grade latency number I could verify.
- Cost: high (GPU, MANO licence, heavier install), and the non-commercial licences matter only if you ever publish or commercialise.

D. Monocular metric depth networks (Depth Anything V2 metric variants, UniDepth, MoGe and similar).
- Verified only that Depth Anything V2 has metric-depth fine-tuned variants, with model sizes from 25M to 1.3B parameters (arXiv 2406.09414). I could not fetch the metric-depth repository page (blocked), so licences, indoor accuracy and fps are unverified.
- I found no source quantifying hand-region accuracy at 0.3 to 1 m from these networks. Unverified, and my expectation (not evidence) is that the error is several centimetres and that the hand is a small foreground object, which is hard for dense depth. Not recommended as the first thing to try.

E. Two-camera triangulation.
- I found no verified accuracy figure for MediaPipe landmark triangulation with two webcams (the one search hit, arXiv 2601.07768, turned out to be a classifier and not a triangulation paper). AnyTeleop supports multiple cameras but fuses relative motion from the most confident camera with auto-calibrated rotations, rather than triangulating, and notes it needs no extrinsic calibration.
- My estimate, not sourced: with a 10 to 20 cm baseline at 0.5 m, the depth error is roughly Z^2 / (B * f) times the pixel error, so 2 px noise gives about 1.5 to 3 cm for B = 20 cm (fx 550 px) and double that for B = 10 cm. This is no better than size-based depth unless the baseline is wide (30 cm or more) or the resolution is higher. Unsynchronised USB webcams add a timing skew of up to one frame (33 ms at 30 fps); at a hand speed of 0.5 m/s that is 1.6 cm of apparent disparity error.
- Extra cost: stereo calibration (cv2.stereoCalibrate), per-camera landmarks, and matching of left and right detections.
- A second camera does help with self-occlusion and roll: if one view sees the back of the hand and the other the side, the 3D world-landmark fit improves. That is a robustness benefit, not mainly an accuracy one.

F. Depth cameras (outside your baseline, for completeness).
- Chiche et al. (SO-ARM101, MediaPipe plus RealSense D400 on glasses) deproject landmarks with the depth image. AnyTeleop uses RGB-D plus PnP when available. The GMH-D paper (arXiv 2308.01088, Azure Kinect) shows depth sensing removes the fingertip depth "squeezing" error and keeps accuracy stable at 60 to 100 cm, while RGB-only error grew with distance. If depth ever becomes the bottleneck, a cheap RGB-D camera is the lowest-risk upgrade.

Summary of Q1 numbers that are verified: Frontiers RGB with hand size, under 1.75 cm below 75 cm; HaMeR/CS-ViT wrist translation about 3.1 to 4.4 cm on HO3D (31.4 mm requires temporal multi-dataset CS-ViT, 44.3 mm single-frame); OAT 4.3 cm on FreiHAND with MediaPipe input; MediaPipe latency 23 ms per frame on CPU (Chiche et al.) and 10 to 19 ms on GPU (OAT).

### Q2. What existing teleop systems do

lerobot (verified, Hugging Face phone teleop doc; stored copy dated 2026-11-29):
- Mapping is relative at the input and absolute at the output. The phone pose delta from a latched reference is added to a latched reference end-effector pose, then solved by IK (Placo with the SO-101 URDF).
- Clutch: hold a button to move (iOS B1, Android "Move"). On release the arm freezes; each new press re-latches the reference so there is no jump.
- Gripper: a velocity input (iOS slider, Android A and B buttons) integrated into an absolute gripper position, and it works even when the clutch is not engaged.
- Orientation: phone rotation vector remapped to wx, wy, wz deltas, also latched.
- Safety: `EEBoundsAndSafety` clamps the target to a workspace box and limits per-step jumps (`max_ee_step_m`, example 0.10). `end_effector_step_sizes` scales motion (workspace scaling).
- Practical: start from a mid-range arm pose, because IK starts from the measured joints and a folded or fully stretched arm has little room.
- The doc's pipeline names: MapPhoneActionToRobotAction, EEReferenceAndDelta, EEBoundsAndSafety, InverseKinematicsEEToJoints, GripperVelocityToJoint. Your IK is your own, so you would replace the last two stages, but the structure is a ready-made template.
- Teleoperator types in lerobot (verified from a copy of `teleoperators/utils.py` in a Hugging Face dataset repo, possibly not your 0.5.1; check your install): keyboard, koch_leader, so100_leader, so101_leader, mock_teleop, gamepad, keyboard_ee, homunculus_glove, homunculus_arm, bi_so100_leader, reachy2_teleoperator, with phone loaded through a device-class path. I found no shipped MediaPipe hand teleoperator. The lerobot API docs page links "Phone" and "Isaac Teleop" guides.

Research and community systems (all verified from papers or pages unless stated):
- Chiche et al., "hand shadowing" for the SO-ARM101 (arXiv 2603.11383, IEEE Access). RealSense on glasses; MediaPipe; EMA alpha 0.8 on 2D landmarks, then deprojection with depth; target is the midpoint of thumb MCP and index MCP; orientation frame from the hand width vector and pointing direction; damped-least-squares IK in PyBullet prioritising position because the arm is 5-DOF; second EMA alpha 0.5 in joint space. Gripper angle is the thumb-index angle seen from the grasp centre (normal, binary at 60 degrees, offset modes). No clutch. Offline and about 5 fps (MediaPipe 23 ms, visualisation 110 ms, IK 80 ms). Results: 86.7% pick-and-place success with a fixed pose-to-robot transform, mean position error 36.4 mm, orientation error large (mean about 163 degrees) due to 5-DOF. Joint jerk fell 57 to 68% with EMA. Self-occlusion excluded some tiles; in-the-wild success was 7 of 75. This is the closest published match to your hardware, with the caveat that it is not real time and has no clutch.
- thinkrobotics article on SO101 hand tracking (blog, secondary source): describes a Raspberry Pi 5 MediaPipe script with a "depth proxy" and a ROS2 script using a 1 Euro filter that sends fingertip targets to MoveIt; names the repo AFK-Kireeti/Lerobot-SO101. I did not inspect the repo; quality unknown.
- AnyTeleop (arXiv 2307.04577, NVIDIA): MediaPipe on one RGB camera, RGB-D, or several cameras; wrist 6D pose by PnP or weak-perspective network; hand retargeting by optimisation with a smoothness term; motion generation by CuRobo at 25 Hz in, 120 Hz out. No clutch beyond a finger-spreading start gesture; no named filter. Tracking loss on fast motion pauses and re-detects. Per-module times: RGB hand pose about 26 ms, retargeting 9 ms, motion 8 ms.
- DexPilot (arXiv 1910.03135, NVIDIA): four RealSense D415, model-based tracker; one-time registration from an initial open hand; first-order low-pass filter on joint angles; about 1 s end-to-end latency. No clutch described.
- OPEN TEACH (Iyer et al., arXiv 2403.07870): Quest 3 hand tracking at 90 Hz; real-arm streaming at 90 Hz (xArm), 60 Hz (Franka, Kinova, Allegro), and 5 Hz (Stretch); palm frame from wrist, index and pinky knuckles; wrist position to end-effector position, palm frame change to end-effector orientation; a pause function to halt, reorient, resume; a resolution (scaling) adjustment; pinky-to-thumb pinch toggles two-fingered grippers open and closed (index-to-thumb is used only on the Hello Stretch mobile manipulator). In a 15-user study it beat Holo-Dex and AnyTeleop on success and time across comparisons except new-user Pinch Grasp time (18.72 s vs Holo-Dex 17.49 s, where OPEN TEACH achieved 0.8 vs 0.0 success). Its stated limits: occlusion degrades tracking and the detector can misread pinches, affecting gripper closing.
- Bunny-VisionPro (arXiv 2407.03162): Vision Pro wrist pose; relative mapping from an initial human frame and robot frame; optimisation-based arm IK with singularity and collision terms; about 16 ms for arm control on an i7. No clutch or filtering described.
- "From One Hand to Multiple Hands" (Qin, Su, Wang, UCSD 2022, arXiv 2204.12490; previously mislabelled DIME, which is a separate NYU paper, arXiv 2203.13251): single iPad RGB-D camera; MediaPipe crop, FrankMocap, PnP for wrist pose. About 60 demonstrations per hour on one task with a hand-matched robot hand, versus about 10 with an Allegro with online retargeting. No clutch.
- HoloLens 2 mixed-reality teleop study (Smith and Kennedy, arXiv 2409.18394): the user pinches a virtual sphere to engage ("intermittent control"); releasing stops commands; the robot is driven by velocity commands proportional to the offset between target and current pose; pinch did not control the gripper, which used voice, buttons or a double tap. Non-expert users struggled to learn pinch-and-grab.
- Gesture teaching study (arXiv 2605.28033, Leap Motion, 8 participants): closing the hand engages and opening disengages ("like a clutched 3D mouse"); circular finger motion sets roll and sideways hand rotation sets pitch; users reported unstable tracking, noisy motion during fine orientation, missing roll control and unintended vertical motion.
- UR3 webcam gesture control (Cox, Mai, Xu, UIUC "Hand Gesture Robot Control" PDF): one hand's fist and palm drive discrete actions (down, up, vacuum) while the other hand's index fingertip drives x and y; about 10 fps on CPU; users noticed a consistent delay. Not validated by a formal study.

Absolute versus relative, as seen in the evidence:
- Relative with latched reference and an engage control: lerobot phone, OPEN TEACH (pause), Bunny-VisionPro (initial frame), the HoloLens study, the Leap study.
- Absolute in a calibrated frame: Chiche et al. (fixed camera-to-robot transform), DexPilot (one-time registration). No clutch in either.
- Orientation for low-DOF arms: the only one I found for a 5-DOF SO-ARM101 is Chiche et al., which prioritised position and accepted large orientation error; lerobot uses rotvec deltas with IK. I found no published scheme specifically for 5-DOF roll plus pitch from a hand.

### Q3. Gesture design for 5-DOF plus gripper

What the literature supports (limited; most of it is small or informal):
- Clutch by open/closed hand (Leap study) or pinch on a handle (HoloLens study) or a physical hold button (lerobot phone). The common principle across all of these: motion happens only while an explicit signal is held, and the reference is re-latched on each engage so the robot does not jump.
- Gripper by pinky-to-thumb pinch toggle for two-fingered grippers (OPEN TEACH) or continuous thumb-index angle (Chiche et al.). Pinch toggle avoids needing to hold a pinch for the whole grasp; continuous angle maps naturally but needs the pinch visible and is noisy.
- Pinch conflict: using pinch for both clutch and gripper is a design hazard because the gripper action would also disengage motion. The HoloLens study explicitly kept gripper off the pinch. Options in the evidence: separate gestures (for example fist or palm-open for clutch, pinch for gripper), the other hand or a key for the clutch, or a hold-to-move pinch with gripper on a different finger pair (middle-thumb) (the last is my suggestion, not tested in any paper I found).
- Self-occlusion: when the palm turns away, fingers hide behind the hand. Chiche et al. excluded some cells for this and OPEN TEACH lists occlusion as a limitation. WiLoR improved their detection rate by 7.8% relative (+4.9 percentage points absolute, 62.8% to 67.7% on 347 lab frames), at the cost of a GPU. A second camera is the obvious hardware answer; restricting the usable roll range is the cheap one.
- Roll jitter: no source quantifies MediaPipe roll noise. The Leap study reports noisy motion during fine orientation and the OAT paper adds a stabiliser that updates only after the hand has been static for more than 10 frames. My inference: roll from the palm normal degrades as the palm becomes edge-on to the camera, so expect larger noise there and consider a deadband plus heavier filtering on roll than on position.
- Handedness flips: the current MediaPipe Tasks Hand Landmarker guide states handedness corresponds to the subject's hands on a non-mirrored image and mirroring the input image inverts Left and Right (opposite of the legacy `mp.solutions.hands` API). Feed unflipped frames to the model if you want subject-consistent labels, or account for the flip if you mirror before inference. My inference: pick one hand and lock it, ignore detections of the other label, and key tracking state on a hand identity instead of the label so a single misclassified frame does not reset the reference.
- Tracking loss as an implicit clutch: AnyTeleop pauses and re-detects on fast motion; the Frontiers paper notes filtering causes artefacts around loss and reacquisition. Treat "no hand" as clutch-off and require an explicit engage gesture and re-latch, rather than resuming automatically.
- Learning cost: HoloLens study participants struggled to learn pinch-and-grab, and the OPEN TEACH new users reached 76% of expert success at 2.25 times the time. Expect a learning period.

### Q4. Filtering and latency

- One Euro filter (Casiez, Roussel, Vogel, CHI 2012; gery.casiez.net/1euro): speed-adaptive low-pass; `mincutoff` lower reduces jitter but adds lag, `beta` higher reduces lag at speed. Tuning recipe from the page: beta 0, mincutoff about 1 Hz, tune mincutoff on slow motion, then raise beta on fast motion. `dcutoff` is not discussed on that page.
- EMA: Chiche et al. use alpha 0.8 on 2D landmarks and 0.5 on IK joint output, cutting joint jerk by 57 to 68%. DexPilot uses a first-order low-pass. OAT uses low-pass plus smoothness penalties and a hold-still stabiliser. AnyTeleop uses a smoothness term in retargeting.
- Kalman filters: I did not find a verified teleop source that uses one on hand landmarks, so I cannot cite practice for it. A constant-velocity Kalman on the filtered wrist position is standard, but there is no evidence here that it beats One Euro.
- Latency numbers (verified): MediaPipe 23 ms per frame on CPU (Chiche), 10 to 19 ms on GPU (OAT); OAT full loop about 31 ms on a laptop and 17 to 22 ms on a desktop; AnyTeleop RGB hand pose about 26 ms, retargeting 9 ms, motion 8 ms; OPEN TEACH 90 Hz (xArm), 60 Hz (Franka, Kinova, Allegro), and 5 Hz (Stretch) streaming on the real arms; Bunny-VisionPro arm control 15.9 ms; DexPilot about 1 s; the UIUC webcam system about 10 fps and a noticeable delay.
- Missing from the sources: camera capture latency. My estimate, not sourced: a 30 fps USB webcam adds roughly 33 to 100 ms from exposure, USB transfer and driver buffering, which can exceed the model time. Measuring it end to end (for example filming a screen timer, or an LED toggled by the arm) is the only reliable way.
- Rates: perception at 30 Hz is typical for webcams; the arm command loop is usually run faster with interpolation (AnyTeleop 25 Hz in, 120 Hz out). lerobot's phone path steps IK once per teleop step and clamps step size.

### Q5. Data quality for later imitation learning

I found no study that trains ACT or diffusion policies on hand-tracking demonstrations and compares them with leader-follower demonstrations on the same arm and task. Indirect evidence:
- Chiche et al. trained VLA policies on 50 leader-follower demos (ACT 92%, SmolVLA 50%, pi0.5 40%, GR00T N1.5 35%) and separately evaluated hand-shadowing as direct control (86.7%); they did not train on hand-shadowed data.
- Leap Motion gesture study (8 users): replay success of gesture demonstrations was lower than kinesthetic on peg pick (92.7 vs 88.0, gesture higher here), probe measure (72.2 vs 83.0) and cable wrap (48.8 vs 58.1), and gesture demos took much longer (up to 75 s vs 17 to 24 s on cable wrap). Small sample, exploratory.
- GELLO (arXiv 2309.13037) shows a leader device beat VR controllers and a SpaceMouse for task success (0.92, 0.72, 0.63) among novices, and argues Cartesian devices hide joint limits. Hand tracking was not tested.
- U-Arm (arXiv 2509.02437) argues leader-style trajectories are smoother and more human-like than Joy-Con ones but did not measure policy performance.
- A SO-101 data-scaling paper (arXiv 2610.37170) used leader-follower data and found diffusion policy almost never succeeded with untrimmed demos (3 of 110) because the arm often never started, and trimming the idle lead-in cut failures from 106 of 110 to 15 of 150. Relevance to you (my inference): a clutch produces idle segments, and recording while disengaged will create the same problem, so either trim them, or record only while engaged, or record the held action.
- Other data issues specific to hand tracking (my inference, not tested in the sources): latency between hand and action label (record the commanded action, not the hand pose); filter lag making actions lead or lag the observation; IK-solved joint targets differing from what a leader would produce (jerk, discontinuities at clutch re-latch); and position-only IK leaving wrist roll and pan unexercised, so policies trained on that data cannot use those joints.
- Practical note: lerobot records the action your teleoperator returns. If you record from the new teleoperator, the dataset is in joint space of the SO-101, same as leader-follower, so ACT can train on it unchanged.

## 3. Options tables

### 3.1 Depth problem (camera-frame hand position)

| Option | Expected accuracy at 0.3 to 1 m | Effort | Risk |
|---|---|---|---|
| A. Apparent palm size, calibrated intrinsics, measured palm length | Frontiers study: median under 1.75 cm below 75 cm with hand size known. My estimate 1 to 3 cm noise per frame at 640x480 before filtering | Low: calibrate once, measure palm, a few lines of code | Foreshortening bias when the palm tilts; wrong palm size gives a scale error; needs good intrinsics |
| B. PnP / IPPE on palm points or world-landmark model (or OAT-style 2D-3D fit) | OAT 4.3 cm on FreiHAND (not your setup); depends strongly on intrinsics (5% error gives 3.1 cm) | Medium: cv2.solvePnP, handle pose flips, tune | Near-planar ambiguity, noisy orientation, jumps; evidence from non-desk data |
| C. MANO regressor (HaMeR, WiLoR, CS-ViT) | About 3.1 to 4.4 cm wrist translation on HO3D benchmarks with known intrinsics (CS-ViT 31.4 mm temporal multi-dataset, 44.3 mm single-frame) | High: GPU, MANO licence, heavy install, Windows unverified | Latency and fps unverified on your GPU; CC-BY-NC-ND (WiLoR) and MANO non-commercial terms; weak-perspective translation conversion |
| D. Monocular metric depth network | Unverified for hands at this range | High | Unknown accuracy; small foreground object; GPU |
| E. Two webcams, triangulation | My estimate 1.5 to 3 cm at 0.5 m with a 20 cm baseline; no verified published number | Medium to high: stereo calibration, matching, sync | Unsynchronised cameras; occlusion in one view; extra USB bandwidth. Best for robustness, not obviously for precision |
| F. Add a depth camera (RealSense class) | Stable centimetre-level depth in published tracking tests (GMH-D) | Hardware purchase, plus moderate code | Outside the stated baseline; USB and Windows driver setup |
| G. Relative-only mapping, no absolute depth (use 2D motion plus a coarse size-based z, scaled) | Not needed to be metric; only motion consistency matters | Lowest | Depth axis still noisy; scale drifts if size is mis-estimated, but a clutch re-latches |

### 3.2 Mapping (absolute vs relative, clutch, orientation)

| Option | Accuracy / feel | Effort | Risk |
|---|---|---|---|
| M1. Absolute map from camera frame to robot frame (fixed transform, as in Chiche et al.) | Intuitive for demos, but inherits depth bias; no repositioning | Low | Depth error maps straight into the arm; hand must stay in a calibrated volume; no clutch in the evidence |
| M2. Relative, latched reference, held-gesture clutch (lerobot phone pattern, OPEN TEACH pause) | Scales to any hand rest position; absolute depth bias mostly cancels per engage | Medium: state machine, re-latch, clamp, step limit | Gesture detection errors cause unintended engage or drops; pinch conflict; operator learning |
| M3. Relative with a physical clutch (key, pedal, or other hand) | Most reliable engage; no gesture conflict | Low | Not fully hands-free; needs the other hand or a foot |
| M4. Velocity (joystick-like) mapping from hand offset (HoloLens study style) | Unbounded workspace; stable | Medium | Slower, less intuitive for pick-and-place; not good for demo data matching leader-follower feel |
| O1. Orientation by palm-frame deltas (wrist, index MCP, pinky MCP as in OPEN TEACH), pitch and roll only, latched | Natural for 5-DOF; yaw dropped because it is coupled to pan | Medium | Roll noise when palm is edge-on; self-occlusion; needs deadband and heavier filter |
| O2. Orientation from forearm or finger-pointing direction for pitch, palm normal for roll | Separates pitch and roll sources, less cross-talk | Medium | Pointing direction from 2.5D z is weak; unverified in the literature |
| O3. Position only, orientation fixed or scripted (Chiche et al. accepted large orientation error) | Simplest | Lowest | Limits tasks (grasp from the side or top) |
| G1. Gripper by continuous thumb-index distance or angle | Direct and proportional | Low | Noisy near contact; fingertip occlusion; conflicts with pinch clutch |
| G2. Gripper by pinch toggle (OPEN TEACH) | Stable once triggered | Low | Misread pinches reported as a limitation; state can desync |
| G3. Gripper velocity as in lerobot phone, using finger open/close as rate | Robust to noise | Medium | Less direct |

## 4. Decisions for Jaime

All "suggestion" lines are my reading of the evidence, not a recommendation to adopt without testing.

1. Depth source (Section 3.1).
   Options: size-based (A), PnP (B), MANO regressor (C), metric depth network (D), two webcams (E), depth camera (F), relative-only (G).
   Suggestion: with a relative-and-clutch mapping, absolute accuracy matters less (depth bias cancels at each engage), so A or G with a good filter is the cheapest option consistent with the evidence. Hold C for later, because its published translation accuracy is not clearly better and its licences and install are heavier. Measure first: log wrist depth against a ruler at 0.3, 0.5, 0.8 m to get your own noise figure before choosing.

2. Absolute versus relative mapping.
   Options: M1, M2, M3, M4.
   Suggestion: M2 matches lerobot's own phone design and most other systems, which also gives you the repositioning you asked for. Keep M1 only as a debug mode.

3. Clutch signal.
   Options: open/closed hand, a dedicated gesture (for example fist engage, open release), the other hand, a key or pedal.
   Suggestion: choose a clutch gesture that is not the gripper gesture and is easy to detect from world-landmark finger angles, and treat tracking loss as release. If gesture misfires are annoying in testing, a key held by the other hand is the fallback with the strongest evidence of reliability.

4. Gripper mapping.
   Options: G1, G2, G3.
   Suggestion: G1 with hysteresis and a filter, if the clutch uses a different gesture; G2 if you want robustness. OPEN TEACH reports misread pinches, so add a threshold with hysteresis either way.

5. Which joints the hand drives and how orientation maps.
   Options: O1, O2, O3, and what the hand does for pan (lateral hand motion through IK, or a separate yaw input).
   Suggestion: O1 for pitch and roll, with roll on a stronger filter and a deadband, and pan from lateral position through IK. Start with O3 plus gripper to get a stable baseline, then add orientation, since orientation was the weakest part in every published 5-DOF result I found.

6. Workspace scaling and safety limits.
   Options: fixed scale, adjustable scale (OPEN TEACH resolution), speed-dependent scale.
   Suggestion: copy lerobot's structure: a scale factor, a workspace box, and a per-step limit, plus a slow mode for fine work.

7. Filtering.
   Options: One Euro on landmarks or on the wrist target, EMA on target and joints, both.
   Suggestion: One Euro on the camera-frame wrist position and on orientation (separate parameters), an optional light EMA on joint targets (Chiche used 0.5). I have no verified evidence about Kalman filters here, so I would not start with one.

8. Detector and compute.
   Options: stay with MediaPipe on CPU, or add WiLoR for occlusion cases.
   Suggestion (revised after G1): stay with MediaPipe first, budgeting around 23 ms per frame on CPU (Chiche et al.; OAT's 10 to 19 ms was GPU-accelerated, not CPU). Do not invert handedness labels on non-mirrored frames when using the MediaPipe Tasks Hand Landmarker API (mirroring flips labels). Consider WiLoR only if self-occlusion on roll is the main failure; its lab detection gain over MediaPipe in Chiche et al. was +4.9 percentage points absolute (7.8% relative), at the cost of a GPU and non-commercial model licence.

9. Second webcam.
   Options: none, second camera for robustness only, full triangulation.
   Suggestion: not at first. My estimate says it does not beat size-based depth in precision unless the baseline is wide; its main value would be occlusion and roll robustness, so decide after seeing where single-camera fails.

10. Camera settings.
    Options: 640x480, 720p, 1080p; fixed exposure; known FOV.
    Suggestion: higher resolution helps the size-based depth (my estimate: roughly 3x noise reduction from 480p to 1080p), but costs fps and USB bandwidth; calibrate intrinsics at the resolution you run. Lock exposure and autofocus because focal length changes with autofocus on many webcams (my inference).

11. Data collection for imitation learning.
    Options: record the commanded joint action while engaged only, record always with trimming, or still use the leader arm for datasets and the hand only for live control.
    Suggestion: trim or skip idle clutch segments (the diffusion-policy result in arXiv 2610.37170 shows untrimmed idle lead-ins nearly broke training), record actions in joint space, and compare a small hand-tracked dataset against a leader dataset yourself, since the literature gives no direct answer.

12. Integration.
    Options: a new lerobot teleoperator class that outputs your own IK joints, or keep the current standalone script.
    Suggestion: a teleoperator class lets you use `lerobot-record` unchanged. Check your 0.5.1 install for the exact teleoperator interface before committing, since I read the phone and utils files from copies that may differ.

## 5. Sources

Verified by reading (via fetch tools):
- MediaPipe Hand Landmarker guide: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
- MediaPipe Hands legacy doc (UNREACHABLE, HTTP 404 as of 2026-12-06; legacy solutions docs removed): https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md
- MediaPipe Hands paper (Zhang et al., 2020): https://arxiv.org/abs/2006.10214
- lerobot phone teleoperation guide: https://huggingface.co/docs/lerobot/phone_teleop
- lerobot teleoperators API page: https://huggingface.co/docs/lerobot/main/api/teleoperators
- Copy of lerobot teleoperators/utils.py (a dataset repo, may not match 0.5.1): https://huggingface.co/datasets/aleenatron/sample_test_aleena/blob/main/src/lerobot/teleoperators/utils.py
- Chiche et al., hand shadowing for the SO-ARM101: https://arxiv.org/abs/2603.11383 and blog https://chichonnade.github.io/posts/vision-based-hand-shadowing
- AnyTeleop: https://arxiv.org/abs/2307.04577
- DexPilot: https://arxiv.org/abs/1910.03135
- OPEN TEACH: https://arxiv.org/abs/2403.07870
- Bunny-VisionPro: https://arxiv.org/abs/2407.03162
- From One Hand to Multiple Hands (Qin, Su, Wang, UCSD 2022; previously mislabelled DIME, which is arXiv 2203.13251): https://arxiv.org/abs/2204.12490
- OAT, ICRA 2026 (optimization-based wrist pose and retargeting, one RGB camera): https://eprints.whiterose.ac.uk/id/eprint/238695/1/ICRA26_0903_FI.pdf
- Evaluation and improvement of HMD-based and RGB-based hand tracking in VR (Frontiers in VR 2023): https://www.frontiersin.org/journals/virtual-reality/articles/10.3389/frvir.2023.1169313/full
- GMH and GMH-D hand tracking validation: https://arxiv.org/abs/2308.01088
- WiLoR paper: https://arxiv.org/abs/2409.12259 and repo https://github.com/rolpotamias/WiLoR
- HaMeR repo: https://github.com/geopavlakos/hamer
- CS-ViT, camera-space hand pose: https://arxiv.org/abs/2609.24424
- Depth Anything V2: https://arxiv.org/abs/2406.09414 (abstract only; metric repo not readable)
- One Euro filter (Casiez, Roussel, Vogel, CHI 2012): https://gery.casiez.net/1euro/
- Comparison of kinesthetic, joystick and gesture teaching (Leap Motion): https://arxiv.org/abs/2605.28033
- SpaceMouse vs HoloLens 2 vs kinesthetic study: https://arxiv.org/abs/2409.18394
- Hand Gesture Robot Control, UIUC: https://hanlinmai.web.illinois.edu/assets/hri_paper.pdf
- GELLO: https://arxiv.org/abs/2309.13037
- GELLO with force feedback: https://arxiv.org/abs/2507.13602
- U-Arm: https://arxiv.org/abs/2509.02437
- ACT, Diffusion Policy, SmolVLA and pi0.5 scaling on a low-cost SO-101: https://arxiv.org/abs/2610.37170
- Secondary (blog, unverified claims): https://thinkrobotics.com/blogs/learn/lerobot-so101-hand-tracking

Not verified or not found:
- Windows support for HaMeR and WiLoR; fps of HaMeR and WiLoR on a consumer GPU; how HaMeR sets focal length for full-frame translation.
- Metric depth network accuracy on hands at 0.3 to 1 m.
- Verified accuracy for two-webcam MediaPipe triangulation.
- A published Kalman filter for hand-landmark teleop.
- A direct comparison of hand-tracking and leader-follower demonstrations for ACT or diffusion policy.
- A published MediaPipe wrist roll noise figure.
- Contents of the AFK-Kireeti/Lerobot-SO101 repository; the existence of a maintained SO-101 MediaPipe hand teleoperator beyond that and Chiche et al.
- Some arXiv IDs in the 26xx range came from search results; fetch digests described them consistently, but check the title and authors when you cite them.

## Changes after audit (G1, 2026-12-06)

- Fixed MediaPipe Tasks Hand Landmarker handedness convention (Sec 1.1, Q3, Decisions #8): labels match the subject's hands on non-mirrored frames and invert on mirrored frames; marked legacy `hands.md` URL as HTTP 404.
- Corrected OAT MediaPipe timing (Sec 1.1, 1.2 B, Q1 summary, Q4, Decisions #8): 10 to 19 ms was GPU-accelerated, not CPU-only; only Chiche et al. (23 ms) is CPU-only.
- Clarified Frontiers VR 2023 two-user pilot distances (Sec 1.2 A): User 1 wore the HMD camera (5.1 cm at arm's length) while User 2 stood about 1.5 m away (8.21 cm).
- Clarified CS-ViT (Sec 1.2 C, Table 3.1): 31.4 mm HO3D RTE is temporal multi-dataset (`MDT`), single-frame `Spatial (HO3D)` is 44.3 mm, and code is publicly released at `github.com/Mine268/CS-ViT`.
- Clarified Chiche et al. WiLoR gain (Sec 1.2 C, Q3, Decisions #8): 7.8% relative (+4.9 percentage points absolute, 62.8% to 67.7% on 347 lab frames).
- Corrected OPEN TEACH details (Sec Q2, Q3, Q4): pinky-to-thumb pinch toggle for two-fingered grippers, real-arm rates 90/60/5 Hz, and Pinch Grasp new-user time nuance.
- Fixed misattribution of arXiv 2204.12490 (Sec 1.2 B, Q2, Sources): "From One Hand to Multiple Hands" (Qin, Su, Wang, UCSD 2022), not DIME (arXiv 2203.13251).
