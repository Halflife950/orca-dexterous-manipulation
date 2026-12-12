# Learning to Hold and Rotate a Cube with the ORCA Hand

**Peibo Chai** · Zhejiang University · Research advisor: Timothy Lee

This study evaluates two capabilities in Isaac Gym: maintaining a target orientation after first reaching it, and rotating a cube relative to the palm while retaining it. Each axis uses a separately trained PPO policy.

| Simulation endpoint | Control | Modified training |
| --- | ---: | ---: |
| World X, +45° target held throughout the final 5 s | 39/192 (20.3%) | 187/192 (97.4%) |
| Supported +360° palm-relative turn and retention through 25 s | 75/576 (13.0%) | 289/576 (50.2%) |

**Author contribution.** At TINAVI, under Changhai Zhu, I assembled and calibrated a physical ORCA Hand, verified motion replay, and trained the initial reorientation policy in simulation. At Zhejiang University, I analyzed failed trials, developed an orientation-feedback controller, and designed matched experiments on PPO rewards and episode termination.

[Hold experiment](#learning-to-hold) · [Rotation experiment](#continuous-in-hand-rotation) · [Verify results on CPU](#verify-the-results-on-cpu) · [Run a policy](#replay-a-trained-policy)

## Learning to hold

Only four of 128 initial-policy trials entered the 0.1 rad target tolerance. All four exited within 0.25 s. An orientation-feedback controller could adjust the fingers during a reversal, but required a prescribed adjustment sequence. To test whether PPO could learn to stabilize different grasps, I continued training from a common parent checkpoint with equal budgets. The control reset after a brief hold. The experimental policy continued acting after entry and received reward for time within tolerance. Both policies continued acting during evaluation. [Training code](methods/experiments/ppo_sustained_hold/train.py) · [Reward and termination study](evidence/x_factorial.csv)

![Synchronized X-axis replays from the same initial grasp](figures/readme/x-replay.gif)

**Movie 1.** Brief-hold reset policy (left) and sustained-hold policy (right), training seed 615101, bank 731407, slot 3. Both views use the same camera and episode clock at real-time speed. ε denotes orientation error relative to the target. [Recorded poses and errors](evidence/replay_examples/x.npz)

![Orientation error after entry and paired terminal hold outcomes](figures/readme/learning-to-hold.svg)

**Figure 1.** (a) Orientation error in Movie 1, aligned to each policy’s first entry into tolerance. The dotted line marks 0.1 rad. (b) Paired outcomes for the selected checkpoint and its matched control across 192 fresh starts. A hold requires all 301 samples spanning the final 5 s at 60 Hz to remain within tolerance. [Per-start records](evidence/x_confirmation.csv) · [PDF](figures/readme/learning-to-hold.pdf)

## Continuous in-hand rotation

In the world-Y task, free forearm roll contributed +36.9° on average at the first successful hold, compared with +7.6° from motion within the hand. To isolate finger-driven rotation, I fixed the forearm and wrist, tilted the palm forward, and measured the cube’s unwrapped signed rotation relative to the palm. [Motion decomposition](evidence/forearm_mechanism.csv) · [Support audit](evidence/forearm_trials.csv)

![Fixed-wrist simulation replay and measured palm-relative angle](figures/readme/z-replay.gif)

**Movie 2.** Slip-penalty policy, seed 990037, bank 999223, slot 59, at 2.5× playback speed. θ is the signed palm-relative twist. The first qualifying +360° window ended at 19.8 s. The cube remained in the hand through the 25 s endpoint. [Recorded poses and angles](evidence/replay_examples/z.npz)

Doubling the drop cost reduced both drops and supported 45° turns. I therefore compared trials that had turned from similar initial grasps. At 0.5 s before loss, the median excess displacement in the loss trial relative to its surviving match was 13.3 mm in the original cohort and 14.8 mm in a fresh cohort. I retained the original drop cost of 100 and added a penalty for sustained outward motion. [Drop-cost ablation](evidence/z_drop_cost.csv) · [Matched pairs](evidence/z_late_loss_pairs.csv) · [Reward implementation](methods/experiments/inhand_z_spin/outward_slip_ablation/experiment.py)

![Drop-cost ablation, paired displacement differences and retained full turns by seed](figures/readme/outward-slip.svg)

**Figure 2.** (a) Drops and supported turns of at least 45° in an independent drop-cost ablation, 576 trials per condition. (b) Each point is one loss-minus-survivor difference in displacement from the initial palm-relative position at the matched time. Horizontal segments mark medians. (c) Retained full turns in the final slip-cost comparison. Each seed was evaluated on the same 192 fresh starting poses. Retrospective scoring required six consecutive samples at about 20 Hz with twist ≥360°, hand support and off-axis swing ≤20°, plus retention through 25 s. [Per-seed counts](evidence/z_fresh_endpoints.csv) · [Complete scoring rules](evidence/README.md#scoring-the-fresh-z-trials) · [PDF](figures/readme/outward-slip.pdf)

## Verify the results on CPU

The release verifier uses standard Python 3. Rescoring the six archived Z series requires NumPy 1.20 or later.

```sh
git clone https://github.com/Halflife950/orca-dexterous-manipulation.git
cd orca-dexterous-manipulation
python3 scripts/verify.py
python3 scripts/score_full_turn.py --check
```

The verifier checks per-start outcomes and file hashes. The rescoring command checks reconstructed counts against the archived table. Run `python3 scripts/score_full_turn.py` to print the per-seed and pooled counts.

## Replay a trained policy

Inference requires a compatible Linux machine, the NVIDIA Isaac Gym Preview 4 SDK and IsaacGymEnvs. The tested stack used Python 3.8, PyTorch 2.4.1, rl-games 1.6.5 and NumPy 1.23.5. Activate the simulator environment, add its library directory to `LD_LIBRARY_PATH`, and add the SDK’s `isaacgym/python` directory and IsaacGymEnvs checkout to `PYTHONPATH`. Y and Z scoring also require Eigen3 headers, FCL, libccd and a C++ compiler. The default scoring interpreter is `/usr/bin/python3` with NumPy and SciPy. Set `ORCA_SCORE_PYTHON` to select another interpreter. [Runtime record](evidence/runtime.json) · [Training instructions](methods/README.md) · [Checkpoints](policies/)

Run from the repository root with a fresh output directory for each axis.

```sh
scripts/replay.sh x /tmp/orca-eval-x
scripts/replay.sh y /tmp/orca-eval-y
scripts/replay.sh z /tmp/orca-eval-z
```

X writes error and drop traces for three banks of 64 starts. GPU PhysX was used for Figure 1. Set `ORCA_DEVICE=cpu` for CPU PhysX. Y evaluates 192 starts and scores supported holds. Z writes raw trajectories under `challenge/` and 10 s and 25 s scores under `scores/` for seed 990037. Y and Z use GPU PhysX. Some contact-dependent labels vary across replays. [Replay audit](evidence/replay_check.md) · [Local verification and figure-generation commands](evidence/replay_examples/README.md)

## Supplementary figures

![Error, angular velocity and joint-limit occupancy during a reversal](figures/reversal_failure.svg)

**Figure S1.** Frozen controller during the final world-Y reversal from −20° to +20°, 256 trials across four seeds. Time zero is the final target command. (a, b) Median orientation error and world-Y angular velocity by outcome. Bands span the interquartile range across trials at each sample. (c) All six transient-entry trajectories, enlarged near the tolerance boundary. Dots mark samples below 0.1 rad. (d) Mean number of the 16 finger joints within 1° of a limit. Lines show measured positions and open circles show commanded positions every twentieth sample. [Per-trial records](evidence/reversal_trials.csv) · [Source traces](evidence/reversal_traces/) · [PDF](figures/reversal_failure.pdf)

![Prespecified Z endpoints and joint endpoint by seed](figures/z_outcomes.svg)

**Figure S2.** Prespecified 25 s endpoints on fresh Z starts. (a) End-of-episode retention, a supported turn of at least 45°, repeated active finger exchange, and the intersection of all three criteria, pooled over 576 trials per condition. The turn and exchange endpoints are counted independently of retention. (b) The intersection of all three criteria by seed, 192 trials per seed and condition. [Per-trial records](evidence/z_trials.csv) · [PDF](figures/z_outcomes.pdf)

## Research materials

[English technical report](paper/technical_report.pdf) · [Abstract with the full-turn analysis](paper/abstract.txt) · [中文技术总结](paper/technical_summary_zh.md) · [Evidence index](evidence/README.md) · [Simulator source notices](methods/orca_reversal/simulator/)

The next proposed experiment examines braking a rotating cube at a specified orientation, with overshoot, time within tolerance and drops as endpoints.
