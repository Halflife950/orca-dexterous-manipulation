# Reinforcement Learning for Cube Reorientation and Continuous Rotation with a Simulated Dexterous Hand

**Peibo Chai · Zhejiang University · Research advisor: Timothy Lee**

How can a hand learn to keep a cube steady after reaching a target, and keep its grip when the task calls for continued rotation? During my internship at TINAVI, under Changhai Zhu, I assembled and calibrated a physical ORCA Hand, verified motion replay, and trained my first cube-reorientation policy using proximal policy optimization (PPO) in Isaac Gym. At Zhejiang University, I used failed trials to decide what to change in training. All cube-manipulation outcomes below were measured in simulation. Each axis has a separately trained policy.

## Learning to hold

In frame-by-frame replay, the cube sometimes reached the target and immediately drifted away. Only 4 of 128 trials with the initial policy entered tolerance, and none stayed there for 0.25 s. Holding two thumb joints at their measured angles prolonged the time one grasp spent in tolerance. I then built a feedback controller that adjusted finger targets using the cube's orientation error. Preparing the grasp for an announced reversal helped, but I still had to specify when and how to adjust the fingers. [Reversal experiments](evidence/reversal.json) · [Failure trajectories](figures/reversal_failure.png)

Could PPO learn to make those adjustments across starting grasps? I continued training from the same checkpoint with equal budgets. The control reset after a brief hold. The other policy continued acting after reaching the target and earned reward for time in tolerance. I tested the selected policy and its matched control on the same 192 fresh starts, letting both act until the end. For a 45° turn about world X, the cube stayed within 0.1 rad of the target throughout the final five seconds in **187/192 trials (97.4%)**, up from **39/192 (20.3%)**. [Per-start results](evidence/x_confirmation.csv) · [Reward and termination experiments](evidence/x_factorial.csv)

## Continuous in-hand rotation

Allowing forearm roll in the world-Y task increased supported holds over the final 16 samples from 0 to 252 of 576 trials, while drops rose from 70 to 274. What moved the cube? At the first successful hold, forearm roll contributed 36.9° about Y on average and motion within the hand contributed 7.6°. To isolate in-hand rotation about Z, I fixed the forearm and wrist, tilted the palm forward, and measured how far the fingers turned the cube relative to the palm. [Fixed and free forearm outcomes](evidence/forearm_outcomes.csv) · [Rotation by reference frame](evidence/forearm_mechanism.csv)

Doubling the drop penalty reduced drops, but also reduced supported 45° turns. I compared trials with similar starting grasps that had already turned the cube. Half a second before a late drop, the cube had moved farther from its initial position in the palm than in the matched surviving trial. I kept the original drop penalty and added a penalty for sustained outward slip. [Drop-penalty comparison](evidence/z_drop_cost.csv) · [Matched late-drop trials](evidence/z_late_loss_pairs.csv)

Three independently trained policies per condition were evaluated on the **same 192 fresh starts**. Each column therefore pools 576 trials. Every row below requires retention until the end of the 25-second episode.

| Additional requirement | Original reward | With outward-slip penalty |
|---|---:|---:|
| Retention alone | 202/576 (35.1%) | 431/576 (74.8%) |
| Supported turn of at least 45° | 94/576 (16.3%) | 320/576 (55.6%) |
| Supported turn of at least 45° and at least two active finger exchanges | 58/576 (10.1%) | 208/576 (36.1%) |
| **One supported full revolution relative to the palm** | **75/576 (13.0%)** | **289/576 (50.2%)** |

The full-revolution result comes from rescoring the same archived trajectories at +360°. Finger exchanges are counted only for the row that requires them. The angle is a milestone during the episode. The 25-second endpoint measures how long the hand keeps the cube. [Counts by training seed](evidence/z_fresh_endpoints.csv) · [Scoring rules and trajectories](evidence/README.md#scoring-the-fresh-z-trials)

The next question is whether the fingers can brake after a sustained turn and hold at a requested angle. That experiment would measure overshoot, time within tolerance and drops.

## Reading the release

- [Workshop abstract with full-turn follow-up](paper/abstract.txt) · [中文对照](paper/abstract_zh.txt)
- [English technical report (PDF)](paper/technical_report.pdf) and [editable Word version](paper/technical_report.docx)
- [Detailed technical summary in Chinese](paper/technical_summary_zh.md)
- [Reversal failure analysis](figures/reversal_failure.png) and [fresh Z evaluation](figures/z_outcomes.png)
- [Evaluation tables](evidence/), [checkpoint files](policies/) and [simulator methods](methods/)

## Reproduce the numbers

From the repository root, run the following. The release verifier needs only standard Python 3. Trajectory rescoring requires NumPy 1.20 or later. Plotting also requires Matplotlib. The verifier checks paired episode identifiers, published endpoint counts and file hashes.

```sh
python3 scripts/verify.py
python3 scripts/score_full_turn.py --check
python3 scripts/plot_results.py
```

The three selected checkpoints, configuration, task code, hand geometry and simulator notices are included. The report and numerical verification are independent of the former training workspace. GPU simulation additionally requires the NVIDIA Isaac Gym Preview 4 SDK and its licensed native libraries, IsaacGymEnvs, an NVIDIA driver, and a compatible Python environment. Tested simulator versions and SDK fingerprints are in [runtime.json](evidence/runtime.json). The simulation environment used Python 3.8, PyTorch 2.4.1, rl-games 1.6.5, NumPy 1.23.5 and SciPy 1.10.1. Support scoring also needs Eigen3 headers, FCL, libccd, a C++ compiler, and a Python interpreter with NumPy/SciPy. The native SDK, environment and training logs are external to this release.

Activate the simulator Python environment and ensure its library directory is on the dynamic linker path. If the SDK and IsaacGymEnvs are installed from source, add the SDK's `isaacgym/python` directory and the IsaacGymEnvs checkout to `PYTHONPATH`. Run from the repository root with a writable scratch directory for each axis.

```sh
scripts/replay.sh x /tmp/orca-eval-x
scripts/replay.sh y /tmp/orca-eval-y
scripts/replay.sh z /tmp/orca-eval-z
```

X evaluates three 64-start confirmation banks and saves error and drop traces. Use `ORCA_DEVICE=cpu` for CPU PhysX. Y evaluates 192 shared starts, replays for contact evidence and scores all terminal holds. Z evaluates 192 fresh starts at 20 Hz, writes the raw trajectory and scores both 10 s and 25 s. Y/Z use GPU PhysX. Set `ORCA_SCORE_PYTHON` to choose the offline scoring interpreter (default `/usr/bin/python3`). Scratch outputs can be much larger than the release. [Replay check](evidence/replay_check.md)

## Training and sources

[Training instructions](methods/README.md) describe how to initialize each task. The release distributes one selected checkpoint per axis. Per-seed evidence for the other policies is included in the tables. The simulator implementation and geometry retain their source notices under [simulator](methods/orca_reversal/simulator/). External technical references include [ORCA Hand](https://www.orcahand.com/), [PPO](https://arxiv.org/abs/1707.06347), [Aero Hand Sim and RL](https://docs.tetheria.ai/docs/hand_sim/) and [In-Hand Object Rotation via Rapid Motor Adaptation](https://proceedings.mlr.press/v205/qi23a.html).
