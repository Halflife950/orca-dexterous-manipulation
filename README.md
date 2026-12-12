# Learning to Hold and Rotate a Cube with the ORCA Hand

**Peibo Chai** · Zhejiang University · Research advisor: Timothy Lee

This study evaluates two capabilities in Isaac Gym: maintaining a target orientation after first reaching it, and rotating a cube relative to the palm while retaining it. Each axis uses a separately trained PPO policy.

| Simulation endpoint | Control | Modified training |
| --- | ---: | ---: |
| World X, +45° target held throughout the final 5 s | 39/192 (20.3%) | 187/192 (97.4%) |
| Supported +360° palm-relative turn and retention through 25 s | 75/576 (13.0%) | 289/576 (50.2%) |

**Author contribution.** At TINAVI, under Changhai Zhu, I assembled and calibrated a physical ORCA Hand, verified motion replay, and trained the initial reorientation policy in simulation. At Zhejiang University, I analyzed failed trials, developed an orientation-feedback controller, and designed matched experiments on PPO rewards and episode termination.

[Technical report (PDF)](paper/technical_report.pdf) · [Play one episode](#play-one-episode) · [Hold experiment](#learning-to-hold) · [Rotation experiment](#continuous-in-hand-rotation) · [Verify results on CPU](#verify-the-results-on-cpu) · [Run a checkpoint](#run-a-checkpoint-in-isaac-gym)

## Play one episode

On Ubuntu 22.04, install the CPU renderer and clone the repository once.

```sh
sudo apt install git g++ fonts-dejavu-core python3-numpy python3-scipy python3-pil
git clone https://github.com/Halflife950/orca-dexterous-manipulation.git
cd orca-dexterous-manipulation
```

Choose one command. Each renders a single recorded episode from the archived body poses and opens the GIF in your browser.

| Episode | Command | What to watch |
| --- | --- | --- |
| X · world-axis +45° hold | `python3 scripts/replay_one.py x` | The sustained-hold policy from the right panel of Movie 1. The orientation error stays below 0.1 rad throughout the final 5 s. |
| Z · palm-relative full turn | `python3 scripts/replay_one.py z` | Movie 2. The first supported +360° window ends at 19.8 s. The cube stays in the hand through 25 s. |

X plays at real time and Z at 2.5×. The terminal prints the output path. On a server, use `python3 scripts/replay_one.py z --no-open --output /tmp/orca-z.gif` to save the animation. To compute a new trajectory with the trained policy, use [GPU inference](#run-a-checkpoint-in-isaac-gym).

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

## Run a checkpoint in Isaac Gym

The single-environment inference path uses Linux x86-64, an NVIDIA GPU with a CUDA 12.1-compatible driver, and the legacy Isaac Gym Preview 4 SDK. The SDK requires Python 3.8. The commands below assume Ubuntu 22.04 and Conda. Download Preview 4 from NVIDIA and extract the archive, then set `ISAACGYM_SDK` to the directory containing `python/isaacgym`. [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym) · [Runtime versions](evidence/runtime.json)

```sh
sudo apt install git g++ fonts-dejavu-core libeigen3-dev libfcl-dev libccd-dev libgl1
conda create -y -n orca-replay python=3.8.20 pip
conda activate orca-replay
export ISAACGYM_SDK=/absolute/path/to/isaacgym
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$ISAACGYM_SDK/python${PYTHONPATH:+:$PYTHONPATH}"

python -m pip install pip==25.0.1 setuptools==75.1.0 wheel
python -m pip install numpy==1.23.5 scipy==1.10.1 Pillow==10.4.0 torch==2.4.1 torchvision==0.19.1
git clone https://github.com/isaac-sim/IsaacGymEnvs.git ../IsaacGymEnvs
git -C ../IsaacGymEnvs checkout aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3
python -m pip install rl-games==1.6.5 hydra-core==1.3.6 omegaconf==2.3.1 ninja==1.13.0 imageio -e ../IsaacGymEnvs
```

From the repository root, run either command. In a new shell, activate `orca-replay` and repeat the three `export` lines above.

```sh
python scripts/replay_one.py x --live
python scripts/replay_one.py z --live
```

Each command loads the released checkpoint, starts one GPU PhysX environment at the example's initial cube orientation and renders that rollout. The terminal reports the final-five-second hold for X, or the supported +360° window criterion and 25 s retention for Z. Contact dynamics can differ from the original batched evaluation. The recorded playback above reproduces the published motion.

### Evaluate all starts

The batch scripts use the same simulator environment. Y and Z scoring use `/usr/bin/python3` with NumPy and SciPy by default. Run `export ORCA_SCORE_PYTHON="$CONDA_PREFIX/bin/python"` to score with the simulator environment. [Training instructions](methods/README.md) · [Checkpoints](policies/)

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

[Report source, figures and build instructions](paper/README.md) · [Extended abstract with the full-turn analysis](paper/abstract.txt) · [中文技术总结](paper/technical_summary_zh.md) · [Evidence index](evidence/README.md) · [Simulator source notices](methods/orca_reversal/simulator/)

The next proposed experiment examines braking a rotating cube at a specified orientation, with overshoot, time within tolerance and drops as endpoints.
