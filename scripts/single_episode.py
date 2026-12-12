"""Run a deterministic actor from the published example's initial cube orientation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods"
SPIN = METHODS / "experiments/inhand_z_spin"


def simulate(axis):
    simulator = "orca_reversal/simulator" if axis == "x" else "experiments/forearm_rotation/simulator"
    sys.path[:0] = [str(METHODS / simulator), str(METHODS)]
    import evaluate_orca as replay  # Imports Isaac Gym before PyTorch.
    import numpy as np
    from omegaconf import OmegaConf

    torch = replay.torch
    torch.set_num_threads(1)
    if axis == "x":
        cfg = OmegaConf.load(METHODS / "orca_reversal/model/config.yaml")
        cfg.num_envs, cfg.pipeline = 1, "gpu"
        cfg.sim_device = cfg.rl_device = "cuda:0"
        config = OmegaConf.to_container(cfg, resolve=True)
        replay.set_seed(731407, torch_deterministic=True)
        env = replay.ReplayHand(config["task"], "cuda:0", "cuda:0", -1, True, False, False)
        with np.load(ROOT / "evidence/replay_examples/x.npz") as example:
            start = example["initial_xyzw"].reshape(1, 4)
        env.initial_quats = torch.tensor(start, device=env.device)
    else:
        sys.path.insert(0, str(SPIN / "aero_transfer"))
        import transfer

        config = transfer.config(990037, 1)
        config["task"]["sim"]["physx"]["contact_collection"] = 2
        replay.set_seed(999211, torch_deterministic=True)
        env = transfer.make(config)
        start = transfer.spin.starts(999223)[59:60]
        env.test_quats = torch.tensor(start, device=env.device)
        net = transfer.gymtorch.wrap_tensor(env.gym.acquire_net_contact_force_tensor(env.sim)).view(1, -1, 3)
        nominal = transfer.PIVOT + transfer.TILT.apply(np.array([.06, -.17, .57]) - transfer.PIVOT)
        forces, alive = [], []
        env.reset_buf.fill_(True)
        env.reset_goal_buf.fill_(True)

    actor, _ = replay.player_from_checkpoint(config["train"]["params"], env,
                                             ROOT / f"policies/{axis}.pth", env.device)
    handle = env.gym.find_actor_handle(env.envs[0], "hand")
    names = list(env.gym.get_actor_rigid_body_names(env.envs[0], handle)) + ["object"]
    obs = env.reset()
    poses, errors = [], []
    limit = 600 if axis == "x" else 500
    with torch.inference_mode():
        for i in range(limit):
            pose = env.rigid_body_states[0, :len(names), :7].clone()
            pose[-1] = env.object_pose[0]
            poses.append(pose.cpu().numpy())
            if axis == "x":
                errors.append(replay.angle_error(env.object_rot, env.goal_rot).item())
            dropped = bool(env.dropped_buf.item())
            if axis == "z":
                env.gym.refresh_net_contact_force_tensor(env.sim)
                forces.append(net[0, :len(names)].norm(dim=-1).cpu().numpy())
                distance = (env.object_pos - env.object_init_states[:, :3]).norm().item()
                dropped = dropped or distance > .20 or pose[-1, 2].item() < nominal[2] - .10
                alive.append(not dropped)
            if dropped or i == limit - 1:
                break
            env.reset_buf.fill_(False)
            env.reset_goal_buf.fill_(False)
            action = actor.get_action(obs["obs"], is_deterministic=True).reshape(1, -1)
            obs, _, _, _ = env.step(action)
    data = dict(names=names, poses=np.stack(poses), dt=float(env.control_dt))
    if axis == "x":
        data["error"] = np.array(errors)
        held = not dropped and len(errors) == limit and (data["error"][-301:] < .1).all()
        print(f"Live X | final 5 s within 0.1 rad: {bool(held)}", flush=True)
    else:
        score_spin(data, np.stack(forces), np.array(alive))
    return data


def score_spin(data, forces, alive):
    import os
    import subprocess
    from tempfile import TemporaryDirectory

    import numpy as np
    from scipy.spatial.transform import Rotation
    from score_full_turn import supported_turns

    # Use the same collision-hull distances, body forces and six-sample window as the batch scorer.
    source = METHODS / "experiments/forearm_ppo_pair/support_audit/gap.cpp"
    with TemporaryDirectory() as build:
        library = Path(build) / "gap.so"
        subprocess.run(["g++", "-std=c++14", "-O3", "-shared", "-fPIC", "-I/usr/include/eigen3",
                        str(source), "-lfcl", "-lccd", "-o", str(library)], check=True)
        os.environ["ORCA_GAP_LIBRARY"] = str(library)
        sys.path.insert(0, str(SPIN))
        import score

        poses = data["poses"]
        palm = Rotation.from_quat(poses[:, data["names"].index("right_palm"), 3:])
        cube = Rotation.from_quat(poses[:, -1, 3:])
        angles = (np.column_stack(score.angles(palm.inv() * cube, palm[0].inv().apply([0, 0, 1])))
                  if len(poses) > 1 else np.zeros((1, 3)))
        data["angle"] = angles[:, 0]
        bits, shell = score.contact_evidence(poses, forces, data["names"])
        series = dict(angles=angles.astype(np.float32)[:, None, :], live=alive[:, None],
                      bits=bits[:, None], shell=shell[:, None])
        turned = len(poses) >= 6 and supported_turns(series, 360)[0]
        retained = len(poses) == 500 and alive[-1]
        print(f"Live Z | supported +360°: {bool(turned)} | retained through 25 s: {bool(retained)}", flush=True)
