"""Script to play a checkpoint if an RL agent from RSL-RL."""
"""
python /home/jianuo/projects/whole_body_tracking/scripts/rsl_rl/play_eval.py --task Tracking-Flat-G1-v0 --num_envs 4  --wandb_path jianuocao0105-nanjing-university/try/jm5yhw29  --headless  --video --video_length 800  --motion_file /home/jianuo/projects/vqvae-ckpt/AMASS_TCD_handMocap_ExperimentDatabase_Walking02_A_poses_150_jpos.npz
"""


import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--motion_file", type=str, default=None, help="Path to the motion file.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import pathlib
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx

def compute_metrics(tracking_data, env_terminated, num_envs):
    if len(tracking_data['joint_pos_robot']) == 0:
        return None
    
    # Convert lists to tensors
    all_joint_pos_robot = torch.stack(tracking_data['joint_pos_robot'])
    all_joint_pos_target = torch.stack(tracking_data['joint_pos_target'])
    all_body_pos_robot = torch.stack(tracking_data['body_pos_robot'])
    all_body_pos_target = torch.stack(tracking_data['body_pos_target'])
    all_body_vel_robot = torch.stack(tracking_data['body_vel_robot'])
    all_body_vel_target = torch.stack(tracking_data['body_vel_target'])
    all_root_pos_robot = torch.stack(tracking_data['root_pos_robot'])
    all_root_pos_target = torch.stack(tracking_data['root_pos_target'])
    all_root_vel_robot = torch.stack(tracking_data['root_vel_robot'])
    all_root_vel_target = torch.stack(tracking_data['root_vel_target'])
        # Success rate: environments that did not terminate
    successful_envs = (env_terminated == 0).sum().item()
    success_rate = (successful_envs / num_envs) * 100
    
    # Joint position error (MPJPE)
    joint_diff = torch.abs(all_joint_pos_robot - all_joint_pos_target)
    mpjpe = torch.mean(joint_diff)
    
    # Global body position error (mm)
    body_pos_errors = torch.norm(all_body_pos_robot - all_body_pos_target, dim=-1)
    g_mpkpe = torch.mean(body_pos_errors) * 1000  # Convert to mm
    
    # Local body position error (relative to root)
    local_body_robot = all_body_pos_robot - all_root_pos_robot.unsqueeze(2)
    local_body_target = all_body_pos_target - all_root_pos_target.unsqueeze(2)
    local_body_errors = torch.norm(local_body_robot - local_body_target, dim=-1)
    l_mpkpe = torch.mean(local_body_errors) * 1000  # Convert to mm
    
    # Velocity errors (mm/frame)
    body_vel_errors = torch.norm(all_body_vel_robot - all_body_vel_target, dim=-1)
    e_vel = torch.mean(body_vel_errors) * 1000  # Convert to mm/frame
    
    # Root velocity errors
    root_vel_errors = torch.norm(all_root_vel_robot - all_root_vel_target, dim=-1)
    root_vel_error = torch.mean(root_vel_errors)
    
    # Root position errors
    root_pos_errors = torch.norm(all_root_pos_robot - all_root_pos_target, dim=-1)
    root_pos_error = torch.mean(root_pos_errors)
    
    metrics = {
        "success_rate_percent": float(success_rate),
        "mpjpe_rad": float(mpjpe),
        "g_mpkpe_mm": float(g_mpkpe),
        "l_mpkpe_mm": float(l_mpkpe),
        "e_vel_mm_per_frame": float(e_vel),
        "root_vel_error_m_per_s": float(root_vel_error),
        "root_pos_error_m": float(root_pos_error),
        "total_timesteps": len(tracking_data['joint_pos_robot']),
        "num_envs": num_envs,
    }
    
    return metrics

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    if args_cli.wandb_path:
        import wandb

        run_path = args_cli.wandb_path

        api = wandb.Api()
        if "model" in args_cli.wandb_path:
            run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
        wandb_run = api.run(run_path)
        # loop over files in the run
        files = [file.name for file in wandb_run.files() if "model" in file.name]
        # files are all model_xxx.pt find the largest filename
        if "model" in args_cli.wandb_path:
            file = args_cli.wandb_path.split("/")[-1]
        else:
            file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))

        wandb_file = wandb_run.file(str(file))
        wandb_file.download("./logs/rsl_rl/12-22-eval", replace=True)

        print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
        resume_path = f"./logs/rsl_rl/12-22-eval/{file}"

        if args_cli.motion_file is not None:
            print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
            env_cfg.commands.motion.motion_file = args_cli.motion_file
        else:
            art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
            if art is None:
                print("[WARN] No model artifact found in the run.")
            else:
                env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")

    else:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    log_dir = os.path.dirname(resume_path)
    print("log_dir:", log_dir)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 2,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    # export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    # export_motion_policy_as_onnx(
    #     env.unwrapped,
    #     ppo_runner.alg.policy,
    #     normalizer=ppo_runner.obs_normalizer,
    #     path=export_model_dir,
    #     filename="policy.onnx",
    # )
    # attach_onnx_metadata(env.unwrapped, args_cli.wandb_path if args_cli.wandb_path else "none", export_model_dir)
    # reset environment
    obs, _ = env.get_observations()
    print("obs.shape:", obs.shape)
    timestep = 0
    # simulate environment
    env_terminated = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    tracking_data = {
        'joint_pos_robot': [],
        'joint_pos_target': [],
        'body_pos_robot': [],
        'body_pos_target': [],
        'body_vel_robot': [],
        'body_vel_target': [],
        'root_pos_robot': [],
        'root_pos_target': [],
        'root_vel_robot': [],
        'root_vel_target': [],
        'root_quat_robot': [],
        'root_quat_target': [],
    }
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs,_, _, _ = env.step(actions)
            if(timestep==0):
                motion_command = env.unwrapped.command_manager.get_term("motion")
                motion_command.time_steps[:] = 0
            else:
                terminated = env.unwrapped.termination_manager.terminated 
                env_terminated = env_terminated | terminated
                print("env_terminated:", env_terminated.sum().item(),"/",env.num_envs)
                joint_pos_robot = motion_command.robot_joint_pos
                joint_pos_target = motion_command.joint_pos
                body_pos_robot = motion_command.robot_body_pos_w
                body_pos_target = motion_command.body_pos_w
                body_vel_robot = motion_command.robot_body_lin_vel_w
                body_vel_target = motion_command.body_lin_vel_w
                root_pos_robot = motion_command.robot_anchor_pos_w
                root_pos_target = motion_command.anchor_pos_w
                root_vel_robot = motion_command.robot_anchor_lin_vel_w
                root_vel_target = motion_command.anchor_lin_vel_w
                root_quat_robot = motion_command.robot_anchor_quat_w
                root_quat_target = motion_command.anchor_quat_w
                tracking_data['joint_pos_robot'].append(joint_pos_robot)
                tracking_data['joint_pos_target'].append(joint_pos_target)
                tracking_data['body_pos_robot'].append(body_pos_robot)
                tracking_data['body_pos_target'].append(body_pos_target)
                tracking_data['body_vel_robot'].append(body_vel_robot)
                tracking_data['body_vel_target'].append(body_vel_target)
                tracking_data['root_pos_robot'].append(root_pos_robot)
                tracking_data['root_pos_target'].append(root_pos_target)
                tracking_data['root_vel_robot'].append(root_vel_robot)
                tracking_data['root_vel_target'].append(root_vel_target)
                tracking_data['root_quat_robot'].append(root_quat_robot)
                tracking_data['root_quat_target'].append(root_quat_target)

        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if(timestep%50==0):
                print("timestep:", timestep,"/",args_cli.video_length)
            if timestep == args_cli.video_length:
                break
    # close the simulator
    metrics = compute_metrics(tracking_data, env_terminated, env.num_envs)
    print("metrics:", metrics)
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
