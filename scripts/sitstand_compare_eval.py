"""Measure rises of one or more sit/stand policies (.pt or .onnx) and write one JSON.

    uv run scripts/sitstand_compare_eval.py /vault/sitstand/B/*/model_*.pt sitstand.onnx --out eval.json

Every policy sits for 1.8 s, then gets 4 s of stand command with a level head
command, once per environment. Every policy gets a new environment with the same seed,
so its result does not depend on which others are listed.

Conditions:
  calm    no randomization and no pushes
  fixed   randomization at --iteration; every rise is kicked at 0.30 s, half of
          them by 2 rad/s nose-down and half by 0.2 m/s forward
  random  randomization and the random kicks of the training recipe at --iteration

Metrics (rates are fractions of all rises, including those that fell before it):
  folded        neck_pitch averages below -60 deg from 3 to 4 s after the command,
                whether or not the duck stands, so it can exceed stood
  head_contact  the head touches the floor for over half of that second
  stood         at 4 s the trunk is above 95 mm and pitched less than 20 deg;
                a duck propped on its folded head counts, so read clean_stand too
  clean_stand   stood, without folded and without head_contact
  dive          neck_pitch goes below -120 deg within 1 s
  fell_before   pitched 45 deg or more when the stand command starts
  lean_deg      largest forward pitch within 1 s: median and 90th percentile
  neck_command_deg  lowest neck_pitch target within 1 s: median, worst-tenth
                    threshold (p10) and overall minimum
  neck_rest_deg median neck_pitch from 3 to 4 s
  nan_resets    rises interrupted by a NaN reset; their numbers are not valid
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

# The recipe reads these on import. All policies are measured in the same full environment.
for _name in ('TARGET_LIMIT_PENALTY', 'RISE_TIP', 'ZERO_OFFSET', 'RISE_HEAD_PENALTY',
              'STAND_HEAD_PENALTY', 'HEAD_CONTACT_PENALTY'):
    os.environ[f'SITSTAND_{_name}'] = '1'

import numpy as np
import torch
import warp as wp

wp.config.quiet = True

import mjlab.tasks  # noqa: E402,F401  registers the tasks
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402

TASK = 'Mjlab-SitStand-Flat-Wonderduck'
CONDITIONS = ('calm', 'fixed', 'random')
SIT_STEPS, RISE_STEPS, KICK_STEP = 90, 200, 15  # 20 ms each
FIRST_SECOND, REST = slice(0, 50), slice(150, 200)
NECK = 'neck_pitch'
NORMALIZER_EPS = 1e-2  # rsl_rl EmpiricalNormalization divides by std + eps


def load_policy(path, device):
    if path.suffix == '.onnx':
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        name = session.get_inputs()[0].name  # exported with a fixed batch of one
        return lambda obs: torch.from_numpy(np.concatenate(
            [session.run(None, {name: row[None]})[0] for row in obs.cpu().numpy().astype(np.float32)])).to(device)
    actor = torch.load(path, map_location=device, weights_only=False)['actor_state_dict']
    layers = sorted({int(key.split('.')[1]) for key in actor if key.startswith('mlp.')})

    def policy(obs):
        x = (obs - actor['obs_normalizer._mean']) / (actor['obs_normalizer._std'] + NORMALIZER_EPS)
        for layer in layers:
            x = x @ actor[f'mlp.{layer}.weight'].T + actor[f'mlp.{layer}.bias']
            if layer != layers[-1]:
                x = torch.nn.functional.elu(x)
        return x
    return policy


def make_env(condition, rises, seed, device):
    cfg = load_env_cfg(TASK)
    cfg.seed = seed
    cfg.scene.num_envs = cfg.scene.terrain.num_envs = rises
    cfg.events['set_ground_state'].params.update(sitting_prob=1.0, standing_prob=0.0)
    events, curricula = ['seated_head_jerk'], ['seated_head_jerk_prob']
    if condition != 'random':
        events += ['rise_forward_tip']
        curricula += ['rise_forward_tip_range']
    if condition == 'calm':
        events += ['randomize_com', 'randomize_head_com', 'randomize_armature', 'randomize_mass_inertia',
                   'randomize_joint_friction', 'sagittal_zero_offset', 'encoder_bias']
        curricula += ['com_range', 'head_com_range', 'sagittal_zero_offset_range']
        for name in ('base_ang_vel', 'projected_gravity'):
            cfg.observations['actor'].terms[name].params['max_angle_deg'] = 0.0
    for name in events:
        del cfg.events[name]
    for name in curricula:
        del cfg.curriculum[name]
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def kick(robot):
    """Even environments get a pitch rate, odd ones a forward speed, both in the trunk frame."""
    quat, velocity = robot.data.root_link_quat_w, robot.data.root_link_vel_w.clone()
    even = torch.arange(len(quat), device=quat.device) % 2 == 0
    linear, angular = torch.zeros_like(velocity[:, :3]), torch.zeros_like(velocity[:, :3])
    linear[~even, 0] = 0.2
    angular[even, 1] = 2.0
    velocity[:, :3] += quat_apply(quat, linear)
    velocity[:, 3:] += quat_apply(quat, angular)
    robot.write_root_link_velocity_to_sim(velocity)


@torch.inference_mode()
def roll_out(env, policy, condition, seed, iteration):
    env.common_step_counter = iteration * 24
    env.reset(seed=seed)
    robot, action = env.scene['robot'], env.action_manager.get_term('joint_pos')
    twist, head = env.command_manager.get_term('twist'), env.command_manager.get_term('head_pose')
    joint, target = robot.joint_names.index(NECK), list(action.target_names).index(NECK)
    record = {name: [] for name in ('neck', 'command', 'pitch', 'height', 'contact')}
    interrupted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for sitting, steps in ((1.0, SIT_STEPS), (0.0, RISE_STEPS)):
        for step in range(steps):
            twist.vel_command_b[:] = 0.0
            twist.vel_command_b[:, 0] = sitting
            head._command[:] = 0.0
            twist.time_left[:] = head.time_left[:] = 99.0
            if step == 0:  # show the policy the new command at once
                obs = env.observation_manager.compute(update_history=False)
            actions = policy(obs['actor'])
            if condition == 'fixed' and not sitting and step == KICK_STEP:
                kick(robot)
            obs, _, terminated, truncated, _ = env.step(actions)
            interrupted |= terminated | truncated
            if not sitting:
                gravity = robot.data.projected_gravity_b
                targets = action.raw_action * action.scale + action.offset
                record['neck'].append(torch.rad2deg(robot.data.joint_pos[:, joint]))
                record['command'].append(torch.rad2deg(targets[:, target]))
                record['pitch'].append(torch.rad2deg(torch.atan2(gravity[:, 0], -gravity[:, 2])))
                record['height'].append(robot.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2])
                record['contact'].append((env.scene['head_ground_contact'].data.found > 0).any(dim=1).float())
    return {name: torch.stack(values).cpu() for name, values in record.items()}, interrupted.cpu()


def summarize(record, interrupted):
    neck, pitch = record['neck'], record['pitch']
    folded = neck[REST].mean(0) < -60
    contact = record['contact'][REST].mean(0) > 0.5
    stood = (record['height'][-1] > 0.095) & (pitch[-1].abs() < 20)
    lean, command = pitch[FIRST_SECOND].amax(0), record['command'][FIRST_SECOND].amin(0)

    def rate(mask):
        return round(float(mask.float().mean()), 4)

    def quantile(values, q):
        return round(float(values.quantile(q)), 1)

    return {
        'rises': neck.shape[1],
        'folded': rate(folded),
        'head_contact': rate(contact),
        'stood': rate(stood),
        'clean_stand': rate(stood & ~folded & ~contact),
        'dive': rate(neck[FIRST_SECOND].amin(0) < -120),
        'fell_before': rate(pitch[0].abs() >= 45),
        'lean_deg': {'median': quantile(lean, 0.5), 'p90': quantile(lean, 0.9)},
        'neck_command_deg': {'median': quantile(command, 0.5), 'p10': quantile(command, 0.1),
                             'min': quantile(command, 0.0)},
        'neck_rest_deg': quantile(neck[REST].mean(0), 0.5),
        'nan_resets': int(interrupted.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('policies', type=Path, nargs='+', help='.pt or .onnx')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument('--rises', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--iteration', type=int, default=5600,
                        help='curriculum position of the randomization and kicks (default: 5600, full strength)')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
    policies = {str(path): load_policy(path, args.device) for path in args.policies}
    report = {'device': args.device, 'rises': args.rises, 'seed': args.seed, 'iteration': args.iteration,
              'policies': {path: {} for path in policies}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for condition in args.conditions:
        for path, policy in policies.items():
            began = time.time()
            # A fresh environment each time: some state survives env.reset().
            env = make_env(condition, args.rises, args.seed, args.device)
            result = summarize(*roll_out(env, policy, condition, args.seed, args.iteration))
            env.close()
            # Reference cycles keep a closed environment alive, about 4 GB each at 64 rises.
            del env
            gc.collect()
            report['policies'][path][condition] = result
            args.out.write_text(json.dumps(report, indent=2))
            print(f'{condition} {path} ({time.time() - began:.0f} s)', flush=True)

    print('\ncondition | folded | head contact | stood | clean | dive | fell before | lean | neck command p10 / min')
    for path, results in report['policies'].items():
        print(path)
        for condition, r in results.items():
            rates = ' | '.join(f'{r[key]:4.0%}' for key in
                               ('folded', 'head_contact', 'stood', 'clean_stand', 'dive', 'fell_before'))
            command = r['neck_command_deg']
            print(f"  {condition:6s} | {rates} | {r['lean_deg']['median']:5.1f} | {command['p10']:.0f} / {command['min']:.0f}"
                  + (f"  ({r['nan_resets']} NaN resets)" if r['nan_resets'] else ''))
    print(f'\nWrote {args.out}')


if __name__ == '__main__':
    main()
