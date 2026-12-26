"""Rise hardening for the wonderduck sit/stand recipe (draft, not trained yet).

On the real robot the factory policy leans 7-8.5 deg forward about 0.5 s into the
rise and answers with a neck_pitch target far below its -130 deg limit, so the
head dives. Every change below has its own switch: set the variable to 0 when
launching ``train`` to ablate it. All switches at 0 give the original recipe.

Every ramp ends by iteration 5000. The recipe starts shrinking the exploration
noise at iteration 6000, so new disturbances have to be in place before that.
"""

import os

import mjlab.envs.mdp.dr as dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab_microduck.tasks import mdp
from . import sitstand_terms as terms


def _switch(name):
    value = os.environ.get(name, '1')
    if value not in ('0', '1'):
        raise ValueError(f'{name} must be 0 or 1')
    return value == '1'


STEPS_PER_ITERATION = 24
HEAD_JOINTS = ('neck_pitch', 'head_pitch', 'head_yaw', 'head_roll')
LEG_JOINTS = tuple(f'{side}_{joint}' for side in ('left', 'right')
                   for joint in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ankle'))
SAGITTAL_JOINTS = tuple(name for name in LEG_JOINTS if name.endswith(('hip_pitch', 'knee', 'ankle')))


def _stages(key, *stages):
    return [{'step': iteration * STEPS_PER_ITERATION, key: value} for iteration, value in stages]


def _weight_ramp(env, reward_name, *stages):
    env.rewards[reward_name].weight = stages[0][1]
    env.curriculum[f'{reward_name}_weight'] = CurriculumTermCfg(func=mdp.reward_weight, params={
        'reward_name': reward_name, 'weight_stages': _stages('weight', *stages)})


# 1. Price targets commanded beyond the joint limits. The legs keep a margin: the
# factory policy over-drives hip roll and knee by 0.5-0.9 rad even in clean rises,
# because the low-gain servos need a target offset to produce torque. Weights start
# small, since the initial exploration noise (std 1 rad) breaks the limits by itself.
ENABLE_TARGET_LIMIT_PENALTY = _switch('SITSTAND_TARGET_LIMIT_PENALTY')
HEAD_LIMIT_MARGIN = 0.05
LEG_LIMIT_MARGIN = 0.3
HEAD_LIMIT_WEIGHTS = ((0, -0.25), (1000, -1.0), (2000, -2.0), (3000, -4.0))
LEG_LIMIT_WEIGHTS = ((0, -0.1), (1000, -0.25), (2000, -0.5))


def add_target_limit_penalty(env):
    for name, joints, margin, weights in (
            ('head_target_over_limit', HEAD_JOINTS, HEAD_LIMIT_MARGIN, HEAD_LIMIT_WEIGHTS),
            ('leg_target_over_limit', LEG_JOINTS, LEG_LIMIT_MARGIN, LEG_LIMIT_WEIGHTS)):
        env.rewards[name] = RewardTermCfg(func=terms.target_over_limit_cost, weight=0.0, params={
            'joint_names': joints, 'margin': margin})
        _weight_ramp(env, name, *weights)


def add_rise_hardening(env):
    if ENABLE_TARGET_LIMIT_PENALTY:
        add_target_limit_penalty(env)
