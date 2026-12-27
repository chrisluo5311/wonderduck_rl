"""Rise hardening for the wonderduck sit/stand recipe (draft).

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
from mjlab.sensor import ContactMatch, ContactSensorCfg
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


# 2. Kick the trunk forward during the rise. In simulation 2 rad/s or 0.2 m/s
# reproduces the head dive; the final ranges go slightly past both. The event may
# fire several times per rise, so PROB is per firing: about half of the rises
# stay undisturbed. The window is 0.1-0.8 s after the stand command.
ENABLE_RISE_TIP = _switch('SITSTAND_RISE_TIP')
RISE_TIP_INTERVAL_S = (0.1, 0.3)
RISE_TIP_PROB = 0.2
RISE_TIP_BACKWARD_FRAC = 0.2
RISE_TIP_ALPHA_WINDOW = (0.2, 0.9)
# (iteration, max pitch rate in rad/s, max forward speed in m/s)
RISE_TIP_STAGES = ((0, 0.0, 0.0), (3000, 1.0, 0.1), (4000, 1.75, 0.175), (5000, 2.5, 0.25))


def add_rise_tip(env):
    stages = [(iteration, {'prob': RISE_TIP_PROB if rate else 0.0, 'pitch_rate_range': (0.0, rate),
                           'forward_speed_range': (0.0, speed)}) for iteration, rate, speed in RISE_TIP_STAGES]
    env.events['rise_forward_tip'] = EventTermCfg(
        func=terms.rise_forward_tip, mode='interval', interval_range_s=RISE_TIP_INTERVAL_S,
        params={**stages[0][1], 'backward_frac': RISE_TIP_BACKWARD_FRAC, 'alpha_window': RISE_TIP_ALPHA_WINDOW})
    env.curriculum['rise_forward_tip_range'] = CurriculumTermCfg(func=mdp.event_param_curriculum, params={
        'event_name': 'rise_forward_tip', 'param_stages': _stages('params', *stages)})


# 3. Widen the zero offset of the sagittal leg joints. mjlab applies encoder_bias to
# both the observation and the position target, so it is a true servo zero offset.
# At 0.08 rad (4.6 deg) the factory policy leans up to about 11 deg at 0.5 s into
# the rise. The recipe's startup event keeps covering the other joints.
ENABLE_ZERO_OFFSET = _switch('SITSTAND_ZERO_OFFSET')
ZERO_OFFSET_STAGES = ((0, 0.015), (2000, 0.03), (3000, 0.05), (4000, 0.08))


def add_zero_offset(env):
    stages = [(iteration, {'bias_range': (-bias, bias)}) for iteration, bias in ZERO_OFFSET_STAGES]
    env.events['sagittal_zero_offset'] = EventTermCfg(func=dr.encoder_bias, mode='reset', params={
        'asset_cfg': SceneEntityCfg('robot', joint_names=SAGITTAL_JOINTS), **stages[0][1]})
    env.curriculum['sagittal_zero_offset_range'] = CurriculumTermCfg(func=mdp.event_param_curriculum, params={
        'event_name': 'sagittal_zero_offset', 'param_stages': _stages('params', *stages)})


# 4. Keep the head near its command during the rise. The limit penalty alone still
# allows a dive to -130 deg. The deadband leaves about 29 deg for balancing, and the
# weight starts at zero so that it cannot discourage discovering the rise.
ENABLE_RISE_HEAD_PENALTY = _switch('SITSTAND_RISE_HEAD_PENALTY')
RISE_HEAD_DEADBAND = 0.5
RISE_HEAD_WEIGHTS = ((0, 0.0), (2000, -0.5), (3000, -1.0))


def add_rise_head_penalty(env):
    env.rewards['rise_head_excursion'] = RewardTermCfg(func=terms.rise_head_excursion_cost, weight=0.0, params={
        'joint_names': HEAD_JOINTS[:2], 'command_indices': [0, 1], 'deadband': RISE_HEAD_DEADBAND})
    _weight_ramp(env, 'rise_head_excursion', *RISE_HEAD_WEIGHTS)


# 5. Price the head error for as long as standing is commanded. In the first 6000
# iteration run the policy folded the neck to -130 deg and stood on feet plus head
# from iteration 1000 at the latest. Change 4 missed it: it only covers the
# one-second ramp and only starts at iteration 2000. This one starts at iteration 0.
ENABLE_STAND_HEAD_PENALTY = _switch('SITSTAND_STAND_HEAD_PENALTY')
STAND_HEAD_DEADBAND = 0.2
STAND_HEAD_WEIGHTS = ((0, -1.0),)


def add_stand_head_penalty(env):
    env.rewards['stand_head_error'] = RewardTermCfg(func=terms.standing_head_error_cost, weight=0.0, params={
        'deadband': STAND_HEAD_DEADBAND})
    _weight_ramp(env, 'stand_head_error', *STAND_HEAD_WEIGHTS)


# 6. Price the head touching the floor while standing is commanded, so that it
# cannot serve as a third foot. Sitting is not affected. The first weight is lower
# because early attempts to rise fall on the head.
ENABLE_HEAD_CONTACT_PENALTY = _switch('SITSTAND_HEAD_CONTACT_PENALTY')
HEAD_CONTACT_GEOMS = ('head_roll_ground_collision', 'head_bottom_ground_collision', 'mouth_ground_collision')
HEAD_CONTACT_WEIGHTS = ((0, -1.5), (1500, -3.0))


def add_head_contact_penalty(env):
    env.scene.sensors = (*env.scene.sensors, ContactSensorCfg(
        name='head_ground_contact',
        primary=ContactMatch(mode='geom', pattern=HEAD_CONTACT_GEOMS, entity='robot'),
        secondary=ContactMatch(mode='body', pattern='terrain'),
        fields=('found',), reduce='none', num_slots=1))
    env.rewards['stand_head_contact'] = RewardTermCfg(func=terms.standing_head_contact_cost, weight=0.0, params={
        'sensor_name': 'head_ground_contact'})
    _weight_ramp(env, 'stand_head_contact', *HEAD_CONTACT_WEIGHTS)


def add_rise_hardening(env):
    if ENABLE_TARGET_LIMIT_PENALTY:
        add_target_limit_penalty(env)
    if ENABLE_RISE_TIP:
        add_rise_tip(env)
    if ENABLE_ZERO_OFFSET:
        add_zero_offset(env)
    if ENABLE_RISE_HEAD_PENALTY:
        add_rise_head_penalty(env)
    if ENABLE_STAND_HEAD_PENALTY:
        add_stand_head_penalty(env)
    if ENABLE_HEAD_CONTACT_PENALTY:
        add_head_contact_penalty(env)
