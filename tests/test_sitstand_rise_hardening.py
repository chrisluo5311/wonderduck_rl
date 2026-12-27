"""WonderDuck sit/stand rise hardening: config wiring, ablation switches, term semantics."""

import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from mjlab_microduck.wonderduck.tasks import sitstand_rise_hardening as hardening
from mjlab_microduck.wonderduck.tasks import sitstand_terms as terms
from mjlab_microduck.wonderduck.tasks.wonderduck_sitstand_env_cfg import make_sitstand_config

SWITCHES = {
    "SITSTAND_TARGET_LIMIT_PENALTY": {"head_target_over_limit", "leg_target_over_limit",
                                      "head_target_over_limit_weight", "leg_target_over_limit_weight"},
    "SITSTAND_RISE_TIP": {"rise_forward_tip", "rise_forward_tip_range"},
    "SITSTAND_ZERO_OFFSET": {"sagittal_zero_offset", "sagittal_zero_offset_range"},
    "SITSTAND_RISE_HEAD_PENALTY": {"rise_head_excursion", "rise_head_excursion_weight"},
    "SITSTAND_STAND_HEAD_PENALTY": {"stand_head_error", "stand_head_error_weight"},
    "SITSTAND_HEAD_CONTACT_PENALTY": {"stand_head_contact", "stand_head_contact_weight"},
}


def _names(cfg):
    return {*cfg.rewards, *cfg.events, *cfg.curriculum}


@pytest.mark.parametrize("off", [*SWITCHES, "all"])
def test_each_switch_removes_only_its_terms(off):
    disabled = set(SWITCHES) if off == "all" else {off}
    code = ("import json; from mjlab_microduck.wonderduck.tasks.wonderduck_sitstand_env_cfg import "
            "make_sitstand_config as m; c = m()[0]; "
            "print('NAMES' + json.dumps([*c.rewards, *c.events, *c.curriculum]))")
    env = {**os.environ, **{name: "0" if name in disabled else "1" for name in SWITCHES}}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    names = set(json.loads(out.split("NAMES", 1)[1].splitlines()[0]))
    added = set().union(*SWITCHES.values())
    assert names & added == added - set().union(*(SWITCHES[name] for name in disabled))


def test_costs_are_negative_and_ramps_start_gently():
    cfg, _ = make_sitstand_config()
    for name in ("head_target_over_limit", "leg_target_over_limit", "rise_head_excursion",
                 "stand_head_error", "stand_head_contact"):
        weights = [stage["weight"] for stage in cfg.curriculum[f"{name}_weight"].params["weight_stages"]]
        assert cfg.rewards[name].weight == weights[0] and weights[-1] < 0
        assert weights == sorted(weights, reverse=True)
    tip = cfg.events["rise_forward_tip"].params
    assert tip["prob"] == 0.0 and tip["pitch_rate_range"] == (0.0, 0.0)
    last = cfg.curriculum["rise_forward_tip_range"].params["param_stages"][-1]["params"]
    assert last["prob"] > 0 and last["pitch_rate_range"][1] >= 2.0 and last["forward_speed_range"][1] >= 0.2
    assert cfg.events["sagittal_zero_offset"].params["bias_range"] == cfg.events["encoder_bias"].params["bias_range"]


NAMES = ["neck_pitch", "head_pitch"]


def _env(targets, flag=0.0, alpha=0.5, yaw=0.0):
    n = len(targets)
    quat = torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]).repeat(n, 1)
    written = {}
    asset = SimpleNamespace(
        data=SimpleNamespace(default_joint_pos=torch.zeros(n, 2), root_link_quat_w=quat,
                             joint_pos_limits=torch.tensor([[[-2.0, 1.0], [-1.0, 1.0]]]).repeat(n, 1, 1),
                             root_link_vel_w=torch.zeros(n, 6)),
        write_root_link_velocity_to_sim=lambda v, env_ids: written.update(vel=v, ids=env_ids))
    action = SimpleNamespace(target_names=NAMES, target_ids=torch.arange(2), scale=1.0, offset=0.0,
                             raw_action=torch.tensor(targets), cfg=SimpleNamespace(entity_name="robot"))
    commands = {"twist": torch.tensor([[flag, 0.0, 0.0]]).repeat(n, 1), "head_pose": torch.zeros(n, 4)}
    alpha = torch.as_tensor(alpha, dtype=torch.float).expand(n)
    return SimpleNamespace(
        device="cpu", scene={"robot": asset}, written=written,
        action_manager=SimpleNamespace(get_term=lambda _: action),
        command_manager=SimpleNamespace(get_command=commands.get, get_term=lambda _: SimpleNamespace(alpha=alpha)))


def test_over_limit_cost_reads_the_unclamped_target():
    env = _env([[-2.8, 0.0], [-2.04, 0.0], [0.0, 1.55]])
    cost = terms.target_over_limit_cost(env, NAMES, margin=0.05)
    assert torch.allclose(cost, torch.tensor([0.75, 0.0, 0.5]), atol=1e-5)
    # Column selection follows the joint name, not the position in the list.
    assert terms.target_over_limit_cost(env, ["head_pitch"], margin=0.05)[0] == 0


def test_head_excursion_only_costs_during_the_rise():
    params = dict(joint_names=NAMES, command_indices=[0, 1], deadband=0.5)
    assert torch.allclose(terms.rise_head_excursion_cost(_env([[-2.0, 0.4]]), **params), torch.tensor([1.5]))
    assert terms.rise_head_excursion_cost(_env([[-2.0, 0.0]], flag=1.0), **params) == 0
    assert terms.rise_head_excursion_cost(_env([[-2.0, 0.0]], alpha=0.0), **params) == 0


def test_stand_head_error_outlasts_the_ramp(monkeypatch):
    error = torch.tensor([[-2.7, 0.1, 0.0, 0.0]])
    monkeypatch.setattr(terms.posture, "head_pose_error", lambda *_: error)
    # alpha 0 = the ramp is over; the older rise term is zero there.
    assert torch.allclose(terms.standing_head_error_cost(_env([[0.0, 0.0]], alpha=0.0), 0.2), torch.tensor([2.5]))
    assert terms.standing_head_error_cost(_env([[0.0, 0.0]], flag=1.0), 0.2) == 0


def test_head_contact_only_costs_under_a_stand_command():
    for flag, expected in ((0.0, [1.0, 0.0]), (1.0, [0.0, 0.0])):
        env = _env([[0.0, 0.0]] * 2, flag=flag)
        env.scene["head"] = SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[0, 2, 0], [0, 0, 0]])))
        assert terms.standing_head_contact_cost(env, "head").tolist() == expected


def test_tip_is_forward_in_the_trunk_frame_and_only_while_rising():
    torch.manual_seed(0)
    n = 400
    alpha = torch.where(torch.arange(n) % 2 == 0, 0.5, 0.95)
    env = _env([[0.0, 0.0]] * n, alpha=alpha, yaw=math.pi / 2)  # facing world +y
    params = dict(prob=1.0, pitch_rate_range=(2.0, 2.0), forward_speed_range=(0.2, 0.2),
                  backward_frac=0.0, alpha_window=hardening.RISE_TIP_ALPHA_WINDOW)
    terms.rise_forward_tip(env, torch.arange(n), **params)
    vel, ids = env.written["vel"], env.written["ids"]
    assert (ids % 2 == 0).all() and len(ids) == n // 2
    pitched = vel[:, 3].abs() > 1
    assert 0.3 < pitched.float().mean() < 0.7
    # Trunk +y (nose down) is world -x here; trunk +x (forward) is world +y.
    assert torch.allclose(vel[pitched], torch.tensor([0.0, 0, 0, -2, 0, 0]), atol=1e-5)
    assert torch.allclose(vel[~pitched], torch.tensor([0.0, 0.2, 0, 0, 0, 0]), atol=1e-5)
    seated = _env([[0.0, 0.0]] * 4, flag=1.0)
    terms.rise_forward_tip(seated, torch.arange(4), **params)
    assert not seated.written
