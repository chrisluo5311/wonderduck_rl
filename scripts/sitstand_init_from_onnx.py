"""Build a sit/stand training checkpoint whose actor comes from an exported ONNX.

    uv run scripts/sitstand_init_from_onnx.py --onnx sitstand.onnx --template model_1000.pt --out init.pt
    uv run train Mjlab-SitStand-Flat-Wonderduck --init-checkpoint init.pt

An ONNX holds only the actor and its observation normalizer. The critic, iteration
and curriculum clock come from the template, a checkpoint of the same task. Use
--iteration to place the curricula elsewhere, e.g. 5000 for the strongest kicks.
The optimizer moments are cleared because they belong to the template's actor.
"""

import argparse

import onnx
import torch
from onnx import numpy_helper

NORMALIZER_EPS = 1e-2  # rsl_rl EmpiricalNormalization divides by std + eps
STEPS_PER_ITERATION = 24


def build(onnx_path, template_path, std=0.15, iteration=None):
    graph = onnx.load(onnx_path).graph
    arrays = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy()) for item in graph.initializer}
    divisor = next(arrays[name] for node in graph.node if node.op_type == 'Div' for name in node.input if name in arrays)
    checkpoint = torch.load(template_path, map_location='cpu', weights_only=False)
    actor = checkpoint['actor_state_dict']
    for name in actor:
        if name.startswith('mlp.') or name == 'obs_normalizer._mean':
            if arrays[name].shape != actor[name].shape:
                raise ValueError(f'{name}: the ONNX and the template have different network shapes')
            actor[name] = arrays[name].to(actor[name].dtype)
    actor['obs_normalizer._std'] = divisor - NORMALIZER_EPS
    actor['obs_normalizer._var'] = (divisor - NORMALIZER_EPS).square()
    actor['distribution.std_param'] = torch.full_like(actor['distribution.std_param'], std)
    checkpoint['optimizer_state_dict']['state'] = {}
    if iteration is not None:
        # The clock a checkpoint saved after that iteration would hold.
        checkpoint['iter'] = iteration
        checkpoint['infos']['env_state']['common_step_counter'] = (iteration + 1) * STEPS_PER_ITERATION
    return checkpoint


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--template', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--std', type=float, default=0.15, help='initial exploration noise in rad')
    parser.add_argument('--iteration', type=int, help='curriculum position (default: that of the template)')
    args = parser.parse_args()
    torch.save(build(args.onnx, args.template, args.std, args.iteration), args.out)
