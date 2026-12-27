"""Train the old and the new sit/stand recipe side by side, one run after another.

    uv run scripts/sitstand_compare_train.py --start scratch \
        --seeds 1 2 3 --num-envs 2048 --iterations 1000 --out /vault/sitstand/B
    uv run scripts/sitstand_compare_train.py --start factory --onnx sitstand.onnx --template model_1000.pt \
        --curriculum-start 5000 --seeds 1 --num-envs 4096 --iterations 1500 --out /vault/sitstand/A

"old" turns off only the two head penalties (SITSTAND_STAND_HEAD_PENALTY and
SITSTAND_HEAD_CONTACT_PENALTY); "new" turns everything on; "contact" is "new"
without SITSTAND_STAND_HEAD_PENALTY. --arms picks which of them to run (default:
old new). All arms of one seed run before the next seed, so stopping early still
leaves complete comparisons.

Each finished run gets <out>/<run>/ with the last checkpoint, params/, train.log
and done.json. A run with done.json is skipped, so repeating the same command
continues where it stopped; an unfinished run starts over. A failed run does not
stop the others: its log and last checkpoint (partial_model_N.pt) are kept, and
the exit code is 1 at the end. Training itself writes to logs/sitstand_compare/.
"""

import argparse
import hashlib
import json
import netrc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TASK = 'Mjlab-SitStand-Flat-Wonderduck'
COMPARED = ('SITSTAND_STAND_HEAD_PENALTY', 'SITSTAND_HEAD_CONTACT_PENALTY')
ARMS = {'old': ('0', '0'), 'new': ('1', '1'), 'contact': ('0', '1')}  # values of COMPARED
SHARED = ('SITSTAND_TARGET_LIMIT_PENALTY', 'SITSTAND_RISE_TIP', 'SITSTAND_ZERO_OFFSET', 'SITSTAND_RISE_HEAD_PENALTY')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--start', choices=('scratch', 'factory'), required=True)
    parser.add_argument('--onnx', type=Path, help='factory actor (needed by --start factory)')
    parser.add_argument('--template', type=Path, help='checkpoint that lends the critic (needed by --start factory)')
    parser.add_argument('--curriculum-start', type=int, metavar='ITERATION',
                        help='curriculum position of the first iteration; factory only (default: that of the template)')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=['old', 'new'], help='default: old new')
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--num-envs', type=int, required=True)
    parser.add_argument('--iterations', type=int, required=True, help='iterations per run, not a total')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timeout-hours', type=float, help='give up on a run after this long (default: never)')
    parser.add_argument('--cpu', action='store_true', help='smoke test without a GPU')
    args = parser.parse_args()
    if args.start == 'factory':
        for name in ('onnx', 'template'):
            path = getattr(args, name)
            if path is None or not path.is_file():
                parser.error(f'--start factory needs --{name} pointing to a file, got {path}')
    elif args.onnx or args.template or args.curriculum_start is not None:
        parser.error('--onnx, --template and --curriculum-start only apply to --start factory')
    for name in ('arms', 'seeds'):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error(f'--{name} has duplicates')
    return args


def check_machine(cpu):
    """Fail before the first run instead of once per run."""
    if not cpu:
        import torch
        if not torch.cuda.is_available():
            sys.exit('No CUDA device is visible to torch.')
    if os.environ.get('WANDB_MODE') in ('offline', 'disabled') or os.environ.get('WANDB_API_KEY'):
        return
    try:
        known = netrc.netrc().authenticators('api.wandb.ai')
    except (FileNotFoundError, netrc.NetrcParseError):
        known = None
    if not known:
        sys.exit('No wandb login found. Run `uv run wandb login`, set WANDB_API_KEY, or set WANDB_MODE=offline.')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def last_checkpoint(folder):
    return max(folder.rglob('model_*.pt'), key=lambda path: int(path.stem.split('_')[1]), default=None)


def copy(source, target):
    """Content only (network volumes may refuse metadata), complete or absent."""
    temporary = target.with_name(target.name + '.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def train(name, recipe, seed, args, init, settings):
    """Train one run and copy its results. Returns None, or the reason it failed."""
    work = REPO / 'logs' / 'sitstand_compare' / f'{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}_{name}'
    work.mkdir(parents=True)
    env = {**os.environ, **dict.fromkeys(SHARED, '1'), **dict(zip(COMPARED, ARMS[recipe]))}
    env.pop('MICRODUCK_WARM_START', None)  # it would restart the curricula
    env['PYTHONUNBUFFERED'] = '1'
    command = [sys.executable, '-m', 'mjlab.scripts.train', TASK, '--env.scene.num-envs', str(args.num_envs),
               '--agent.seed', str(seed), '--agent.max-iterations', str(args.iterations),
               '--agent.logger', 'wandb', '--agent.run-name', name]
    if init:
        command += ['--init-checkpoint', str(init)]
    if args.cpu:
        command += ['--gpu-ids', 'None']
    log = work / 'train.log'
    print(f'[{time.strftime("%F %T")}] {name}: training, log in {log}', flush=True)
    began = time.time()
    reason = None
    with log.open('w') as stream:
        try:
            code = subprocess.run(command, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                  stderr=subprocess.STDOUT,
                                  timeout=args.timeout_hours and args.timeout_hours * 3600).returncode
            if code:
                reason = f'exit code {code}'
        except subprocess.TimeoutExpired:
            reason = f'still running after {args.timeout_hours} hours'

    target = args.out / name
    target.mkdir(parents=True, exist_ok=True)
    copy(log, target / 'train.log')
    last = last_checkpoint(work)
    if reason is None:
        # A resumed run starts one past the checkpoint, a scratch run at 0.
        expected = settings['curriculum_start'] + args.iterations - (0 if init else 1)
        if last is None or last.stem != f'model_{expected}':
            reason = f'expected model_{expected}.pt, found {last and last.name}'
    if last:
        for path in work.rglob('model_*.pt'):
            if path != last:
                path.unlink()
        copy(last, target / (last.name if reason is None else f'partial_{last.name}'))
    if reason is None:
        (target / 'params').mkdir(exist_ok=True)
        for path in last.parent.glob('params/*.yaml'):
            copy(path, target / 'params' / path.name)
        for path in target.glob('partial_model_*.pt'):
            path.unlink()
        record = {'settings': settings, 'checkpoint': last.name, 'minutes': round((time.time() - began) / 60, 1),
                  'commit': subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                           capture_output=True, text=True).stdout.strip()}
        temporary = target / 'done.json.tmp'
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(target / 'done.json')
    return reason


def main():
    args = parse_args()
    check_machine(args.cpu)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    init, sources, position = None, {}, 0
    if args.start == 'factory':
        import torch
        from sitstand_init_from_onnx import build
        checkpoint = build(args.onnx, args.template, iteration=args.curriculum_start)
        position = checkpoint['iter']
        init = args.out / f'init_{position}.pt'
        torch.save(checkpoint, init)
        sources = {'onnx': digest(args.onnx), 'template': digest(args.template)}

    runs = []
    for seed in args.seeds:
        for recipe in args.arms:
            settings = {'start': args.start, 'curriculum_start': position, **sources, 'recipe': recipe, 'seed': seed,
                        'num_envs': args.num_envs, 'iterations': args.iterations,
                        'refinement_start': os.environ.get('TRAINING_REFINEMENT_START_ITERATION', 'default')}
            name = f'sitstand_{args.start}_c{position}_{recipe}_s{seed}'
            done = args.out / name / 'done.json'
            finished = done.is_file()
            if finished and json.loads(done.read_text())['settings'] != settings:
                sys.exit(f'{done} was trained with other settings. Use another --out.')
            runs.append((name, recipe, seed, settings, finished))

    outcome = {}
    for name, recipe, seed, settings, finished in runs:
        if finished:
            outcome[name] = 'skipped, already finished'
        else:
            try:
                reason = train(name, recipe, seed, args, init, settings)
            except Exception as error:  # e.g. a full disk: the next run may still work
                reason = repr(error)
            outcome[name] = f'FAILED: {reason}' if reason else 'finished'
        print(f'[{time.strftime("%F %T")}] {name}: {outcome[name]}', flush=True)
    print('\nSummary\n' + '\n'.join(f'  {name}: {result}' for name, result in outcome.items()))
    sys.exit(any(result.startswith('FAILED') for result in outcome.values()))


if __name__ == '__main__':
    main()
