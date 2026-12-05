"""Evaluate the trained detector by calibrating synthetic and real image sessions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from gridcorner.runtime import load_model, save_json, select_device
from gridcorner.session_evaluation import evaluate_session, load_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/evaluate.json'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/best.pt'))
    parser.add_argument('--out-dir', type=Path, default=Path('outputs/evaluation'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--only', nargs='+', help='Only run the named sessions from the configuration')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    specs = config['sessions']
    names = [spec['name'] for spec in specs]
    if len(names) != len(set(names)) or any(Path(name).name != name or name in {'.', '..'} for name in names):
        parser.error('Session names must be distinct simple directory names')
    if args.only:
        unknown = set(args.only) - set(names)
        if unknown:
            parser.error(f'Unknown sessions: {sorted(unknown)}')
        specs = [spec for spec in specs if spec['name'] in args.only]
    minimum = int(config.get('min_views', 3))
    distortion = config.get('distortion_model', 'brown5')
    if minimum < 3 or args.cpu_threads < 1 or distortion not in {'brown5', 'none'} or not specs:
        parser.error('Require at least three views, positive CPU threads, valid distortion model and at least one session')
    sessions = [load_session(spec) for spec in specs]
    torch.set_num_threads(args.cpu_threads)
    device = select_device(args.device)
    model, payload = load_model(args.checkpoint, device)
    summaries = {}
    for session in sessions:
        summaries[session['name']] = evaluate_session(model, session, device, args.out_dir / session['name'], distortion, minimum)
    report = {'checkpoint': args.checkpoint.as_posix(), 'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'checkpoint_epoch': payload.get('epoch'), 'pipeline_revision': payload.get('pipeline_revision'),
              'model_config': model.config.to_dict(), 'device': str(device), 'sessions': summaries}
    save_json(args.out_dir / 'summary.json', report)
    print(json.dumps(report['sessions'], indent=2))
    return 0 if all(summary['status'] == 'ok' for summary in summaries.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
