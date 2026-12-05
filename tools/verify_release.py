"""Check configuration, strict checkpoint loading, textures and a CPU forward pass.

Run from any directory: python -B /path/to/repository/tools/verify_release.py
The reduced-size forward pass checks execution; it does not measure accuracy.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from gridcorner.runtime import load_model
    from gridcorner.training import parse_args

    os.chdir(ROOT)
    torch.set_num_threads(2)
    original_argv = sys.argv
    try:
        sys.argv = ['train.py', '--config', 'configs/train.json']
        args = parse_args()
    finally:
        sys.argv = original_argv
    for name in ['init_checkpoint']:
        assert Path(getattr(args, name)).is_file(), name
    reproduction = json.loads((ROOT / 'configs/reproduce.json').read_text())
    manifest = json.loads(Path(reproduction['split_manifest']).read_text())
    assert not set(manifest['train']) & set(manifest['val'])
    initialization, _ = load_model(args.init_checkpoint, torch.device('cpu'))
    model, payload = load_model('checkpoints/best.pt', torch.device('cpu'))
    assert initialization.config.to_dict() == model.config.to_dict()
    model.config = replace(model.config, backbone_max_side=128)
    height, width = 128, 160
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')
    image = (((x // 16 + y // 16) % 2) * .8 + .1).float()[None, None]
    with torch.inference_mode():
        output = model(image, torch.tensor([[4, 6]]), torch.tensor([[height, width]]))
    assert torch.isfinite(output['points']).all()
    sys.path.insert(0, str(ROOT / 'datagen'))
    from datagen_runtime import background_textures
    textures = [Path(path) for path in background_textures()]
    assert len(textures) == 4 and all(path.is_file() for path in textures)
    print(json.dumps({'model': 'v0.6', 'checkpoint_epoch': payload.get('epoch'),
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'train_records': len(manifest['train']), 'val_records': len(manifest['val']),
                      'forward_finite': True, 'textures_present': len(textures)}, indent=2))


if __name__ == '__main__':
    main()
