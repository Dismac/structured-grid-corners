"""Validate arbitrary annotated datasets, optionally against a train/validation split."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-roots', nargs='+', required=True)
    parser.add_argument('--manifest', type=Path, help='Optional fixed split to validate against these annotations')
    args = parser.parse_args()
    from gridcorner.data import load_records, records_from_manifest

    records = load_records(args.data_roots)
    if args.manifest is None:
        print(json.dumps({'records': len(records), 'sessions': len({r['session_key'] for r in records}),
                          'datasets': len({r['dataset_id'] for r in records})}))
        return
    manifest = json.loads(args.manifest.read_text())
    train, val = records_from_manifest(records, manifest)
    train_groups = {r.get('split_group_key', r['session_key']) for r in train}
    val_groups = {r.get('split_group_key', r['session_key']) for r in val}
    assert not train_groups & val_groups, 'Geometry-linked sessions cross the split'
    print(json.dumps({'model': 'v0.6', 'records': len(records), 'train': len(train),
                      'val': len(val), 'disjoint_geometry_groups': True}))


if __name__ == '__main__':
    main()
