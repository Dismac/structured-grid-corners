"""Scan release files and checkpoint/image metadata without echoing sensitive values."""
import argparse
import ast
import io
import json
from pathlib import Path
import re
import tokenize
import zipfile
import numpy as np

PATTERNS = {
    'personal_directory': re.compile(r'/(?:ho' + r'me|Us' + r'ers)/[^/\s"\']+|[A-Za-z]:\\Us' + r'ers\\', re.I),
    'email': re.compile(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', re.I),
    'private_key': re.compile(r'-----BEGIN ' + r'(?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'aws_access_key': re.compile(r'\bAK' + r'IA[A-Z0-9]{16}\b'),
    'assigned_credential': re.compile(r'''["']?(?:api_key|secret_access_key|password|access_token)["']?\s*[:=]\s*["'][^"'\s]{8,}["']''', re.I),
}
IGNORED = {'.git', '.venv', '__pycache__', '.pytest_cache', 'build', 'dist', 'outputs'}
REPORTS = {'audit.json', 'checksums.json'}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, bytes):
        yield value.decode('utf-8', errors='replace')
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from strings(key)
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root.resolve()
    import torch
    from PIL import Image

    findings = []
    counts = {'files': 0, 'python_syntax_checked': 0, 'json_parsed': 0,
              'checkpoints_loaded': 0, 'image_metadata_checked': 0, 'numpy_archives_checked': 0}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if (not path.is_file() or path.name in REPORTS
                or any(part in IGNORED or part.endswith('.egg-info') for part in relative.parts)):
            continue
        if (relative.parts[0] == 'data' and path.name != 'README.md') or relative.parts[:2] == ('datagen', 'output'):
            continue
        name = str(relative)
        counts['files'] += 1
        values = [name]
        content = None
        if path.suffix == '.pt':
            values.extend(strings(torch.load(path, map_location='cpu', weights_only=True)))
            counts['checkpoints_loaded'] += 1
            with zipfile.ZipFile(path) as archive:
                values.extend(archive.namelist())
        elif path.suffix.lower() == '.npz':
            with np.load(path, allow_pickle=False) as archive:
                values.extend(archive.files)
                for key in archive.files:
                    try:
                        array = archive[key]
                    except ValueError:
                        findings.append({'file': name, 'type': 'unsupported_numpy_object_array'})
                        continue
                    if array.dtype.kind in 'US':
                        values.extend(strings(array.ravel().tolist()))
            counts['numpy_archives_checked'] += 1
        elif path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            with Image.open(path) as image:
                values.extend(strings(dict(image.info)))
                exif = image.getexif()
                values.extend(strings(dict(exif)))
                for tag in (34665, 34853):
                    nested = exif.get_ifd(tag)
                    values.extend(strings(nested))
                    if tag == 34853 and nested:
                        findings.append({'file': name, 'type': 'gps_metadata'})
            # PNG EXIF access may load the image and close its original stream.
            with Image.open(path) as image:
                image.verify()
            counts['image_metadata_checked'] += 1
        else:
            try:
                content = path.read_text()
            except UnicodeDecodeError:
                findings.append({'file': name, 'type': 'uninspected_binary'})
                continue
            values.append(content)
            if path.suffix == '.json':
                json.loads(content)
                counts['json_parsed'] += 1
            if path.suffix == '.py':
                ast.parse(content)
                counts['python_syntax_checked'] += 1
        for label, pattern in PATTERNS.items():
            inspected = values
            if label == 'email' and path.suffix == '.py':
                tree = ast.parse(content)
                inspected = [name] + [node.value for node in ast.walk(tree)
                                     if isinstance(node, ast.Constant) and isinstance(node.value, str)]
                inspected += [token.string for token in tokenize.generate_tokens(io.StringIO(content).readline)
                              if token.type == tokenize.COMMENT]
            if any(pattern.search(value) for value in inspected):
                findings.append({'file': name, 'type': label})
    print(json.dumps({'counts': counts, 'findings': findings,
                      'scope': 'Heuristic content and metadata scan; original third-party texture credits are preserved.'}, indent=2))
    return int(bool(findings))


if __name__ == '__main__':
    raise SystemExit(main())
