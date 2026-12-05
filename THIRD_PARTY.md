# Third-party notices

The repository owner has confirmed permission to publish the project code, model checkpoints and included background textures. Project code and checkpoints use the root MIT license. This license does not replace third-party notices or license the external software listed below.

## Background textures

The four original JPEG files are distributed unchanged in `datagen/textures/`. Their embedded EXIF, XMP, IPTC, copyright and creator metadata are preserved. They describe third-party asset provenance, not the authors of this work.

| File | Attribution present in the original metadata |
| --- | --- |
| `blue-wall-background.jpg` | Rawpixel Ltd. |
| `oak-wood-texture-design-background.jpg` | Rawpixel Ltd.; rawpixel.com / marinemynt |
| `white-paper-background.jpg` | Original descriptive and image metadata retained |
| `grunge-wall-texture.jpg` | Original descriptive and image metadata retained |

File hashes and copying checks are recorded in `results/verification/assets.json`. Retain the original notices when redistributing these assets. No claim is made that the third-party textures themselves are MIT-licensed.

## External software and data

PyTorch, NumPy, OpenCV, SciPy and Pillow are installed separately and retain their respective package licenses. NVIDIA Isaac Sim, Omniverse and USD runtimes are obtained through a separate Isaac Sim installation; no runtime binaries or installer assets are redistributed here.

Full training datasets and external camera-image benchmarks are not included. Two small supplied image sessions are bundled as calibration examples. Users supplying external datasets remain responsible for their applicable terms.
