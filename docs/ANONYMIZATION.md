# Anonymous review preparation

The release contains no original Git history, personal account configuration, paper author information or unrelated development notes. Repository metadata uses an anonymous project name and anonymous contributors.

Personal absolute paths in configurations, recorded statistics and checkpoint string metadata were replaced by repository-relative paths or configurable launcher arguments. Model, optimizer and RNG tensors remain equal to the source checkpoint tensors. The checkpoint file hashes changed because their string metadata and serialization changed; original and release hashes are recorded separately in `results/verification/checkpoints.json`.

The model architecture, losses and decoder modules are preserved byte for byte. Data discovery and record identity in `gridcorner/data.py`, CLI entry points, packaging, configuration paths and documentation were adapted for arbitrary dataset directories. The fixed split and checkpoint split metadata use portable IDs, with historical sample membership and all weight tensors preserved. File provenance is recorded using source-project-relative paths in `results/verification/provenance.json`.

Background textures retain their original third-party creator/copyright metadata. These credits are documented in `THIRD_PARTY.md` and are distinct from paper authorship. The audit tool scans image metadata as well as source files, JSON and checkpoint string metadata for personal paths, email addresses and credential patterns. It does not remove third-party attribution.

Automatic scanning cannot recognize every possible personal name or institution. When publishing the anonymous repository, use an appropriate hosting account and anonymous commit identity; this preparation does not create or publish a remote repository.

Bundled synthetic JSON annotations use relative image and texture paths. Their numerical corner/camera labels and all example image pixels remain unchanged. NumPy archive metadata is inspected with `allow_pickle=False`; these example archives contain numeric arrays and image-name strings.
