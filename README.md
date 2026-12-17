# Citrus Approach-Direction Research Archive

Public research data and reproducibility archive for the *Computers and Electronics in Agriculture* manuscript *"Candidate-region-constrained and position-aware approach direction selection for robotic citrus harvesting"* and related Elfin robotic experiments.

## Contents

- `data/elfin_citrus_data/`: offline multi-view RGB-D datasets, formal physical robot probe trial records, calibration assets, experimental outputs, and supporting records.
- `reanalysis_20260929/`: offline proximity reanalysis, physical probe statistical analysis scripts (`analysis/`), and figure generation outputs (`figure_factory/`).
- `media/original_images/`: original photographs and screenshots used to prepare manuscript figures.
- `runtime/`: vision logs, freedrive trials, payload calibration runs, and runtime parameter snapshots.
- `evidence/`: additional RGB-D and system evidence.
- `notes/`: experiment notes and decision logs.
- `operations/`: top-level Elfin launch, stop, recovery, and verification entry points.
- `environment/`: ROS Noetic wrappers, manifests, and reproducibility scripts (credentials and full root filesystems are excluded).
- `manifests/SHA256SUMS.tsv`: path, byte size, and SHA-256 checksum for archived files.

## Related public repositories

- 3D semantic voxel mapping, approach-direction planning, and dashboard code: `https://github.com/bylsxy/elfin-citrus-harvest-vision`
- Robot panel and ROS Noetic execution code: `https://github.com/bylsxy/elfin-ros-noetic-freedrive`

## Checkout

This repository is publicly accessible and does not require authentication to browse or clone. Because the archive contains binary RGB-D and experimental datasets, the initial clone may take some time.

On Windows (using Git for Windows):

```powershell
git config --global core.longpaths true
git clone https://github.com/bylsxy/citrus-approach-direction.git
```

## Scope and safety boundary

This repository contains research data and reproducibility material. It intentionally excludes SSH keys, API tokens, account databases, browser profiles, caches, third-party installations, and rebuildable Catkin build/devel directories.

Three legacy calibration result files on the source workstation were owned by `root:root` with mode `0600` and could not be read without an interactive administrator password. Their source paths and metadata are recorded in `manifests/UNREADABLE_SOURCE_FILES.tsv`; the source files were not modified.
