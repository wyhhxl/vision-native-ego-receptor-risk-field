# Vision-Native Ego-Receptor Risk Field (VN-ERRF)

Code, trained-model artifacts, and tabular evaluation results for Vision-Native Ego-Receptor Risk Field (VN-ERRF), a CARLA-based risk-field modeling and risk-aware cut-in planning project.

## Contents

- Python source files for CARLA data collection, BEV semantic processing, risk-field generation, model training, and visualization.
- `weights/`: trained PyTorch checkpoints, including ablation variants.
- `Fig6.Training process/` through `Fig14.Coverage and spatial cost of four kinematic envelopes/`: CSV evaluation results corresponding to the paper's experiments. Image files are not included in this repository.

## Requirements

- Python 3.9 or newer
- CARLA Simulator (the client library version should match the installed CARLA server)
- PyTorch and torchvision
- NumPy, OpenCV, SciPy, Matplotlib, tqdm
- `segmentation-models-pytorch`

Install the Python dependencies in your environment, then make sure the CARLA Python API is importable. The code connects to CARLA at `localhost:2000` by default; host, port, and data paths can be changed in `config.py`.

## Repository layout

```text
.
├── main.py                         # CARLA data collection and risk-field generation
├── train_fast.py                   # Model training
├── model_fast.py                   # Model definitions
├── dataset_fast.py                 # Dataset loader
├── risk_field.py                   # Risk-field computation
├── visualization.py                # Visualization utilities
├── config.py                       # Runtime and model configuration
├── weights/                        # Git LFS model checkpoints
└── Fig*/                           # Evaluation CSV files, organized by paper figure number
```

## Typical workflow

1. Start a CARLA server on the configured host and port.

2. Prepare the dataset path expected by `config.py` (`./carla_dataset` for the main runtime; training code may use a sibling `carla_dataset` directory).

3. Run data collection and risk-field generation:

   ```bash
   python main.py
   ```

4. Train the model:

   ```bash
   python train_fast.py
   ```

5. Use `visualization.py` and the evaluation CSV files to reproduce or inspect the reported numerical results. This repository intentionally excludes image files.

Review the paths and experiment settings in `config.py` before running a new experiment. The repository currently contains result artifacts and checkpoints; it does not include the full CARLA dataset.

## Model checkpoints

The files under `weights/` are tracked with Git LFS because each checkpoint is larger than GitHub's 100 MB regular-file limit. Install Git LFS before cloning or pushing this repository:

```bash
git lfs install
git lfs pull
```

If the checkpoints are not intended for public release, remove them from the repository and publish them through a separate artifact/release link instead.

## Reproducibility notes

- CARLA version, random seeds, GPU/CUDA version, and dataset preprocessing settings should be recorded for each experiment.
- Paths are currently configured for a local CARLA workflow and may need adjustment on another machine.
- Evaluation CSV files are grouped in directories named by the corresponding paper figure number; the directories contain tabular data only.

## License

Add the license required by the project or institution before making the repository public.

