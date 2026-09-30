# BSA: Brain Shape Analysis

BSA is a research toolbox for geometric deep learning on anatomical surfaces.
Its primary training path uses `MetricLearner` through
`bsa.training_pipelines.train_descriptor`.

## Repository layout

- `bsa/`: datasets, models, preprocessing, losses, and metric-learning code.
- `configs/`: all experiment configurations. Historical experiment groups keep
  their original subdirectory names so results remain traceable.
- `scripts/`: data preparation and analysis utilities.
- `run.py`: configuration-driven training entry point.

The repository contains no datasets or pretrained weights. Configuration paths
use neutral placeholders under `/path/to`; edit or copy a
configuration for your local dataset before running it.

## Installation

Create an isolated Python environment, install a PyTorch build appropriate for
your CPU or CUDA version, and then install this package:

```bash
python -m pip install -e .
```

Some model families require optional system or Python dependencies, including
PyTorch Geometric, BLAS/CBLAS, or locally compiled extensions. Install only the
dependencies needed by the model selected in your configuration.

## Training

The default example is `configs/config.ini`:

```bash
python run.py --config_filename configs/config.ini
```

To evaluate an existing checkpoint without training:

```bash
python run.py \
  --config_filename configs/config.ini \
  --skip_training \
  --model-path path/to/checkpoint.pt
```

Every released experiment configuration selects either `MetricLearner` or the
separate classification learner. New descriptor experiments should normally use:

```ini
[TRAINING]
learner = MetricLearner
data_dir = /path/to/data/preprocessed
logging_dir = /path/to/logs/my_experiment
```

## Configuration paths

The checked-in INI files intentionally contain portable placeholders:

- `/path/to/data/meshes`: input meshes or registrations
- `/path/to/data/preprocessed`: preprocessed model inputs
- `/path/to/data/reference_mesh.obj`: reference mesh
- `/path/to/data/geodesic_diameters.npy`: precomputed mesh diameters
- `/path/to/manifold`: remeshing executable

These values are examples, not required directory names. Change them in your
local configuration without committing machine-specific paths or credentials.

## Development checks

```bash
python -m pip install -e '.[dev]'
pytest
```

Do not commit datasets, checkpoints, generated logs, credentials, or
machine-specific paths.
