# deeplearning
Implementation of different architectures on open source data

## Structure

```
deeplearning/
├── notebooks/       # one notebook per architecture / experiment
├── dlutils/         # shared helpers, importable from every notebook
│   ├── __init__.py
│   └── utils.py
├── data/            # datasets (git-ignored)
└── pyproject.toml   # package + dependencies
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv venv                         # create .venv (first time only)
.venv\Scripts\activate          # activate (Windows)
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch
uv pip install -e .             # remaining dependencies + dlutils (editable)
```

Install the CPU build of torch first; otherwise `uv pip install -e .` pulls the much larger default build.

`deactivate` leaves the venv.

## Usage

Open a notebook in `notebooks/` and select the `.venv` kernel (top right in VS Code). Shared code is then available everywhere:

```python
%load_ext autoreload
%autoreload 2

from dlutils.utils import ...
```

`-e` (editable) means changes to `dlutils/` are picked up without reinstalling; autoreload picks them up without restarting the kernel.
