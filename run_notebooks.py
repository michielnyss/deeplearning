"""Run notebooks from start to end and save them with their outputs.

    python run_notebooks.py Transformers ConvolutionalNetworks AutoEncoders

Cells with the tag "skip-execution" are skipped (Colab setup, optional trainings, finished runs).
Each notebook is saved after every cell. When it is done, the notebook, its trained models and its
csv files are put in results/<name>.zip. If a notebook fails, the next one still runs.
"""
import os
import sys
import time
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
RESULTS = {   # files each notebook makes, relative to notebooks/
    "Transformers": ["models/vit.pt"],
    "ConvolutionalNetworks": ["models/cnn.pt"],
    "AutoEncoders": ["models/autoencoder.pt", "models/stacked_autoencoder.pt"],
    "Classification": ["models/diabetes.pt", "data/diabetes.csv"],
    "NonlinearAutoRegression": ["models/nar_abudhabi.pt"],
    "NonlinearAutoRegression_Kyzyl": ["models/nar_kyzyl.pt"],
    "BoltzmannMachines": ["models/rbm.pkl"],
    "GAN": ["models/gan.pt", "models/digit_classifier.pt"],
    "VAE": ["models/vae.pt"],   # after GAN: it compares with models/gan.pt
    "DiffusionModel": ["models/diffusion.pt", "models/diffusion_finetuned.pt"],
}


class Runner(NotebookClient):
    """Shows printed text while a cell runs, instead of only afterwards."""
    def output(self, outs, msg, display_id, cell_index):
        if msg["msg_type"] == "stream" and msg["content"]["name"] == "stdout":
            print(msg["content"]["text"], end="", flush=True)
        return super().output(outs, msg, display_id, cell_index)


def run(name: str) -> bool:
    path = NOTEBOOKS / f"{name}.ipynb"
    nb = nbformat.read(path, as_version=4)
    start = time.time()

    def started(cell, cell_index):
        if cell.cell_type == "code":
            print(f"[{name}] cell {cell_index + 1}/{len(nb.cells)}, {(time.time() - start)/60:.1f} min", flush=True)

    client = Runner(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS)}},
                    on_cell_start=started, on_cell_executed=lambda **_: nbformat.write(nb, path))
    try:
        client.execute()
        error = None
    except Exception as e:   # keep what is finished, and go on with the next notebook
        error = e
    nbformat.write(nb, path)

    out = ROOT / "results" / f"{name}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path, path.name)
        for file in RESULTS.get(name, []):
            # only files of this run, not of an older one
            if (NOTEBOOKS / file).exists() and (NOTEBOOKS / file).stat().st_mtime >= start:
                z.write(NOTEBOOKS / file, file)
    print(f"[{name}] {'done' if error is None else 'FAILED'} after {(time.time() - start)/60:.1f} min -> {out}", flush=True)
    if error is not None:
        print(error, flush=True)
    return error is None


if __name__ == "__main__":
    names = [Path(arg).stem for arg in sys.argv[1:]]
    if not names:
        sys.exit(__doc__)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])   # dlutils
    failed = [name for name in names if not run(name)]
    sys.exit(f"Failed: {', '.join(failed)}" if failed else 0)
