"""Helpers to show and score generated MNIST digits. Images are (N, 784) or (N, 1, 28, 28), in [0, 1]."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import sqrtm

from dlutils.utils import MnistData, seed_all


def show_images(images, ncols: int = 10, title: str = "", row_labels: list | None = None,
                col_labels: list | None = None, signed: bool = False, ax=None, size: float = 0.7):
    """Images in one grid, filled row by row. signed: weights around 0 instead of pixels."""
    images = np.asarray(images, dtype=float).reshape(-1, 28, 28)
    nrows = -(-len(images) // ncols)
    grid = np.zeros((nrows * 28, ncols * 28))
    for i, img in enumerate(images):
        r, c = divmod(i, ncols)
        # weights: every filter on its own scale
        grid[r*28:(r+1)*28, c*28:(c+1)*28] = img / np.abs(img).max() if signed else img

    new_figure = ax is None
    if new_figure:
        _, ax = plt.subplots(figsize=(size * ncols, size * nrows + 0.3), layout="constrained")
    ax.imshow(grid, cmap="RdBu_r" if signed else "gray_r", vmin=-1 if signed else 0, vmax=1)
    ax.set_xticks([] if col_labels is None else np.arange(len(col_labels)) * 28 + 14, labels=col_labels)
    ax.set_yticks([] if row_labels is None else np.arange(len(row_labels)) * 28 + 14, labels=row_labels)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)
    if new_figure:
        plt.show()


class DigitScorer:
    """Scores generated digits with a small CNN that is trained once on MNIST and kept in `path`.

    fid: Frechet distance between the CNN features of the images and of the MNIST test set. Lower is better.
    score: as the inception score, from 1 to 10. High if every image is clearly one digit and all digits occur.
    share: share of the images per predicted digit. Very unequal shares point to mode collapse.
    The values only compare models within this project: they depend on this CNN."""
    def __init__(self, device="cpu", path="models/digit_classifier.pt", epochs: int = 3):
        self.device = device
        self.body = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU())
        self.head = nn.Linear(64, 10)
        self.net = nn.Sequential(self.body, self.head).to(device)
        train_loader, test_loader = MnistData().get_loaders(128, device=device)

        path = Path(path)
        if path.exists():
            self.net.load_state_dict(torch.load(path, map_location=device))
        else:
            seed_all(0)
            self.net = nn.Sequential(self.body, self.head).to(device)
            optim = torch.optim.Adam(self.net.parameters(), lr=1e-3)
            for _ in range(epochs):
                for X, y in train_loader:
                    optim.zero_grad()
                    F.cross_entropy(self.net(X), y).backward()
                    optim.step()
            path.parent.mkdir(exist_ok=True)
            torch.save(self.net.state_dict(), path)

        features, probs = self._predict(test_loader.X)
        self.accuracy = (probs.argmax(1) == test_loader.y.cpu().numpy()).mean()
        self.real = features.mean(0), np.cov(features.T)

    @torch.no_grad()
    def _predict(self, images):
        images = torch.as_tensor(images, dtype=torch.float32).reshape(-1, 1, 28, 28)
        features = torch.cat([self.body(x.to(self.device)) for x in images.split(1000)])
        return features.cpu().double().numpy(), self.head(features).softmax(1).cpu().double().numpy()

    def __call__(self, images) -> dict:
        features, probs = self._predict(images)
        (mu, cov), (mu_real, cov_real) = (features.mean(0), np.cov(features.T)), self.real
        fid = ((mu - mu_real) ** 2).sum() + np.trace(cov + cov_real - 2 * np.real(sqrtm(cov @ cov_real)))
        kl = (probs * np.log((probs + 1e-12) / (probs.mean(0) + 1e-12))).sum(1).mean()
        return {"fid": float(fid), "score": float(np.exp(kl)),
                "share": np.bincount(probs.argmax(1), minlength=10) / len(probs)}
