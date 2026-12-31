import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
import torchvision.transforms as transforms


def _load_style() -> dict:
    return json.loads((Path(__file__).parent / "plot_style.json").read_text(encoding="utf-8"))


def style_colors() -> list[str]:
    """Series colours from plot_style.json (seaborn "deep"), without applying the theme."""
    return _load_style()["palette"]


def set_style():
    """Plot theme from plot_style.json (same folder as this file). Returns its ten colours, seaborn "deep":
    0 blue, 1 orange, 2 green, 3 red, 4 purple, 5 brown, 6 pink, 7 grey, 8 sand, 9 light blue."""
    style = _load_style()
    sns.set_theme(style=style["style"], palette=style["palette"], rc=style["rc"])
    return style["palette"]


def seed_all(seed: int):
    """Same split, initial weights and batch order on every run."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class ArrayData(Dataset):
    """Features X and targets y (numpy arrays) as float32 tensors."""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

import copy

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.best_state = None
        self.counter = 0

    def step(self, val_loss, model):

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1

        return self.counter > self.patience

def fit(model, train_loader, val_loader, n_epochs, loss_fn, optim_cls=torch.optim.AdamW,
        metrics=None, print_every: int = 100, early_stopper: EarlyStopping = None, **optim_kwargs):
    """Train on ArrayData loaders. Returns a history dict with the loss (and every metric)
    on the full train and val sets after each epoch.
    optim_cls: any torch optimizer, optim_kwargs: its settings (lr, momentum, ...);
    L-BFGS trains full batch. metrics: {name: f(output, y) -> float}.
    With an early_stopper the model ends with the weights of its best validation epoch,
    also when training runs for all n_epochs."""
    X_train, y_train = train_loader.dataset.X, train_loader.dataset.y
    X_val, y_val = val_loader.dataset.X, val_loader.dataset.y
    metrics = metrics or {}

    optim = optim_cls(model.parameters(), **optim_kwargs)
    full_batch = isinstance(optim, torch.optim.LBFGS)

    # L-BFGS: its curvature estimate needs the same loss function on every call
    def closure():
        optim.zero_grad()
        loss = loss_fn(model(X_train).squeeze(-1), y_train)
        loss.backward()
        return loss

    history = {f"{split} {name}": [] for name in ("loss", *metrics) for split in ("train", "val")}

    for epoch in range(n_epochs):
        model.train()
        if full_batch:
            optim.step(closure)
        else:
            for X_batch, y_batch in train_loader:
                optim.zero_grad()
                loss = loss_fn(model(X_batch).squeeze(-1), y_batch)
                loss.backward()
                optim.step()

        # Same measure for every optimizer: full sets, after the epoch
        model.eval()
        with torch.no_grad():
            for split, X_, y_ in (("train", X_train, y_train), ("val", X_val, y_val)):
                out = model(X_).squeeze(-1)
                history[f"{split} loss"].append(loss_fn(out, y_).item())
                for name, f in metrics.items():
                    history[f"{split} {name}"].append(f(out, y_))

        if early_stopper is not None:
            val_loss = loss_fn(out, y_).item()
            if early_stopper.step(val_loss, model):
                print(f"stopped at epoch {epoch} with validation loss: {val_loss}")
                break

        if epoch % print_every == 0:
            print(f"epoch {epoch} | " + " | ".join(f"{k} = {v[-1]:.4f}" for k, v in history.items()))

    if early_stopper is not None and early_stopper.best_state is not None:
        model.load_state_dict(early_stopper.best_state)

    return history, epoch


def save_runs(runs: dict, path):
    """Save {name: run} with torch.save, models as their weights (on the CPU). Load with torch.load(path)."""
    def plain(v):
        if isinstance(v, nn.Module):
            return {name: t.cpu() for name, t in v.state_dict().items()}
        return v.item() if isinstance(v, np.generic) else v

    Path(path).parent.mkdir(exist_ok=True)
    torch.save({name: {key: plain(v) for key, v in run.items()} for name, run in runs.items()}, path)


def plot_history(history: dict, title: str = "", logy: bool = False):
    """One panel per quantity (loss, metrics), train solid and val dashed (if there is validation data)."""
    names = list(dict.fromkeys(k.split(" ", 1)[1] for k in history))
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 4.5), squeeze=False)
    for ax, name in zip(axes[0], names):
        for split, ls in (("train", "-"), ("val", "--")):
            if f"{split} {name}" in history:
                ax.plot(history[f"{split} {name}"], linestyle=ls, label=split)
        ax.set_title(f"{title}: {name}" if title else name)
        ax.set_xlabel("epoch")
        if logy:
            ax.set_yscale("log")
        ax.legend()
    plt.tight_layout()
    plt.show()


def plot_loss_grid(runs: dict, ylabel: str = "MSE", ncols: int = 3, logy: bool = True):
    """One panel per configuration, all on the same axes, with one shared legend.
    runs: {panel title: {line label: loss per epoch}}, with the same line labels in every panel."""
    markers = ["o", "s", "^", "D", "v", "P"]
    linestyles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2))]   # readable in greyscale
    markevery = max(1, max(len(loss) for lines in runs.values() for loss in lines.values()) // 8)

    nrows = -(-len(runs) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for i, (ax, (title, lines)) in enumerate(zip(axes.flat, runs.items())):
        for j, (label, loss) in enumerate(lines.items()):
            ax.plot(loss, color=f"C{j}", linestyle=linestyles[j % len(linestyles)], linewidth=1,
                    marker=markers[j % len(markers)], markevery=markevery, markersize=4, label=label)
        ax.set_title(title)
        if i + ncols >= len(runs):   # lowest panel of its column
            ax.set_xlabel("Epoch")
            ax.tick_params(labelbottom=True)
    if logy:
        axes[0, 0].set_yscale("log")   # shared, so it holds for every panel
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes.flat[len(runs):]:   # unused panels
        ax.remove()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    plt.show()


class TensorLoader:
    """Batches (X, y) from a dataset loaded once into two tensors on `device`, instead of
    transforming every image again each epoch. Iterates like a DataLoader."""
    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool = False, device="cpu"):
        X, y = zip(*DataLoader(dataset, batch_size=1000))
        self.X, self.y = torch.cat(X).to(device), torch.cat(y).to(device)
        self.dataset, self.batch_size, self.shuffle = dataset, batch_size, shuffle

    def __len__(self):
        return -(-len(self.X) // self.batch_size)

    def __iter__(self):
        n = len(self.X)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for idx in order.to(self.X.device).split(self.batch_size):
            yield self.X[idx], self.y[idx]


class MnistData:
    """MNIST train/test sets as tensors in [0, 1]; train=False or test=False skips that set (None).
    Stored in notebooks/data, so every notebook shares one download."""
    root = Path(__file__).parent.parent / "notebooks" / "data"
    transform = transforms.ToTensor()
    dataset_cls = datasets.MNIST
    class_titles = False   # titles: class name (True) or int label (False)

    def __init__(self, train: bool = True, test: bool = True):
        self.train_data = self._load(train=True) if train else None
        self.test_data = self._load(train=False) if test else None

    def _load(self, train: bool):
        return self.dataset_cls(root=self.root, train=train, download=True, transform=self.transform)

    def _show(self, ax, img):
        """Draw one (C, H, W) image tensor on ax."""
        ax.imshow(img.squeeze(), cmap="gray_r")

    def _title(self, data, label):
        classes = getattr(data, "classes", None)
        return classes[int(label)] if self.class_titles and classes else int(label)

    def get_loaders(self, batch_size: int = 20, device=None):
        """(train_loader, test_loader); None for a set that was not loaded. Train is shuffled.
        device: load the full sets into memory there once (TensorLoader), much faster per epoch."""
        if device is not None:
            train = TensorLoader(self.train_data, batch_size, True, device) if self.train_data is not None else None
            test = TensorLoader(self.test_data, batch_size, False, device) if self.test_data is not None else None
            return train, test
        train = DataLoader(self.train_data, batch_size, shuffle=True) if self.train_data is not None else None
        test = DataLoader(self.test_data, batch_size, shuffle=False) if self.test_data is not None else None
        return train, test

    def plot(self, loader: DataLoader | None = None):
        """3x3 grid of images with labels: first batch of loader, else the first 9 images."""
        if loader is not None:
            data = loader.dataset
            images, labels = next(iter(loader))
        else:
            data = self.train_data if self.train_data is not None else self.test_data
            images, labels = zip(*(data[i] for i in range(9)))

        fig, axes = plt.subplots(3, 3, figsize=(6, 6))
        for ax, img, label in zip(axes.flat, images, labels):
            self._show(ax, img.cpu())
            ax.set_title(self._title(data, label))
            ax.axis("off")
        plt.tight_layout()
        plt.show()

    def plot_reconstructions(self, model: nn.Module, data: Dataset | None = None,
                             n: int = 10, seed: int | None = None):
        """n random images (top) and model's reconstructions (bottom).
        Assumes a flat-input autoencoder: C*H*W pixels in, C*H*W out (784 for MNIST);
        the output is reshaped to the input image shape.
        data: test set by default (train set if test was not loaded); seed: same picks every run."""
        if data is None:
            data = self.test_data if self.test_data is not None else self.train_data
        if data is None:
            raise ValueError(f"No data: {type(self).__name__} was created with train=False and test=False.")

        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        idx = torch.randint(len(data), (n,), generator=gen)
        images = torch.stack([data[i][0] for i in idx])

        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            reconstruction = model(images.view(n, -1).to(device)).view(-1, *images.shape[1:]).cpu()

        fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3), squeeze=False)
        for row, batch in zip(axes, (images, reconstruction)):
            for ax, img in zip(row, batch):
                self._show(ax, img)
                ax.axis("off")
        plt.tight_layout()
        plt.show()


class Cifar10Data(MnistData):
    """CIFAR-10 (32x32 colour, 10 classes) with the same interface as MnistData.
    Tensors are (3, 32, 32) in [0, 1] (ToTensor, no normalisation), so imshow shows them
    correctly; titles are class names. Stored in notebooks/data."""
    dataset_cls = datasets.CIFAR10
    class_titles = True

    def _show(self, ax, img):
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1))
