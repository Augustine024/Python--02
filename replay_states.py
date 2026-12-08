from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame


def main():
    project = Path(__file__).resolve().parent
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target

    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160),
        np.linspace(-0.1, 2.8, 120),
    )
    raw_probes = np.column_stack((xx.ravel(), yy.ravel()))
    grid = (xx, yy, scaler.transform(raw_probes))

    history = np.loadtxt(
        project / "data" / "learning_history.csv",
        delimiter=",", skiprows=1,
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    with np.load(project / "data" / "learning_states.npz") as states:
        weights, biases = states["weights"], states["biases"]
        for ax, epoch in zip(axes, (0, 15, 300)):
            state = (weights[epoch], biases[epoch])
            draw_frame(ax, state, grid, xx.shape, X, y)
            _, train_acc, val_acc = history[epoch]
            ax.set_title(f"Epoch {epoch} | Validation {val_acc:.1%}")
            print(f"Epoch {epoch}: train {train_acc:.1%}, validation {val_acc:.1%}")

    out = project / "outputs_check"
    out.mkdir(exist_ok=True)
    target = out / "learning_replay.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print(f"SAVED {target}")


if __name__ == "__main__":
    main()