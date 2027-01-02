"""Figures and summary table from results/*.csv:  python figures.py"""
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load(results="results"):
    df = pd.concat([pd.read_csv(f) for f in glob.glob(f"{results}/*.csv")])
    final = df.sort_values("epoch").groupby(["experiment", "width", "seed", "round"]).tail(1)
    # average over seeds
    return final.groupby(["experiment", "n_weights"], as_index=False)[
        ["train_error", "test_error"]].mean()


def threshold(d, tol):
    """Fewest weights with train error <= tol (NaN if never reached)."""
    return d.loc[d.train_error <= tol, "n_weights"].min()


def peak(d):
    """Most prominent INTERIOR bump of the test error (NaN if there is none).
    A plain maximum would just pick the tiniest network."""
    d = d.sort_values("n_weights")
    x, y = d.n_weights.to_numpy(), d.test_error.to_numpy()
    best, where = 0.0, float("nan")
    for i in range(1, len(y) - 1):
        prominence = y[i] - max(y[:i].min(), y[i + 1:].min())
        if prominence > best:
            best, where = prominence, x[i]
    return where


def curve(ax, d, label, x=None, column="test_error", **style):
    d = d.sort_values("n_weights")
    ax.plot(d.n_weights if x is None else d.n_weights / x, d[column],
            marker="o", label=label, **style)


def main(results="results", out="figures", tol=0.01):
    data = load(results)
    get = lambda name: data[data.experiment == name]
    dense, imp, rand, clean = map(get, ["dense", "imp", "random", "dense_clean"])
    Path(out).mkdir(exist_ok=True)

    def save(fig, ax, name, xlabel):
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("error")
        ax.legend()
        fig.savefig(f"{out}/{name}.png", dpi=200, bbox_inches="tight")

    fig, ax = plt.subplots()
    curve(ax, dense, "test, 20% noise")
    curve(ax, dense, "train, 20% noise", column="train_error")
    if len(clean):
        curve(ax, clean, "test, clean labels", linestyle="--")
    save(fig, ax, "fig1_dense", "number of weights")

    if len(imp):
        fig, ax = plt.subplots()
        curve(ax, imp, "test, rewind")
        curve(ax, imp, "train, rewind", column="train_error")
        if len(rand):
            curve(ax, rand, "test, random reinit", linestyle="--")
        save(fig, ax, "fig2_pruning", "remaining weights")

        fig, ax = plt.subplots()
        curve(ax, dense, "dense")
        curve(ax, imp, "pruned (rewind)")
        save(fig, ax, "fig3a_weights", "number of weights")

        t_dense, t_imp = threshold(dense, tol), threshold(imp, tol)
        if pd.notna(t_dense) and pd.notna(t_imp):
            fig, ax = plt.subplots()
            curve(ax, dense, "dense", x=t_dense)
            curve(ax, imp, "pruned (rewind)", x=t_imp)
            ax.axvline(1, color="grey", linestyle=":")
            save(fig, ax, "fig3b_normalized", "weights / interpolation threshold")
        else:
            print("No threshold for one path: figure 3b not drawn.")

    for name, d in [("dense", dense), ("pruned", imp)]:
        if len(d):
            print(f"{name}: peak={peak(d)} threshold(1%)={threshold(d, 0.01)} "
                  f"threshold(10%)={threshold(d, 0.10)}")


if __name__ == "__main__":
    main()
