"""Optional plots / reporting artefacts ported from the original implementation (needs matplotlib; networkx for the graph)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import seed_everything


def fit_feature_level_scm(x: np.ndarray, epochs=300, lr=0.05, l1_weight=0.01, acyclicity=0.1, seed=42):
    """Linear SEM on the NAMED encoded features, for a readable causal-graph figure. A reporting artefact:
    unrelated to ``model.use_causal_scm`` and NOT a causal-discovery guarantee."""
    import torch
    import torch.nn.functional as F

    seed_everything(seed)
    dim = x.shape[1]
    xt = torch.tensor(x, dtype=torch.float32)
    W = torch.nn.Parameter(torch.zeros(dim, dim))
    opt = torch.optim.Adam([W], lr=lr)
    mask = 1.0 - torch.eye(dim)
    for _ in range(epochs):
        opt.zero_grad()
        Wd = W * mask
        loss = (
            F.mse_loss(xt @ Wd, xt)
            + acyclicity * (torch.trace(torch.matrix_exp(Wd * Wd)) - dim)
            + l1_weight * torch.norm(Wd, p=1)
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            W.mul_(mask)
    return W.detach().numpy()


def export_edge_list(adj, names, threshold=0.12, out_path="causal_edges.csv"):
    """Write the edges of a weighted adjacency matrix above ``threshold`` to CSV and return them."""
    rows = [
        {"parent": names[i], "child": names[j], "weight": float(adj[i, j])}
        for i, j in zip(*np.where(np.abs(adj) > threshold))
        if i != j
    ]
    df = (
        pd.DataFrame(rows).sort_values("weight", key=abs, ascending=False)
        if rows
        else pd.DataFrame(columns=["parent", "child", "weight"])
    )
    df.to_csv(out_path, index=False)
    return df


def plot_causal_graph(adj, names, threshold=0.12, out_path="causal_graph.png"):
    """Draw the thresholded graph to ``out_path`` (needs matplotlib and networkx); ``None`` if it has no edges."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    G = nx.DiGraph()
    for i, j in zip(*np.where(np.abs(adj) > threshold)):
        if i != j:
            G.add_edge(names[i], names[j], weight=float(adj[i, j]))
    if G.number_of_edges() == 0:
        return None
    plt.figure(figsize=(11, 8))
    pos = nx.spring_layout(G, seed=42, k=0.9)
    nx.draw_networkx_nodes(G, pos, node_size=900, node_color="#a8d5ff")
    nx.draw_networkx_labels(G, pos, font_size=7)
    nx.draw_networkx_edges(
        G, pos, width=[abs(G[u][v]["weight"]) * 4 for u, v in G.edges()], arrowsize=14, edge_color="#555"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return out_path


def plot_distribution_comparison(real_df, synth_df, columns, out_path, max_cols=6):
    """Histograms of real vs synthetic values for up to ``max_cols`` columns (needs matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = list(columns)[:max_cols]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.5), squeeze=False)
    for ax, c in zip(axes[0], cols):
        ax.hist(pd.to_numeric(real_df[c], errors="coerce").dropna(), bins=20, alpha=0.5, density=True, label="real")
        ax.hist(
            pd.to_numeric(synth_df[c], errors="coerce").dropna(), bins=20, alpha=0.5, density=True, label="synthetic"
        )
        ax.set_title(c, fontsize=8)
        ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_mode_comparison(
    comparison, out_path, metrics=("tstr_score", "mean_ks", "equal_opportunity_diff", "mia_advantage")
):
    """One bar panel per metric, one bar per config (mean across seeds, error bars = std)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = [m for m in metrics if m in comparison.mean.columns]
    fig, axes = plt.subplots(1, len(ms), figsize=(4 * len(ms), 3.5), squeeze=False)
    for ax, m in zip(axes[0], ms):
        ax.bar(comparison.mean.index, comparison.mean[m], yerr=comparison.std[m].fillna(0))
        ax.set_title(m, fontsize=9)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
