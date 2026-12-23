"""
A first look at whether team playing style actually forms structure worth
clustering. This is the feasibility check behind the proposal, not the final
analysis.

    python explore_styles.py

What it does:
  - builds a style profile for each team-season (how they play, not how good)
  - z-scores within each season, so era trends do not swamp the comparison
  - PCA to see how many directions the style data really has
  - k-means to see whether archetypes separate
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SEED = 6740
np.random.seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
FIGS = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIGS, exist_ok=True)


def build_style_table():
    """
    One row per team-season, columns describing style only.

    I deliberately leave out offensive and defensive rating. Those measure how
    good a team is, and the whole question is whether style tells me anything
    beyond quality. Mixing them in would make that impossible to separate.
    """
    df = pd.read_csv(os.path.join(DATA, "team_season_raw.csv"))

    # the advanced table has no plain FGA column, so I add up the zones.
    # "Corner 3" is left + right added together already, so including it would
    # double count those shots.
    zones = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range",
             "Left Corner 3", "Right Corner 3", "Above the Break 3", "Backcourt"]
    fga = df[[f"{z}_FGA" for z in zones]].sum(axis=1)
    style = pd.DataFrame({
        "pace": df["PACE"],
        "assist_rate": df["AST_PCT"],
        "off_reb_rate": df["OREB_PCT"],
        "turnover_rate": df["TM_TOV_PCT"],
        "ft_rate": df["FTA_RATE"],
        # what share of shots come from where
        "rim_share": df["Restricted Area_FGA"] / fga,
        "paint_share": df["In The Paint (Non-RA)_FGA"] / fga,
        "midrange_share": df["Mid-Range_FGA"] / fga,
        "corner3_share": (df["Left Corner 3_FGA"] + df["Right Corner 3_FGA"]) / fga,
        "atb3_share": df["Above the Break 3_FGA"] / fga,
    })
    style["team"] = df["TEAM_NAME"]
    style["season"] = df["SEASON"]
    # keep net rating alongside, purely as the strength variable to compare against
    style["net_rating"] = df["NET_RATING"]
    return style.dropna().reset_index(drop=True)


def zscore_within_season(style, cols):
    """
    Standardize inside each season.

    The league changes a lot over 25 years -- everybody shoots more threes now
    than in 2001 -- so raw numbers would cluster by era rather than by style.
    Comparing each team to its own season fixes that.
    """
    out = style.copy()
    for c in cols:
        out[c] = style.groupby("season")[c].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) else 1.0))
    return out


def pca(X, k):
    """Same PCA as my homework: center, covariance, eigh, sort descending."""
    Xc = X - X.mean(axis=0)
    C = (Xc.T @ Xc) / Xc.shape[0]
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return Xc @ vecs[:, :k], vals, vecs


def kmeans(X, k, iters=200):
    """Plain Lloyd's with k-means++ seeding, written out like in HW1."""
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    C = np.empty((k, X.shape[1]))
    C[0] = X[rng.integers(n)]
    d2 = ((X - C[0]) ** 2).sum(1)
    for j in range(1, k):
        C[j] = X[rng.choice(n, p=d2 / d2.sum())]
        d2 = np.minimum(d2, ((X - C[j]) ** 2).sum(1))
    labels = np.full(n, -1)
    for _ in range(iters):
        D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        new = D.argmin(1)
        if (new == labels).all():
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(0)
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, inertia


def main():
    style = build_style_table()
    cols = ["pace", "assist_rate", "off_reb_rate", "turnover_rate", "ft_rate",
            "rim_share", "paint_share", "midrange_share", "corner3_share",
            "atb3_share"]
    print(f"{len(style)} team-seasons, {len(cols)} style features, "
          f"{style.season.nunique()} seasons")

    z = zscore_within_season(style, cols)
    X = z[cols].to_numpy()

    # how many directions does style really have?
    Z, vals, vecs = pca(X, 2)
    share = np.clip(vals, 0, None) / np.clip(vals, 0, None).sum()
    print("\nvariance explained by each principal component:")
    print("  " + "  ".join(f"PC{i+1} {s*100:.1f}%" for i, s in enumerate(share[:5])))
    print(f"  first two together: {share[:2].sum()*100:.1f}%")

    print("\nwhat loads on the first two components:")
    for pc in (0, 1):
        order = np.argsort(np.abs(vecs[:, pc]))[::-1][:4]
        print(f"  PC{pc+1}: " + ", ".join(f"{cols[i]} ({vecs[i, pc]:+.2f})" for i in order))

    # does style break into groups, and how many?
    print("\nk-means over the style space:")
    inertias = []
    for k in range(2, 9):
        lab, C, inertia = kmeans(X, k)
        inertias.append(inertia)
        sizes = np.bincount(lab, minlength=k)
        print(f"  k={k}: inertia {inertia:8.0f}   cluster sizes {sorted(sizes, reverse=True)}")

    K = 5
    labels, C, _ = kmeans(X, K)

    # describe each archetype by what it does differently from average
    print(f"\narchetypes at k={K} (strongest traits, in season-standardized units):")
    for j in range(K):
        m = X[labels == j].mean(0)
        top = np.argsort(np.abs(m))[::-1][:4]
        traits = ", ".join(f"{cols[i]} {m[i]:+.2f}" for i in top)
        nr = style.loc[labels == j, "net_rating"].mean()
        print(f"  cluster {j} (n={int((labels==j).sum()):3d}, avg net rating {nr:+.1f}): {traits}")

    # the key feasibility question: is style independent of strength?
    print("\nIs style just a proxy for being good?")
    for j in range(K):
        nr = style.loc[labels == j, "net_rating"]
        print(f"  cluster {j}: net rating mean {nr.mean():+5.2f}, sd {nr.std():4.2f}")
    between = np.var([style.loc[labels == j, "net_rating"].mean() for j in range(K)])
    total = style["net_rating"].var()
    print(f"  variance in net rating explained by archetype: {between/total*100:.1f}%")
    print("  (a small number is good news -- it means style is telling me")
    print("   something different from quality)")

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(range(1, len(share[:8]) + 1), np.cumsum(share[:8]) * 100, "-o", color="#4472c4")
    axes[0].set_xlabel("number of components")
    axes[0].set_ylabel("cumulative variance explained (%)")
    axes[0].set_title("Style has a few dominant directions")
    axes[0].grid(alpha=.3)
    axes[1].plot(range(2, 9), inertias, "-o", color="#c0504d")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("within-cluster distortion")
    axes[1].set_title("Choosing the number of archetypes")
    axes[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "style_pca_elbow.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    colors = plt.cm.tab10(np.linspace(0, 1, K))
    for j in range(K):
        m = labels == j
        ax.scatter(Z[m, 0], Z[m, 1], s=18, color=colors[j], alpha=.65,
                   label=f"archetype {j} (n={int(m.sum())})")
    # label a few recognizable teams so the axes mean something
    for name, season in [("Golden State Warriors", "2015-16"), ("Houston Rockets", "2017-18"),
                         ("Memphis Grizzlies", "2010-11"), ("San Antonio Spurs", "2013-14"),
                         ("Denver Nuggets", "2022-23"), ("Detroit Pistons", "2003-04"),
                         ("Boston Celtics", "2025-26"), ("Oklahoma City Thunder", "2025-26")]:
        hit = style.index[(style.team == name) & (style.season == season)]
        if len(hit):
            i = hit[0]
            ax.annotate(f"{name.split()[-1]} {season[:4]}", (Z[i, 0], Z[i, 1]),
                        fontsize=8, textcoords="offset points", xytext=(5, 4))
            ax.scatter(Z[i, 0], Z[i, 1], s=70, facecolors="none", edgecolors="black", lw=1.2)
    ax.set_xlabel("style PC1"); ax.set_ylabel("style PC2")
    ax.set_title("Team-seasons in style space, 2000-01 to 2024-25")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "style_space.png"), dpi=130)
    plt.close(fig)

    z["archetype"] = labels
    z.to_csv(os.path.join(DATA, "team_style_z.csv"), index=False)
    print(f"\nwrote figures to {FIGS}")


if __name__ == "__main__":
    main()
