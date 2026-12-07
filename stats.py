"""Pure statistics on the score matrix M: rows = beers, columns = participants, NaN = not rated.

Nothing here touches the database or Streamlit, so it can be reused in a notebook.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA


def zscore(M: pd.DataFrame) -> pd.DataFrame:
    """Standardise each participant (column): removes harsh/generous rater bias.

    A participant who gave every beer the same score has std 0 -> all z = 0.
    """
    std = M.std(ddof=0).replace(0, np.nan)
    return ((M - M.mean()) / std).fillna(0).where(M.notna())


def beer_summary(M: pd.DataFrame) -> pd.DataFrame:
    Z = zscore(M)
    out = pd.DataFrame({
        "mean": M.mean(axis=1),
        "median": M.median(axis=1),
        "std": M.std(axis=1),          # the "controversy index"
        "min": M.min(axis=1),
        "max": M.max(axis=1),
        "n": M.count(axis=1),
        "mean_z": Z.mean(axis=1),      # rank after removing rater bias
    })
    # 95% CI of the mean (normal approximation, good enough for a beer night)
    out["ci95"] = 1.96 * out["std"] / np.sqrt(out["n"])
    return out.sort_values("mean", ascending=False)


def person_summary(M: pd.DataFrame) -> pd.DataFrame:
    group_mean = M.mean(axis=1)
    return pd.DataFrame({
        "mean": M.mean(),
        "std": M.std(),
        "min": M.min(),
        "max": M.max(),
        "n": M.count(),
        # positive = more generous than the group on the same beers
        "generosity": M.sub(group_mean, axis=0).mean(),
        # how well the person agrees with the rest of the group
        "agreement": pd.Series(
            {p: _corr(M[p], M.drop(columns=p).mean(axis=1)) for p in M.columns}
        ),
    }).sort_values("mean", ascending=False)


def _corr(a: pd.Series, b: pd.Series, min_periods: int = 3) -> float:
    ok = a.notna() & b.notna()
    if ok.sum() < min_periods or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return np.nan
    return spearmanr(a[ok], b[ok]).statistic


def person_correlation(M: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between participants over the beers both rated."""
    return M.corr(method="spearman", min_periods=3)


def beer_correlation(M: pd.DataFrame) -> pd.DataFrame:
    """Correlation between beers across participants (on bias-free z-scores)."""
    return zscore(M).T.corr(method="pearson", min_periods=3)


def pairs(C: pd.DataFrame) -> pd.DataFrame:
    """Upper triangle of a correlation matrix as a sorted list of pairs."""
    iu = np.triu_indices(len(C), k=1)
    out = pd.DataFrame({
        "a": C.index[iu[0]],
        "b": C.columns[iu[1]],
        "r": C.values[iu],
    }).dropna()
    return out.sort_values("r", ascending=False).reset_index(drop=True)


def _filled_z(M: pd.DataFrame) -> pd.DataFrame:
    """z-scores with missing ratings imputed as 0 (= that person's average)."""
    return zscore(M).fillna(0)


def beer_clusters(M: pd.DataFrame, k: int) -> tuple[pd.Series, list[str]]:
    """Ward clustering of beers by the taste profile of the group.

    Returns cluster labels per beer and the dendrogram leaf order.
    """
    X = _filled_z(M)
    L = linkage(X.values, method="ward")
    labels = pd.Series(fcluster(L, t=k, criterion="maxclust"), index=X.index, name="cluster")
    order = [X.index[i] for i in leaves_list(L)]
    return labels, order


def cluster_order(C: pd.DataFrame) -> list:
    """Order rows/columns of a correlation matrix so similar items sit together."""
    if len(C) < 3:
        return list(C.index)
    D = (1 - C.fillna(0)).clip(lower=0).to_numpy(copy=True)
    np.fill_diagonal(D, 0)
    L = linkage(squareform(D, checks=False), method="average")
    return [C.index[i] for i in leaves_list(L)]


def preference_map(M: pd.DataFrame, n_components: int = 2):
    """Internal preference mapping (MDPREF): PCA of the beers x participants z-matrix.

    Beers become points in an n-D 'taste space' (2-D by default); each participant becomes an arrow
    pointing to the beers they like. Returns (beer_coords, person_loadings, explained).
    """
    # PCA centres each participant column (already ~0 after z-scoring), so beers keep
    # their overall-liking offset and well-liked beers land where most arrows point.
    X = _filled_z(M)
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X.values)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    beers = pd.DataFrame(scores, index=X.index, columns=cols)
    loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=cols)
    return beers, loadings, pca.explained_variance_ratio_


def kendalls_w(M: pd.DataFrame) -> tuple[float, int, int]:
    """Kendall's coefficient of concordance on beers rated by everyone.

    0 = no agreement, 1 = everyone ranks the beers identically.
    Returns (W, n_beers_used, n_raters).
    """
    C = M.dropna()
    n, m = C.shape
    if n < 2 or m < 2:
        return np.nan, n, m
    R = np.column_stack([rankdata(C[c]) for c in C.columns])
    S = ((R.sum(axis=1) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m**2 * (n**3 - n)), n, m


def hot_takes(M: pd.DataFrame, top: int = 1) -> pd.DataFrame:
    """For each participant, the beer where they deviate most from the group (in z)."""
    Z = zscore(M)
    dev = Z.sub(Z.mean(axis=1), axis=0)
    rows = []
    for p in M.columns:
        d = dev[p].dropna()
        for beer in d.abs().sort_values(ascending=False).index[:top]:
            rows.append({
                "participant": p,
                "beer": beer,
                "their score": M.loc[beer, p],
                "group mean": M.loc[beer].mean(),
                "direction": "loves it" if d[beer] > 0 else "hates it",
            })
    return pd.DataFrame(rows)


def trend(x: pd.Series, y: pd.Series) -> dict | None:
    """Least-squares line + Spearman rho for a metadata-vs-score scatter."""
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2:
        return None
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    res = spearmanr(x[ok], y[ok])
    return {"slope": slope, "intercept": intercept, "rho": res.statistic, "p": res.pvalue,
            "n": int(ok.sum())}


# --- leaderboard ------------------------------------------------------------

MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}


def beer_leaderboard(M: pd.DataFrame) -> pd.DataFrame:
    """One row per beer, ranked by mean, with who gave the extreme scores."""
    S = beer_summary(M)
    rank = S["mean"].rank(ascending=False, method="min").astype(int)
    rank_z = S["mean_z"].rank(ascending=False, method="min").astype(int)
    out = pd.DataFrame({
        "rank": rank.map(lambda r: f"{MEDALS.get(r, '')} {r}".strip()),
        "mean": S["mean"],
        "median": S["median"],
        "σ": S["std"],
        "best": S["max"],
        "best by": M.idxmax(axis=1).reindex(S.index),
        "worst": S["min"],
        "worst by": M.idxmin(axis=1).reindex(S.index),
        "range": S["max"] - S["min"],
        "n": S["n"],
        # rank once harsh/generous raters are corrected for, and how far the beer moves
        "fair rank": rank_z,
        "move": (rank - rank_z).map(lambda d: f"▲{d}" if d > 0 else f"▼{-d}" if d < 0 else "="),
    })
    return out


def person_leaderboard(M: pd.DataFrame) -> pd.DataFrame:
    """One row per participant: their style as a rater and their favourites."""
    P = person_summary(M)
    return pd.DataFrame({
        "mean": P["mean"],
        "σ": P["std"],
        "lowest": P["min"],
        "highest": P["max"],
        "generosity": P["generosity"],
        "agreement": P["agreement"],
        "10s given": (M >= 10).sum(),
        "favourite": M.idxmax(),
        "least favourite": M.idxmin(),
    }).loc[P.index]


def awards(M: pd.DataFrame, meta: pd.DataFrame) -> list[dict]:
    """Extreme stats as award cards: dicts with group, icon, title, winner, detail.

    meta is indexed like M's rows and may hold 'position', 'price' and 'style'.
    Awards that need more data than available are simply left out.
    """
    out: list[dict] = []

    def add(group, icon, title, winner, detail):
        out.append({"group": group, "icon": icon, "title": title,
                    "winner": str(winner), "detail": detail})

    S = beer_summary(M)
    P = person_summary(M)
    Z = zscore(M)
    dev = Z.sub(Z.mean(axis=1), axis=0)          # how far each person is from the group
    scores = M.stack().dropna()                  # (beer, participant) -> score

    # Beers
    add("Beers", "🏆", "Champion", S["mean"].idxmax(), f"{S['mean'].max():.2f} average")
    add("Beers", "🥄", "Wooden spoon", S["mean"].idxmin(), f"{S['mean'].min():.2f} average")
    rated3 = S[S["n"] >= 3]
    if len(rated3) >= 2:
        add("Beers", "⚔️", "Most divisive", rated3["std"].idxmax(),
            f"σ = {rated3['std'].max():.2f}, from {S.loc[rated3['std'].idxmax(), 'min']:g} "
            f"to {S.loc[rated3['std'].idxmax(), 'max']:g}")
        add("Beers", "🤝", "Total consensus", rated3["std"].idxmin(),
            f"σ = {rated3['std'].min():.2f}, everyone roughly agrees")
    ranks = S["mean"].rank(ascending=False) - S["mean_z"].rank(ascending=False)
    if ranks.max() >= 2:
        add("Beers", "🚀", "Underdog", ranks.idxmax(),
            f"climbs {ranks.max():.0f} places once harsh critics are corrected for")
    if "price" in meta and meta["price"].notna().sum() >= 2:
        value = (S["mean"] / meta["price"].reindex(S.index)).dropna()
        value = value[np.isfinite(value)]
        if len(value) >= 2:
            add("Beers", "💰", "Best value", value.idxmax(),
                f"{value.max():.2f} points per unit of price")
            add("Beers", "💸", "Rip-off", value.idxmin(),
                f"only {value.min():.2f} points per unit of price")

    # Single scores
    top, low = scores.max(), scores.min()
    (b, p), n_top = scores.idxmax(), int((scores == top).sum())
    add("Moments", "💯", "Highest score", f"{p} → {b}",
        f"{top:g}/10" + (f" (and {n_top - 1} more)" if n_top > 1 else ""))
    (b, p), n_low = scores.idxmin(), int((scores == low).sum())
    add("Moments", "💀", "Lowest score", f"{p} → {b}",
        f"{low:g}/10" + (f" (and {n_low - 1} more)" if n_low > 1 else ""))
    hot = dev.stack().dropna()
    if not hot.empty and hot.abs().max() > 0:
        (b, p) = hot.abs().idxmax()
        add("Moments", "🔥", "Hottest take", f"{p} → {b}",
            f"gave {M.loc[b, p]:g} while the group averaged {M.loc[b].mean():.1f}")

    # People
    add("People", "😇", "Most generous", P["generosity"].idxmax(),
        f"{P['generosity'].max():+.2f} points vs. the group")
    add("People", "😈", "Harshest critic", P["generosity"].idxmin(),
        f"{P['generosity'].min():+.2f} points vs. the group")
    agree = P["agreement"].dropna()
    if len(agree) >= 2:
        add("People", "🐑", "Most mainstream", agree.idxmax(),
            f"agrees with the rest at r = {agree.max():.2f}")
        add("People", "🦄", "Contrarian", agree.idxmin(),
            f"agrees with the rest at r = {agree.min():.2f}")
    spread = P["std"].dropna()
    if len(spread) >= 2:
        add("People", "🎢", "Uses the whole scale", spread.idxmax(),
            f"σ = {spread.max():.2f}, from {P.loc[spread.idxmax(), 'min']:g} "
            f"to {P.loc[spread.idxmax(), 'max']:g}")
        add("People", "😑", "Fence sitter", spread.idxmin(),
            f"σ = {spread.min():.2f}, everything is 'fine'")
    tens = (M >= 10).sum()
    if tens.max() > 0:
        add("People", "🎉", "Hands out 10s", tens.idxmax(), f"{tens.max()} perfect scores")
    decimals = (M.stack() % 1 != 0).groupby(level=1).mean()
    if decimals.max() > 0:
        add("People", "🤓", "Decimal nerd", decimals.idxmax(),
            f"{decimals.max():.0%} of their scores have decimals")

    # Taste
    C = person_correlation(M)
    pr = pairs(C)
    if not pr.empty:
        add("Taste", "👯", "Taste twins", f"{pr['a'].iloc[0]} & {pr['b'].iloc[0]}",
            f"r = {pr['r'].iloc[0]:.2f}")
        add("Taste", "🥊", "Nemeses", f"{pr['a'].iloc[-1]} & {pr['b'].iloc[-1]}",
            f"r = {pr['r'].iloc[-1]:.2f}")
    if "position" in meta:
        pos = meta["position"].reindex(M.index)
        fatigue = pd.Series({p: _corr(pos, M[p], min_periods=4) for p in M.columns}).dropna()
        if len(fatigue):
            if fatigue.min() < 0:
                add("Taste", "🥱", "Palate fatigue", fatigue.idxmin(),
                    f"scores drop as the night goes on (ρ = {fatigue.min():.2f})")
            if fatigue.max() > 0:
                add("Taste", "🥴", "Happier every beer", fatigue.idxmax(),
                    f"scores rise as the night goes on (ρ = {fatigue.max():.2f})")
    if "style" in meta and meta["style"].notna().any():
        style = meta["style"].reindex(M.index)
        # each person's average deviation from the group, per style seen at least twice
        counts = style.value_counts()
        multi = style[style.isin(counts[counts >= 2].index)]
        if not multi.empty:
            fan = dev.loc[multi.index].groupby(multi).mean().stack()
            if not fan.empty:
                (s, p) = fan.idxmax()
                add("Taste", "❤️", "Style fanboy", f"{p} ❤️ {s}",
                    f"{fan.max():+.2f} σ above the group on {s}")
                (s, p) = fan.idxmin()
                add("Taste", "🙅", "Style hater", f"{p} ✗ {s}",
                    f"{fan.min():+.2f} σ below the group on {s}")
    return out
