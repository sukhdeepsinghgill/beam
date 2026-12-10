"""Plot helpers for beam (Matplotlib imported lazily)."""
import numpy as np


def _plt():
    import matplotlib.pyplot as plt
    return plt


def nearest_k_bin(res, k):
    return int(np.clip(np.searchsorted(res.k_edges, k, side="right") - 1, 0, len(res.k_edges) - 2))


def plot_shape_plane(res, l, m, ik, ax=None, theory=None, cmap=None, vmin=None, vmax=None,
                     colorbar=True):
    """Colour map of B_l^m over the (mu, t) shape plane for one k1 bin.
    When `res` is None and `theory` is supplied, plots `theory` instead."""
    plt = _plt()
    src = theory if res is None else res
    if src is None:
        raise ValueError("pass either `res` or `theory`")
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 3.8))
    B = src.get(l, m)[ik]
    Bm = np.ma.masked_invalid(B.T)
    if cmap is None:
        cmap = "viridis" if (not np.isfinite(B).any() or np.nanmin(B) >= 0) else "RdBu_r"
    if cmap == "RdBu_r" and vmin is None and vmax is None and np.isfinite(B).any():
        v = np.nanmax(np.abs(B))
        vmin, vmax = -v, v
    pc = ax.pcolormesh(src.mu_edges, src.t_edges, Bm, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
    mu = np.linspace(0.5, 1, 200)
    ax.plot(mu, 0.5 / mu, color="0.3", lw=1, ls="--")
    ax.set_xlim(src.mu_edges[0], src.mu_edges[-1])
    ax.set_ylim(src.t_edges[0], src.t_edges[-1])
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$t$")
    ax.set_title(rf"$B_{{{l}}}^{{{m}}}$,  $k_1\in[{src.k_edges[ik]:.3g},{src.k_edges[ik + 1]:.3g})$", fontsize=10)
    if colorbar:
        plt.colorbar(pc, ax=ax)
    return pc


def plot_shape_comparison(data, theory, l, m, ik, sigma=None, figsize=(12.5, 3.6)):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    D = data.get(l, m)[ik] if hasattr(data, "get") else data[ik]
    T = theory.get(l, m)[ik]
    v = np.nanmax(np.abs(T)) if np.isfinite(T).any() else None
    signed = np.isfinite(T).any() and np.nanmin(T) < 0
    kw = dict(cmap="RdBu_r", vmin=-v, vmax=v) if signed else dict(cmap="viridis", vmin=0, vmax=v)

    class _Wrap:
        def __init__(self, arr, ref):
            self._a = arr
            self.mu_edges, self.t_edges, self.k_edges = ref.mu_edges, ref.t_edges, ref.k_edges

        def get(self, l_, m_):
            return self._a

    dwrap = data if hasattr(data, "get") else _Wrap(data, theory)
    plot_shape_plane(dwrap, l, m, ik, ax=axs[0], **kw)
    axs[0].set_title(axs[0].get_title() + "  measured", fontsize=10)
    plot_shape_plane(theory, l, m, ik, ax=axs[1], **kw)
    axs[1].set_title(axs[1].get_title() + "  binned theory", fontsize=10)
    if sigma is not None:
        S = sigma[ik] if sigma.ndim == 3 else sigma[ik, ..., theory.index(l, m)]
        with np.errstate(divide="ignore", invalid="ignore"):
            R = (D - T) / S
        lab, lim = r"(measured $-$ theory) / $\sigma$", 4.0
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            R = (D - T) / np.abs(T)
        lab, lim = r"(measured $-$ theory) / |theory|", 0.5
    pc = axs[2].pcolormesh(theory.mu_edges, theory.t_edges, np.ma.masked_invalid(R.T),
                           cmap="RdBu_r", vmin=-lim, vmax=lim)
    mu = np.linspace(0.5, 1, 200)
    axs[2].plot(mu, 0.5 / mu, color="0.3", lw=1, ls="--")
    axs[2].set_ylim(theory.t_edges[0], theory.t_edges[-1])
    axs[2].set_xlabel(r"$\mu$")
    axs[2].set_ylabel(r"$t$")
    axs[2].set_title(lab, fontsize=10)
    plt.colorbar(pc, ax=axs[2])
    return fig


def plot_vs_k(res, l, m, imu, it, ax=None, theory=None, sigma=None, label=None, scale_k=0):
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.6))
    k = res.k1[:, imu, it]
    B = res.get(l, m)[:, imu, it]
    f = k ** scale_k
    if sigma is not None:
        ax.errorbar(k, B * f, yerr=sigma[:, imu, it] * f, fmt="o", ms=3, lw=1, capsize=2,
                    label=label or "measured")
    else:
        ax.plot(k, B * f, "o", ms=3, label=label or "measured")
    if theory is not None:
        ax.plot(theory.k1[:, imu, it], theory.get(l, m)[:, imu, it] * f, "-", lw=1.3,
                color="k", label="binned theory")
    ax.set_xlabel(r"$k_1$")
    ax.set_ylabel((rf"$k_1^{{{scale_k}}}\," if scale_k else "$") + rf"B_{{{l}}}^{{{m}}}$")
    ax.set_title(rf"$\mu\in[{res.mu_edges[imu]:.2f},{res.mu_edges[imu + 1]:.2f}]$, "
                 rf"$t\in[{res.t_edges[it]:.2f},{res.t_edges[it + 1]:.2f}]$", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    return ax


def plot_rings(setup, ax=None):
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.4))
    w = setup.ring_hi - setup.ring_lo
    ax.bar(setup.ring_lo, w, width=w, align="edge", edgecolor="k", linewidth=0.4,
           color="C0", alpha=0.6)
    ax.set_xlabel(r"$k_\perp$ / $k_f$  (grid units)")
    ax.set_ylabel("ring width (grid units)")
    ax.set_title(f"{len(w)} rings", fontsize=10)
    return ax
