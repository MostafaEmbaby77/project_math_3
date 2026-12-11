"""
plots.py - all matplotlib figures for the Numerical Integration project.
These functions draw on a matplotlib Figure; they know nothing about Tkinter.
"""
import numpy as np

C = {
    "trap": "#F59E0B",    # amber  -> Trapezoidal
    "simp": "#2563EB",    # blue   -> Simpson
    "dark": "#0F172A",    # function curve
    "text": "#334155",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "tol": "#EF4444",
}
METHOD_COLOR = {"Trapezoidal": C["trap"], "Simpson": C["simp"]}


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    ax.grid(True, color=C["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["muted"])
    ax.tick_params(colors=C["text"], labelsize=9)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color=C["dark"],
                     loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=C["text"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=C["text"])


# ----------------------------------------------------------------
# 1) How each method approximates the area
# ----------------------------------------------------------------
def draw_methods(fig, f, a, b, n, rows):
    """Left: trapezoids. Right: Simpson parabolas. rows = compare_fixed_n() output."""
    fig.clear()
    n_draw = min(n, 200)
    n_draw -= n_draw % 2
    n_draw = max(n_draw, 2)

    xs = np.linspace(a, b, 1000)
    ys = f(xs)
    xn = np.linspace(a, b, n_draw + 1)
    yn = f(xn)
    ax1, ax2 = fig.subplots(1, 2, sharey=True)

    # --- Trapezoidal ---
    ax1.fill_between(xn, yn, color=C["trap"], alpha=0.30, linewidth=0)
    if n_draw <= 60:
        ax1.vlines(xn, 0, yn, color=C["trap"], linewidth=0.9)
    ax1.plot(xn, yn, color=C["trap"], lw=1.4,
             marker="o" if n_draw <= 40 else None, ms=3.5)
    ax1.plot(xs, ys, color=C["dark"], lw=2)

    # --- Simpson ---
    for i in range(0, n_draw, 2):
        x0, x1, x2 = xn[i:i + 3]
        y0, y1, y2 = yn[i:i + 3]
        t = np.linspace(x0, x2, 41)
        L = (y0 * (t - x1) * (t - x2) / ((x0 - x1) * (x0 - x2))
             + y1 * (t - x0) * (t - x2) / ((x1 - x0) * (x1 - x2))
             + y2 * (t - x0) * (t - x1) / ((x2 - x0) * (x2 - x1)))
        ax2.fill_between(t, L, color=C["simp"], alpha=0.28, linewidth=0)
        ax2.plot(t, L, color=C["simp"], lw=1.3)
    if n_draw <= 60:
        ax2.vlines(xn[::2], 0, yn[::2], color=C["simp"], linewidth=0.9)
    if n_draw <= 40:
        ax2.plot(xn, yn, "o", color=C["simp"], ms=3.5)
    ax2.plot(xs, ys, color=C["dark"], lw=2)

    note = "" if n == n_draw else f"  (drawn with n = {n_draw})"
    for ax, r, name in ((ax1, rows[0], "Trapezoidal Rule"), (ax2, rows[1], "Simpson's 1/3 Rule")):
        ax.axhline(0, color=C["muted"], lw=0.8)
        _style(ax, f"{name}   I ≈ {r['value']:.8f}", "x",
               "f(x)" if ax is ax1 else None)
        ax.text(0.5, -0.17, f"n = {r['n']}   |   error = {r['abs_error']:.2e}{note}",
                transform=ax.transAxes, ha="center", fontsize=9, color=C["text"])
    ax2.tick_params(labelleft=False)


# ----------------------------------------------------------------
# 2) Convergence: error vs n  and  observed order
# ----------------------------------------------------------------
def draw_convergence(fig, table):
    fig.clear()
    ax1, ax2 = fig.subplots(1, 2)
    floor = 1e-17
    all_err = []
    for name, rows in table.items():
        ns = np.array([r["n"] for r in rows], float)
        err = np.maximum([r["abs_error"] for r in rows], floor)
        all_err.extend(err)
        ax1.loglog(ns, err, "-o", color=METHOD_COLOR[name], lw=2, ms=5, label=name)

    # theoretical slopes anchored on the 2nd point of each method
    ns0 = np.array([r["n"] for r in table["Simpson"]], float)
    for name, p in (("Trapezoidal", 2), ("Simpson", 4)):
        anchor = table[name][1]
        e0 = max(anchor["abs_error"], floor)
        ax1.loglog(ns0, e0 * (ns0 / anchor["n"]) ** (-p), "--", lw=1.1,
                   color=METHOD_COLOR[name], alpha=0.55, label=f"O(h$^{p}$) slope")
    ax1.set_ylim(max(min(all_err) / 5, floor), max(all_err) * 5)
    ax1.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax1, "Absolute error vs n", "n (sub-intervals)", "|I − exact|")

    for name, rows in table.items():
        pts = [(r["n"], r["order"]) for r in rows
               if r["order"] is not None and r["abs_error"] > 1e-12]
        if pts:
            ax2.plot(*zip(*pts), "-o", color=METHOD_COLOR[name], lw=2, ms=5, label=name)
    for p in (2, 4):
        ax2.axhline(p, color=C["muted"], ls="--", lw=1)
        ax2.text(1.0, p + 0.08, f"theory = {p}", transform=ax2.get_yaxis_transform(),
                 ha="right", fontsize=8, color=C["muted"])
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0, 6.5)
    ax2.legend(frameon=False, fontsize=8, loc="center right")
    _style(ax2, "Observed order of convergence", "n (sub-intervals)", "p")


# ----------------------------------------------------------------
# 3) Efficiency: evaluations needed + how fast the estimate settles
# ----------------------------------------------------------------
def draw_efficiency(fig, iters, tol):
    fig.clear()
    ax1, ax2 = fig.subplots(1, 2)
    names = list(iters)
    evals = [iters[n]["evals"] for n in names]
    bars = ax1.bar(names, evals, color=[METHOD_COLOR[n] for n in names], width=0.5)
    ax1.set_yscale("log")
    ax1.set_ylim(min(evals) / 3, max(evals) * 6)
    for bar, nm in zip(bars, names):
        mark = "" if iters[nm]["converged"] else " *"
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.25,
                 f"{iters[nm]['evals']:,}{mark}", ha="center", fontsize=10,
                 fontweight="bold", color=C["dark"])
    _style(ax1, f"Function evaluations to reach tol = {tol:g}", None, "evaluations (log)")
    ax1.grid(False, axis="x")
    if not all(iters[n]["converged"] for n in names):
        ax1.text(0.0, -0.13, "* did not reach the tolerance within the iteration limit",
                 transform=ax1.transAxes, fontsize=8, color=C["tol"])

    for name in names:
        h = [(it, d) for it, _, _, d in iters[name]["history"] if d is not None]
        if h:
            its, diffs = zip(*h)
            ax2.semilogy(its, np.maximum(diffs, 1e-18), "-o", color=METHOD_COLOR[name],
                         lw=2, ms=5, label=name)
    ax2.axhline(tol, color=C["tol"], ls="--", lw=1.2, label=f"tolerance {tol:g}")
    ax2.legend(frameon=False, fontsize=8)
    _style(ax2, "Stopping criterion  |Iₖ − Iₖ₋₁|", "iteration (n doubles each time)", "difference")
