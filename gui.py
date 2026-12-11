"""
Math 3 - Numerical Analysis Project
Part 2: GUI (Tkinter + Matplotlib) - professional theme

Put this file in the same folder as Open_Method.py and run:
    python gui.py
"""

import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from Open_Method import build_functions, compare_methods, validate_inputs

# ----------------------------------------------------------------------
# Design tokens
# ----------------------------------------------------------------------
FONT = "Segoe UI"
MONO = "Consolas"

C_BG = "#F3F5F9"          # window background
C_CARD = "#FFFFFF"        # cards / tables / plots
C_BORDER = "#DCE2EC"
C_TEXT = "#1B2433"
C_MUTED = "#6B7689"

C_SIDE = "#14202E"        # sidebar
C_SIDE_2 = "#1D2D42"      # sidebar secondary surface
C_SIDE_TEXT = "#E8EDF5"
C_SIDE_MUTED = "#8FA1B8"

C_ACCENT = "#2563EB"
C_ACCENT_HOVER = "#1D4ED8"
C_OK = "#16A34A"
C_BAD = "#DC2626"

NEWTON_COLOR = "#2563EB"
SECANT_COLOR = "#E4572E"
ROW_ALT = "#F7F9FC"
ROW_SELECT = "#DBE7FF"


def fmt(v, key=""):
    """Format a value for display in tables."""
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if key == "Time (s)":
            return f"{v:.3e}"
        return f"{v:.10g}"
    return str(v)


def parse_number(name, text, as_int=False):
    text = text.strip()
    if not text:
        raise ValueError(f"Please enter {name}.")
    try:
        return int(text) if as_int else float(text)
    except ValueError:
        kind = "a whole number" if as_int else "a number"
        raise ValueError(f"{name} must be {kind} (you typed: '{text}').")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Math 3 - Newton-Raphson vs Secant")
        self.geometry("1280x780")
        self.minsize(1050, 660)
        self.configure(bg=C_BG)

        self.v_f = tk.StringVar()
        self.v_df = tk.StringVar()
        self.v_x0 = tk.StringVar()
        self.v_x1 = tk.StringVar()
        self.v_tol = tk.StringVar(value="0.01")
        self.v_iter = tk.StringVar(value="100")
        self.v_dfauto = tk.StringVar(value="Computed automatically after Run")

        self._setup_style()
        self._build_left_panel()
        self._build_right_panel()
        self.bind("<Return>", lambda e: self.on_run())

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------
    def _setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")

        s.configure(".", font=(FONT, 10), background=C_BG, foreground=C_TEXT)

        # Entries (light fields on the dark sidebar)
        s.configure("Side.TEntry", fieldbackground="#F8FAFD",
                    foreground=C_TEXT, bordercolor=C_SIDE_2,
                    lightcolor=C_SIDE_2, darkcolor=C_SIDE_2, padding=(8, 6),
                    insertcolor=C_TEXT)
        s.map("Side.TEntry",
              bordercolor=[("focus", C_ACCENT)],
              lightcolor=[("focus", C_ACCENT)],
              darkcolor=[("focus", C_ACCENT)])

        # Buttons
        s.configure("Accent.TButton", background=C_ACCENT, foreground="white",
                    font=(FONT, 10, "bold"), padding=(14, 8), borderwidth=0,
                    focusthickness=0, relief="flat")
        s.map("Accent.TButton",
              background=[("pressed", C_ACCENT_HOVER),
                          ("active", C_ACCENT_HOVER)])
        s.configure("Ghost.TButton", background=C_SIDE_2,
                    foreground=C_SIDE_TEXT, font=(FONT, 10), padding=(14, 8),
                    borderwidth=0, focusthickness=0, relief="flat")
        s.map("Ghost.TButton",
              background=[("pressed", "#2A3F5C"), ("active", "#2A3F5C")])

        # Notebook
        s.configure("TNotebook", background=C_BG, borderwidth=0,
                    tabmargins=(0, 0, 0, 0))
        s.configure("TNotebook.Tab", background="#E6EAF2",
                    foreground=C_MUTED, padding=(16, 9),
                    font=(FONT, 10), borderwidth=0)
        s.map("TNotebook.Tab",
              background=[("selected", C_CARD), ("active", "#EEF1F7")],
              foreground=[("selected", C_ACCENT), ("active", C_TEXT)],
              font=[("selected", (FONT, 10, "bold"))])

        # Tables
        s.configure("Treeview", background=C_CARD, fieldbackground=C_CARD,
                    foreground=C_TEXT, rowheight=30, borderwidth=0,
                    font=(FONT, 10))
        s.map("Treeview",
              background=[("selected", ROW_SELECT)],
              foreground=[("selected", C_TEXT)])
        s.configure("Treeview.Heading", background=C_SIDE,
                    foreground="white", font=(FONT, 10, "bold"),
                    padding=(8, 8), relief="flat", borderwidth=0)
        s.map("Treeview.Heading", background=[("active", C_SIDE_2)])

        # Scrollbars
        for orient in ("Vertical", "Horizontal"):
            s.configure(f"{orient}.TScrollbar", background="#C9D1DF",
                        troughcolor=C_BG, bordercolor=C_BG,
                        arrowcolor=C_MUTED, relief="flat")

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_left_panel(self):
        left = tk.Frame(self, bg=C_SIDE, padx=20, pady=18)
        left.pack(side="left", fill="y")

        tk.Label(left, text="Newton-Raphson", bg=C_SIDE, fg="white",
                 font=(FONT, 16, "bold")).pack(anchor="w")
        tk.Label(left, text="vs Secant method", bg=C_SIDE, fg=C_SIDE_MUTED,
                 font=(FONT, 10)).pack(anchor="w", pady=(0, 14))

        def field(label, var, hint=""):
            tk.Label(left, text=label, bg=C_SIDE, fg=C_SIDE_TEXT,
                     font=(FONT, 10, "bold")).pack(anchor="w", pady=(10, 3))
            e = ttk.Entry(left, textvariable=var, width=34, style="Side.TEntry")
            e.pack(anchor="w", fill="x")
            if hint:
                tk.Label(left, text=hint, bg=C_SIDE, fg=C_SIDE_MUTED,
                         font=(FONT, 8), wraplength=290,
                         justify="left").pack(anchor="w", pady=(3, 0))
            return e

        field("f(x)", self.v_f, "e.g.  x^3 - x - 2     cos(x) - x     exp(x) - 3x")
        field("f'(x)  (optional)", self.v_df,
              "Leave empty to compute the derivative automatically")
        field("x0  (starting point)", self.v_x0)
        field("x1  (second point for Secant)", self.v_x1,
              "Must be different from x0")
        field("Tolerance (%)", self.v_tol,
              "0.01 means stop when Error % < 0.01%")
        field("Max iterations", self.v_iter)

        btns = tk.Frame(left, bg=C_SIDE)
        btns.pack(fill="x", pady=(20, 6))
        ttk.Button(btns, text="Run", command=self.on_run,
                   style="Accent.TButton").pack(side="left", fill="x",
                                                expand=True, padx=(0, 8))
        ttk.Button(btns, text="Clear", command=self.on_clear,
                   style="Ghost.TButton").pack(side="left")

        # Parsed function card
        tk.Label(left, text="Parsed functions", bg=C_SIDE, fg=C_SIDE_TEXT,
                 font=(FONT, 10, "bold")).pack(anchor="w", pady=(16, 4))
        self.lbl_funcs = tk.Label(left, textvariable=self.v_dfauto,
                                  bg=C_SIDE_2, fg="#BFD4FF",
                                  font=(MONO, 10), justify="left",
                                  anchor="w", wraplength=290,
                                  padx=10, pady=8)
        self.lbl_funcs.pack(fill="x")

        # Status
        tk.Label(left, text="Status", bg=C_SIDE, fg=C_SIDE_TEXT,
                 font=(FONT, 10, "bold")).pack(anchor="w", pady=(16, 4))
        self.lbl_status_n = tk.Label(left, text="-", bg=C_SIDE,
                                     fg=C_SIDE_MUTED, wraplength=290,
                                     justify="left", font=(FONT, 9))
        self.lbl_status_n.pack(anchor="w")
        self.lbl_status_s = tk.Label(left, text="", bg=C_SIDE,
                                     fg=C_SIDE_MUTED, wraplength=290,
                                     justify="left", font=(FONT, 9))
        self.lbl_status_s.pack(anchor="w", pady=(2, 0))

    def _build_right_panel(self):
        right = tk.Frame(self, bg=C_BG, padx=18, pady=16)
        right.pack(side="left", fill="both", expand=True)

        header = tk.Frame(right, bg=C_BG)
        header.pack(fill="x", pady=(0, 10))
        tk.Label(header, text="Results", bg=C_BG, fg=C_TEXT,
                 font=(FONT, 16, "bold")).pack(side="left")
        legend = tk.Frame(header, bg=C_BG)
        legend.pack(side="right")
        for name, color in (("Newton-Raphson", NEWTON_COLOR),
                            ("Secant", SECANT_COLOR)):
            tk.Label(legend, text="\u25CF", fg=color, bg=C_BG,
                     font=(FONT, 12)).pack(side="left", padx=(12, 2))
            tk.Label(legend, text=name, fg=C_MUTED, bg=C_BG,
                     font=(FONT, 10)).pack(side="left")

        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)

        # Summary tab
        tab_sum = tk.Frame(self.nb, bg=C_CARD, padx=14, pady=14)
        self.nb.add(tab_sum, text="Comparison")
        box = tk.Frame(tab_sum, bg=C_BORDER, padx=1, pady=1)
        box.pack(fill="x")
        self.tree_sum = ttk.Treeview(
            box, columns=("metric", "newton", "secant"),
            show="headings", height=11, selectmode="browse")
        for col, title, w, anchor in (("metric", "Metric", 170, "w"),
                                      ("newton", "Newton-Raphson", 240, "center"),
                                      ("secant", "Secant", 240, "center")):
            self.tree_sum.heading(col, text=title)
            self.tree_sum.column(col, width=w, minwidth=120, anchor=anchor,
                                 stretch=True)
        self._zebra(self.tree_sum)
        self.tree_sum.pack(fill="x")

        # Verdict card with accent bar
        verdict = tk.Frame(tab_sum, bg="#EEF4FF")
        verdict.pack(fill="x", pady=(16, 0))
        tk.Frame(verdict, bg=C_ACCENT, width=5).pack(side="left", fill="y")
        self.lbl_verdict = tk.Label(verdict, text="Run a comparison to see "
                                    "the conclusion.", bg="#EEF4FF",
                                    fg=C_TEXT, wraplength=820,
                                    justify="left", anchor="w",
                                    font=(FONT, 10), padx=14, pady=12)
        self.lbl_verdict.pack(side="left", fill="x", expand=True)

        # Iteration tables
        self.tree_newton = self._make_table_tab("Newton-Raphson table")
        self.tree_secant = self._make_table_tab("Secant table")

        # Graph tabs
        self.fig_func, self.canvas_func = self._make_plot_tab("Function plot")
        self.fig_conv, self.canvas_conv = self._make_plot_tab("Convergence")
        self.fig_bars, self.canvas_bars = self._make_plot_tab("Iterations & cost")

    @staticmethod
    def _zebra(tree):
        tree.tag_configure("odd", background=C_CARD)
        tree.tag_configure("even", background=ROW_ALT)

    def _make_table_tab(self, title):
        tab = tk.Frame(self.nb, bg=C_CARD, padx=14, pady=14)
        self.nb.add(tab, text=title)
        tree = ttk.Treeview(tab, show="headings")
        sy = ttk.Scrollbar(tab, orient="vertical", command=tree.yview)
        sx = ttk.Scrollbar(tab, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)
        self._zebra(tree)
        return tree

    def _make_plot_tab(self, title):
        tab = tk.Frame(self.nb, bg=C_CARD, padx=8, pady=8)
        self.nb.add(tab, text=title)
        fig = Figure(figsize=(7, 5), dpi=100, facecolor=C_CARD)
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.get_tk_widget().configure(bg=C_CARD, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    @staticmethod
    def _style_ax(ax):
        ax.set_facecolor(C_CARD)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(C_BORDER)
        ax.tick_params(colors=C_MUTED, labelsize=9)
        ax.xaxis.label.set_color(C_TEXT)
        ax.yaxis.label.set_color(C_TEXT)
        ax.title.set_color(C_TEXT)
        ax.title.set_fontweight("bold")
        ax.grid(alpha=0.35, color=C_BORDER)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def on_clear(self):
        for v in (self.v_f, self.v_df, self.v_x0, self.v_x1):
            v.set("")
        self.v_tol.set("0.01")
        self.v_iter.set("100")
        self.v_dfauto.set("Computed automatically after Run")
        self.lbl_status_n.config(text="-", fg=C_SIDE_MUTED)
        self.lbl_status_s.config(text="")
        self.lbl_verdict.config(text="Run a comparison to see the conclusion.")
        for tree in (self.tree_sum, self.tree_newton, self.tree_secant):
            tree.delete(*tree.get_children())
        for fig, canvas in ((self.fig_func, self.canvas_func),
                            (self.fig_conv, self.canvas_conv),
                            (self.fig_bars, self.canvas_bars)):
            fig.clear()
            canvas.draw()

    def on_run(self):
        # ---- read and validate input ----
        try:
            f_str = self.v_f.get().strip()
            if not f_str:
                raise ValueError("Please enter f(x).")
            x0 = parse_number("x0", self.v_x0.get())
            x1 = parse_number("x1", self.v_x1.get())
            tol = parse_number("Tolerance (%)", self.v_tol.get())
            max_iter = parse_number("Max iterations", self.v_iter.get(),
                                    as_int=True)
            validate_inputs(x0, x1, tol, max_iter)
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return

        try:
            f, df, f_expr, df_expr = build_functions(f_str, self.v_df.get())
        except Exception as e:
            messagebox.showerror(
                "Could not read the function",
                f"Check how you typed f(x) / f'(x).\n\nDetails: {e}")
            return

        # make sure f can be evaluated at the starting points
        try:
            f(x0)
            f(x1)
        except Exception as e:
            messagebox.showerror(
                "Invalid starting point",
                f"f(x) cannot be evaluated at x0 or x1.\n\nDetails: {e}")
            return

        self.v_dfauto.set(f"f(x)  = {f_expr}\nf'(x) = {df_expr}")

        # ---- run both methods ----
        results, rows = compare_methods(f, df, x0, x1, tol, max_iter)
        newton, secant = results

        # ---- update UI ----
        self._fill_summary(rows, results)
        self._fill_table(self.tree_newton, newton.history)
        self._fill_table(self.tree_secant, secant.history)
        self._plot_function(f, results, x0, x1)
        self._plot_convergence(results)
        self._plot_bars(results)

        for lbl, res in ((self.lbl_status_n, newton),
                         (self.lbl_status_s, secant)):
            lbl.config(text=f"\u25CF {res.method}: {res.message}",
                       fg="#4ADE80" if res.converged else "#F87171")
        self.nb.select(0)

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    def _fill_summary(self, rows, results):
        self.tree_sum.delete(*self.tree_sum.get_children())
        keys = [k for k in rows[0].keys() if k != "Method"]
        for i, k in enumerate(keys):
            self.tree_sum.insert("", "end",
                                 tags=("even" if i % 2 else "odd",),
                                 values=(k, fmt(rows[0].get(k), k),
                                         fmt(rows[1].get(k), k)))
        self.lbl_verdict.config(text=self._verdict(results))

    @staticmethod
    def _verdict(results):
        n, s = results
        if not (n.converged and s.converged):
            parts = []
            if not n.converged:
                parts.append(f"Newton-Raphson did not converge ({n.message})")
            if not s.converged:
                parts.append(f"Secant did not converge ({s.message})")
            return "Conclusion: " + "; ".join(parts) + "."

        def pick(a, b, name_a, name_b, what):
            if a < b:
                return f"{name_a} needed {what} ({a:g} vs {b:g})"
            if b < a:
                return f"{name_b} needed {what} ({b:g} vs {a:g})"
            return f"Both needed the same {what} ({a:g})"

        lines = [
            pick(n.iterations, s.iterations, "Newton-Raphson", "Secant",
                 "fewer iterations"),
            pick(n.total_evals, s.total_evals, "Newton-Raphson", "Secant",
                 "fewer function evaluations"),
        ]
        if n.time_sec < s.time_sec:
            lines.append("Newton-Raphson was faster in time")
        elif s.time_sec < n.time_sec:
            lines.append("Secant was faster in time")
        return "Conclusion:\n\u2022 " + "\n\u2022 ".join(lines) + "."

    @staticmethod
    def _fill_table(tree, history):
        tree.delete(*tree.get_children())
        if not history:
            tree["columns"] = ("info",)
            tree.heading("info", text="Info")
            tree.column("info", width=300)
            tree.insert("", "end", values=("No iterations were performed.",))
            return
        cols = list(history[0].keys())
        tree["columns"] = cols
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=130, minwidth=90, anchor="center",
                        stretch=True)
        for i, h in enumerate(history):
            tree.insert("", "end", tags=("even" if i % 2 else "odd",),
                        values=[fmt(h[c]) for c in cols])

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    def _plot_function(self, f, results, x0, x1):
        newton, secant = results
        pts = [x0, x1] + [r.root for r in results
                          if r.converged and r.root is not None]
        lo, hi = min(pts), max(pts)
        pad = max(1.0, 0.3 * (hi - lo))
        lo, hi = lo - pad, hi + pad

        xs = np.linspace(lo, hi, 500)
        ys = []
        for v in xs:
            try:
                ys.append(float(f(float(v))))
            except Exception:
                ys.append(float("nan"))
        ys = np.array(ys)
        ys[np.abs(ys) > 1e6] = np.nan

        self.fig_func.clear()
        ax = self.fig_func.add_subplot(111)
        self._style_ax(ax)
        ax.plot(xs, ys, color="#1B2433", lw=2, label="f(x)")
        ax.axhline(0, color=C_MUTED, lw=0.9)

        for res, color, marker in ((newton, NEWTON_COLOR, "o"),
                                   (secant, SECANT_COLOR, "s")):
            px = [h["x_n"] for h in res.history if lo <= h["x_n"] <= hi]
            py = [h["f(x_n)"] for h in res.history if lo <= h["x_n"] <= hi]
            if px:
                ax.scatter(px, py, color=color, marker=marker, s=40,
                           zorder=3, edgecolors="white", linewidths=0.8,
                           label=f"{res.method} iterates")
            if res.converged and res.root is not None:
                ax.scatter([res.root], [0], color=color, marker="*", s=220,
                           edgecolors="#1B2433", zorder=4,
                           label=f"{res.method} root = {res.root:.8g}")

        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title("Function and iterates")
        leg = ax.legend(fontsize=8, frameon=True, facecolor=C_CARD,
                        edgecolor=C_BORDER)
        leg.get_frame().set_linewidth(0.8)
        self.fig_func.tight_layout()
        self.canvas_func.draw()

    def _plot_convergence(self, results):
        self.fig_conv.clear()
        ax = self.fig_conv.add_subplot(111)
        self._style_ax(ax)
        drew = False
        for res, color, marker in ((results[0], NEWTON_COLOR, "o"),
                                   (results[1], SECANT_COLOR, "s")):
            if not res.history:
                continue
            its = [h["Iteration"] for h in res.history]
            errs = [max(h["Error %"], 1e-16) for h in res.history]
            ax.semilogy(its, errs, marker=marker, color=color, lw=2,
                        markersize=6, markeredgecolor="white",
                        label=res.method)
            drew = True
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Error % (log scale)")
        ax.set_title("Convergence: Error % per iteration")
        ax.grid(alpha=0.35, which="both", color=C_BORDER)
        if drew:
            ax.legend(frameon=True, facecolor=C_CARD, edgecolor=C_BORDER)
        self.fig_conv.tight_layout()
        self.canvas_conv.draw()

    def _plot_bars(self, results):
        self.fig_bars.clear()
        names = [r.method for r in results]
        colors = [NEWTON_COLOR, SECANT_COLOR]

        ax1 = self.fig_bars.add_subplot(121)
        ax2 = self.fig_bars.add_subplot(122)
        for ax, vals, title in (
                (ax1, [r.iterations for r in results], "Iterations"),
                (ax2, [r.total_evals for r in results],
                 "Total evaluations (f + f')")):
            self._style_ax(ax)
            bars = ax.bar(names, vals, color=colors, width=0.55)
            ax.bar_label(bars, color=C_TEXT, fontweight="bold", padding=3)
            ax.set_title(title)
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(alpha=0.35, axis="y", color=C_BORDER)
            ax.grid(False, axis="x")
            ax.margins(y=0.15)
        self.fig_bars.tight_layout()
        self.canvas_bars.draw()


if __name__ == "__main__":
    App().mainloop()