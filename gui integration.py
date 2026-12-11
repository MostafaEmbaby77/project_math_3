"""
gui.py - Numerical Integration Lab (Trapezoidal vs Simpson)
Run:  python gui.py
Needs: numpy, matplotlib (scipy optional).  Tkinter ships with Python.
"""
import csv
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import integration as core
import plots

# ---------------------------------------------------------------- theme
FONT = "Segoe UI"
BG = "#F1F5F9"        # window background
CARD = "#FFFFFF"      # panels
SURFACE = "#F8FAFC"   # light tinted boxes
BORDER = "#E2E8F0"
HEADER = "#0F172A"
HEADER_SUB = "#94A3B8"
DARK = "#0F172A"
TEXT = "#334155"
MUTED = "#64748B"
ACCENT = "#2563EB"
ACCENT_HOVER = "#1D4ED8"
TRAP = plots.C["trap"]
SIMP = plots.C["simp"]
DANGER = "#DC2626"
SUCCESS = "#059669"

EXAMPLES = {
    "sin(x)·e^(−x)   [0, π]": ("sin(x)*exp(-x)", "0", "pi"),
    "x²   [0, 3]": ("x^2", "0", "3"),
    "x³   [0, 2]  (Simpson is exact)": ("x^3", "0", "2"),
    "e^(−x²)   [−2, 2]": ("exp(-x^2)", "-2", "2"),
    "1/(1+x²)   [0, 1]": ("1/(1+x^2)", "0", "1"),
    "√x   [0, 4]": ("sqrt(x)", "0", "4"),
    "ln(x)   [1, e]": ("ln(x)", "1", "e"),
}
DEFAULTS = {"f": "sin(x)*exp(-x)", "a": "0", "b": "pi", "n": "10", "tol": "1e-6"}
MAX_ITER = 20
MAX_N = 1_000_000


# ---------------------------------------------------------------- small widgets
class FlatButton(tk.Label):
    """Label-based button: looks the same on every OS."""

    def __init__(self, parent, text, command, bg, fg="white", hover=None, bold=True):
        super().__init__(parent, text=text, bg=bg, fg=fg, cursor="hand2",
                         font=(FONT, 10, "bold" if bold else "normal"), pady=9, padx=14)
        self._bg, self._hover, self._cmd = bg, hover or bg, command
        self.bind("<Enter>", lambda e: self.config(bg=self._hover))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg))
        self.bind("<Button-1>", lambda e: self._cmd())


class Card(tk.Frame):
    """Small result card with a colored accent strip."""

    def __init__(self, parent, title, accent):
        super().__init__(parent, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1)
        tk.Frame(self, bg=accent, width=5).pack(side="left", fill="y")
        inner = tk.Frame(self, bg=SURFACE)
        inner.pack(side="left", fill="both", expand=True, padx=12, pady=10)
        tk.Label(inner, text=title.upper(), bg=SURFACE, fg=MUTED, anchor="w",
                 font=(FONT, 8, "bold")).pack(fill="x")
        self.value = tk.Label(inner, text="—", bg=SURFACE, fg=DARK, anchor="w",
                              font=(FONT, 15, "bold"))
        self.value.pack(fill="x")
        self.sub = tk.Label(inner, text="", bg=SURFACE, fg=MUTED, anchor="w", font=(FONT, 9))
        self.sub.pack(fill="x")

    def set(self, value, sub=""):
        self.value.config(text=value)
        self.sub.config(text=sub)


def make_table(parent, columns, height):
    """columns: list of (id, heading, width, anchor). Returns (frame, tree)."""
    frame = tk.Frame(parent, bg=CARD)
    tree = ttk.Treeview(frame, columns=[c[0] for c in columns], show="headings",
                        height=height, selectmode="browse")
    for cid, head, width, anchor in columns:
        tree.heading(cid, text=head, anchor=anchor)
        tree.column(cid, width=width, minwidth=60, anchor=anchor, stretch=True)
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    tree.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")
    tree.tag_configure("odd", background=SURFACE)
    tree.tag_configure("even", background=CARD)
    tree.tag_configure("trap", foreground="#B45309")
    tree.tag_configure("simp", foreground="#1D4ED8")
    return frame, tree


def fill_table(tree, rows, tags=None):
    tree.delete(*tree.get_children())
    for i, row in enumerate(rows):
        tag = tags[i] if tags else ("odd" if i % 2 else "even")
        tree.insert("", "end", values=row, tags=(tag,))


def make_plot(parent):
    fig = Figure(figsize=(9, 4.6), dpi=100, facecolor="white")
    fig.set_layout_engine("constrained")
    canvas = FigureCanvasTkAgg(fig, master=parent)
    toolbar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
    toolbar.update()
    toolbar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return fig, canvas


def section_title(parent, text):
    tk.Label(parent, text=text, bg=CARD, fg=DARK, anchor="w",
             font=(FONT, 11, "bold")).pack(fill="x", pady=(12, 6))


# ---------------------------------------------------------------- analysis helpers
def avg_order(rows):
    vals = [r["order"] for r in rows if r["order"] is not None and r["abs_error"] > 1e-11]
    vals = vals[-4:]
    return sum(vals) / len(vals) if vals else None


def build_analysis(rows, table, iters, tol, n):
    t, s = rows[0], rows[1]
    et, es = t["abs_error"], s["abs_error"]
    out = []
    if es <= 1e-14 and et <= 1e-14:
        out.append(f"Accuracy: at n = {n}, both methods are exact to machine precision "
                   f"(errors ≈ {max(et, es):.1e}) for this integrand.")
    elif es <= 1e-14 < et:
        out.append(f"Accuracy: at n = {n}, Simpson's rule is exact to machine precision for this "
                   f"function, while the Trapezoidal rule has an error of {et:.2e}.")
    elif es < et:
        out.append(f"Accuracy: at n = {n}, Simpson's error ({es:.2e}) is about {et / es:.3g}x smaller "
                   f"than the Trapezoidal error ({et:.2e}).")
    elif et < es:
        out.append(f"Accuracy: at n = {n}, the Trapezoidal rule was more accurate here "
                   f"({et:.2e} vs {es:.2e}); this can happen with non-smooth or periodic integrands.")
    else:
        out.append(f"Accuracy: both methods have the same error ({et:.2e}) at n = {n}.")

    pt, ps = avg_order(table["Trapezoidal"]), avg_order(table["Simpson"])
    fmt = lambda p: "n/a" if p is None else f"{p:.2f}"
    msg = (f"Convergence: observed order ≈ {fmt(pt)} for Trapezoidal (theory 2) and "
           f"≈ {fmt(ps)} for Simpson (theory 4).")
    if pt is not None and ps is not None:
        msg += (f" Halving h reduces the error by about {2 ** pt:.3g}x (Trapezoidal) and "
                f"{2 ** ps:.3g}x (Simpson).")
    if (pt is not None and pt < 1.8) or (ps is not None and ps < 3.5):
        msg += (" The order is below theory, which usually means f(x) is not smooth enough "
                "(e.g. a singular derivative at an endpoint, like sqrt(x) at 0).")
    out.append(msg)

    ti, si = iters["Trapezoidal"], iters["Simpson"]
    if ti["converged"] and si["converged"]:
        ratio = ti["evals"] / si["evals"]
        who = "Simpson" if ratio >= 1 else "Trapezoidal"
        r = ratio if ratio >= 1 else 1 / ratio
        tail = ("both needed the same number of evaluations." if r < 1.05 else
                f"i.e. {r:.3g}x fewer evaluations with {who}.")
        out.append(f"Efficiency: to reach tolerance {tol:g}, Trapezoidal needed {ti['iterations']} "
                   f"iteration(s) ({ti['evals']:,} evaluations) and Simpson {si['iterations']} "
                   f"({si['evals']:,}); {tail}")
    else:
        for name, res in iters.items():
            if not res["converged"]:
                out.append(f"Efficiency: {name} did not reach tolerance {tol:g} within "
                           f"{MAX_ITER} doublings (n = {res['n']:,}).")
    out.append("Cost: at a fixed n both methods use n + 1 evaluations, so Simpson's advantage "
               "comes from accuracy per evaluation, not from raw speed.")
    out.append("Conclusion: Simpson's rule is preferable for smooth functions; the Trapezoidal rule "
               "is simpler and still reliable for rough or non-smooth integrands.")
    return out


# ---------------------------------------------------------------- main window
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Numerical Integration Lab — Trapezoidal vs Simpson")
        self.geometry("1340x840")
        self.minsize(1180, 740)
        self.configure(bg=BG)
        self.last = None
        self._setup_style()
        self._build_header()
        self._build_statusbar()
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(14, 8))
        self._build_sidebar(body)
        self._build_tabs(body)
        self.after(250, self.calculate)

    # ---------------- style
    def _setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        s.configure("TNotebook.Tab", background=BORDER, foreground=MUTED, borderwidth=0,
                    padding=(20, 10), font=(FONT, 10, "bold"))
        s.map("TNotebook.Tab", background=[("selected", CARD)],
              foreground=[("selected", ACCENT)])
        s.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT,
                    rowheight=28, borderwidth=0, font=(FONT, 10))
        s.configure("Treeview.Heading", background="#1E293B", foreground="white",
                    font=(FONT, 9, "bold"), relief="flat", padding=7)
        s.map("Treeview.Heading", background=[("active", "#334155")])
        s.map("Treeview", background=[("selected", "#DBEAFE")],
              foreground=[("selected", DARK)])
        for name in ("Input.TEntry", "Input.TCombobox"):
            s.configure(name, fieldbackground=SURFACE, foreground=DARK, padding=(8, 6),
                        bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
            s.map(name, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
                  darkcolor=[("focus", ACCENT)])
        s.configure("Vertical.TScrollbar", background=BORDER, troughcolor=SURFACE,
                    bordercolor=SURFACE, arrowcolor=MUTED)

    # ---------------- header / status bar
    def _build_header(self):
        bar = tk.Frame(self, bg=HEADER)
        bar.pack(fill="x")
        left = tk.Frame(bar, bg=HEADER)
        left.pack(side="left", padx=22, pady=14)
        tk.Label(left, text="Numerical Integration Lab", bg=HEADER, fg="white",
                 font=(FONT, 18, "bold")).pack(anchor="w")
        tk.Label(left, text="Trapezoidal Rule  vs  Simpson's 1/3 Rule  —  implementation, "
                            "comparison and visualization",
                 bg=HEADER, fg=HEADER_SUB, font=(FONT, 10)).pack(anchor="w")
        legend = tk.Frame(bar, bg=HEADER)
        legend.pack(side="right", padx=22)
        for color, label in ((TRAP, "Trapezoidal"), (SIMP, "Simpson")):
            tk.Label(legend, text="●", fg=color, bg=HEADER, font=(FONT, 13)).pack(side="left")
            tk.Label(legend, text=label, fg="white", bg=HEADER,
                     font=(FONT, 10)).pack(side="left", padx=(3, 14))
        tk.Frame(self, bg=ACCENT, height=3).pack(fill="x")

    def _build_statusbar(self):
        bar = tk.Frame(self, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        bar.pack(side="bottom", fill="x")
        self.status = tk.Label(bar, text="Ready", bg=CARD, fg=MUTED, anchor="w",
                               font=(FONT, 9), padx=16, pady=6)
        self.status.pack(fill="x")

    def _set_status(self, text, kind="info"):
        color = {"info": MUTED, "ok": SUCCESS, "error": DANGER}[kind]
        self.status.config(text=text, fg=color)

    # ---------------- sidebar (inputs)
    def _build_sidebar(self, parent):
        side = tk.Frame(parent, bg=CARD, width=330, highlightbackground=BORDER,
                        highlightthickness=1)
        side.pack(side="left", fill="y", padx=(0, 14))
        side.pack_propagate(False)
        box = tk.Frame(side, bg=CARD)
        box.pack(fill="both", expand=True, padx=20, pady=16)

        tk.Label(box, text="Problem Setup", bg=CARD, fg=DARK, anchor="w",
                 font=(FONT, 14, "bold")).pack(fill="x")
        tk.Label(box, text="Enter any function and its parameters.", bg=CARD, fg=MUTED,
                 anchor="w", font=(FONT, 9)).pack(fill="x", pady=(0, 6))

        self.var_f = tk.StringVar(value=DEFAULTS["f"])
        self.var_a = tk.StringVar(value=DEFAULTS["a"])
        self.var_b = tk.StringVar(value=DEFAULTS["b"])
        self.var_n = tk.StringVar(value=DEFAULTS["n"])
        self.var_tol = tk.StringVar(value=DEFAULTS["tol"])
        self.var_exact = tk.StringVar(value="")

        self._label(box, "FUNCTION  f(x)")
        e = ttk.Entry(box, textvariable=self.var_f, style="Input.TEntry", font=("Consolas", 12))
        e.pack(fill="x")
        tk.Label(box, text="Use x, + − * / ^, sin cos tan exp ln log sqrt abs, pi, e",
                 bg=CARD, fg=MUTED, anchor="w", wraplength=280, justify="left",
                 font=(FONT, 8)).pack(fill="x", pady=(4, 0))

        self._label(box, "LOAD AN EXAMPLE (optional)")
        combo = ttk.Combobox(box, values=list(EXAMPLES), state="readonly",
                             style="Input.TCombobox", font=(FONT, 10))
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda ev: self._load_example(combo.get()))

        self._label(box, "INTEGRATION LIMITS")
        row = tk.Frame(box, bg=CARD)
        row.pack(fill="x")
        row.columnconfigure((0, 1), weight=1, uniform="lim")
        self._small_entry(row, "a (lower)", self.var_a, 0)
        self._small_entry(row, "b (upper)", self.var_b, 1)

        self._label(box, "PARAMETERS")
        row2 = tk.Frame(box, bg=CARD)
        row2.pack(fill="x")
        row2.columnconfigure((0, 1), weight=1, uniform="par")
        self._small_entry(row2, "n (sub-intervals)", self.var_n, 0)
        self._small_entry(row2, "tolerance", self.var_tol, 1)

        self._label(box, "EXACT VALUE (optional)")
        ttk.Entry(box, textvariable=self.var_exact, style="Input.TEntry",
                  font=(FONT, 11)).pack(fill="x")
        tk.Label(box, text="Leave empty to compute a high-accuracy reference automatically.",
                 bg=CARD, fg=MUTED, anchor="w", wraplength=280, justify="left",
                 font=(FONT, 8)).pack(fill="x", pady=(4, 0))

        FlatButton(box, "▶  CALCULATE & COMPARE", self.calculate, ACCENT,
                   hover=ACCENT_HOVER).pack(fill="x", pady=(22, 8))
        row3 = tk.Frame(box, bg=CARD)
        row3.pack(fill="x")
        row3.columnconfigure((0, 1), weight=1, uniform="btn")
        FlatButton(row3, "Reset", self.reset, BORDER, fg=TEXT, hover="#CBD5E1").grid(
            row=0, column=0, sticky="ew", padx=(0, 4))
        FlatButton(row3, "Export CSV", self.export_csv, BORDER, fg=TEXT, hover="#CBD5E1").grid(
            row=0, column=1, sticky="ew", padx=(4, 0))

        self.bind("<Return>", lambda ev: self.calculate())

    def _label(self, parent, text):
        tk.Label(parent, text=text, bg=CARD, fg=MUTED, anchor="w",
                 font=(FONT, 8, "bold")).pack(fill="x", pady=(14, 4))

    def _small_entry(self, parent, caption, var, col):
        cell = tk.Frame(parent, bg=CARD)
        cell.grid(row=0, column=col, sticky="ew", padx=(0, 6) if col == 0 else (6, 0))
        tk.Label(cell, text=caption, bg=CARD, fg=TEXT, anchor="w",
                 font=(FONT, 9)).pack(fill="x")
        ttk.Entry(cell, textvariable=var, style="Input.TEntry",
                  font=(FONT, 11)).pack(fill="x")

    def _load_example(self, name):
        f, a, b = EXAMPLES[name]
        self.var_f.set(f)
        self.var_a.set(a)
        self.var_b.set(b)
        self.var_exact.set("")
        self.calculate()

    def reset(self):
        self.var_f.set(DEFAULTS["f"])
        self.var_a.set(DEFAULTS["a"])
        self.var_b.set(DEFAULTS["b"])
        self.var_n.set(DEFAULTS["n"])
        self.var_tol.set(DEFAULTS["tol"])
        self.var_exact.set("")
        self.calculate()

    # ---------------- tabs (results)
    def _build_tabs(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(side="left", fill="both", expand=True)
        tabs = {}
        for key, title in (("vis", "  Visualization  "), ("cmp", "  Comparison  "),
                           ("conv", "  Convergence  "), ("eff", "  Efficiency  ")):
            frame = tk.Frame(nb, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            nb.add(frame, text=title)
            tabs[key] = tk.Frame(frame, bg=CARD)
            tabs[key].pack(fill="both", expand=True, padx=16, pady=12)

        # 1) visualization
        self.fig_vis, self.cv_vis = make_plot(tabs["vis"])

        # 2) comparison
        t = tabs["cmp"]
        cards = tk.Frame(t, bg=CARD)
        cards.pack(fill="x", pady=(0, 4))
        cards.columnconfigure((0, 1, 2, 3), weight=1, uniform="card")
        self.card_ref = Card(cards, "Reference value", "#10B981")
        self.card_trap = Card(cards, "Trapezoidal", TRAP)
        self.card_simp = Card(cards, "Simpson", SIMP)
        self.card_win = Card(cards, "More accurate", DARK)
        for i, c in enumerate((self.card_ref, self.card_trap, self.card_simp, self.card_win)):
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))

        section_title(t, "Same number of sub-intervals")
        frame, self.tbl_fixed = make_table(t, [
            ("m", "Method", 110, "w"), ("n", "n", 60, "e"), ("v", "Approximation", 150, "e"),
            ("x", "Reference", 150, "e"), ("ae", "Absolute error", 120, "e"),
            ("re", "Relative error", 120, "e"), ("ev", "Evaluations", 90, "e"),
            ("tm", "Time (ms)", 90, "e")], height=2)
        frame.pack(fill="x")

        section_title(t, "Iterations until tolerance is reached (n doubles each step)")
        frame, self.tbl_tol = make_table(t, [
            ("m", "Method", 110, "w"), ("it", "Iterations", 90, "e"), ("n", "Final n", 100, "e"),
            ("ev", "Evaluations", 110, "e"), ("v", "Approximation", 160, "e"),
            ("ok", "Converged", 90, "center")], height=2)
        frame.pack(fill="x")

        section_title(t, "Analysis")
        self.txt = tk.Text(t, height=9, wrap="word", bg=SURFACE, fg=TEXT, relief="flat",
                           font=(FONT, 10), padx=14, pady=10, spacing3=5,
                           highlightthickness=1, highlightbackground=BORDER, cursor="arrow")
        self.txt.pack(fill="both", expand=True)
        self.txt.config(state="disabled")

        # 3) convergence
        t = tabs["conv"]
        plot_box = tk.Frame(t, bg=CARD)
        plot_box.pack(fill="both", expand=True)
        self.fig_conv, self.cv_conv = make_plot(plot_box)
        frame, self.tbl_conv = make_table(t, [
            ("n", "n", 80, "e"), ("te", "Trapezoidal error", 150, "e"),
            ("to", "Order p", 90, "e"), ("se", "Simpson error", 150, "e"),
            ("so", "Order p", 90, "e")], height=5)
        frame.pack(fill="x", pady=(8, 0))

        # 4) efficiency
        t = tabs["eff"]
        plot_box = tk.Frame(t, bg=CARD)
        plot_box.pack(fill="both", expand=True)
        self.fig_eff, self.cv_eff = make_plot(plot_box)
        frame, self.tbl_hist = make_table(t, [
            ("m", "Method", 110, "w"), ("it", "Iteration", 80, "e"), ("n", "n", 100, "e"),
            ("v", "Approximation", 170, "e"), ("d", "|Iₖ − Iₖ₋₁|", 140, "e")], height=5)
        frame.pack(fill="x", pady=(8, 0))

    # ---------------- reading + validating the inputs
    def _read_inputs(self):
        expr = self.var_f.get().strip()
        if not expr:
            raise ValueError("Please enter a function f(x).")
        try:
            f = core.parse_function(expr)
        except Exception as err:
            raise ValueError(f"Invalid function: {err}")
        try:
            a = core.parse_number(self.var_a.get())
            b = core.parse_number(self.var_b.get())
        except Exception:
            raise ValueError("The limits a and b must be numbers (e.g. 0, -2.5, pi, 2*pi).")
        if not a < b:
            raise ValueError("The lower limit a must be smaller than the upper limit b.")
        try:
            n = int(float(self.var_n.get()))
        except ValueError:
            raise ValueError("n must be a whole number (2 or more).")
        if n < 2:
            raise ValueError("n must be at least 2.")
        if n > MAX_N:
            raise ValueError(f"n is too large (maximum {MAX_N:,}).")
        if n % 2:
            n += 1  # Simpson needs an even n
        self.var_n.set(str(n))
        try:
            tol = float(self.var_tol.get())
        except ValueError:
            raise ValueError("The tolerance must be a positive number (e.g. 1e-6).")
        if tol <= 0:
            raise ValueError("The tolerance must be positive.")
        exact = None
        if self.var_exact.get().strip():
            try:
                exact = core.parse_number(self.var_exact.get())
            except Exception:
                raise ValueError("The exact value must be a number (or leave it empty).")
        y = f(np.linspace(a, b, 2001))
        if not np.all(np.isfinite(y)):
            raise ValueError("f(x) is undefined or infinite somewhere on [a, b] "
                             "(division by zero, ln/sqrt of a negative number, ...).")
        return expr, f, a, b, n, tol, exact

    # ---------------- main action
    def calculate(self):
        try:
            expr, f, a, b, n, tol, exact_user = self._read_inputs()
        except ValueError as err:
            self._set_status(str(err), "error")
            messagebox.showerror("Invalid input", str(err))
            return
        self._set_status("Calculating…")
        self.config(cursor="watch")
        self.update_idletasks()
        t0 = time.perf_counter()
        try:
            exact = exact_user if exact_user is not None else core.reference_value(f, a, b)
            rows = core.compare_fixed_n(f, a, b, n, exact)
            _, table = core.convergence_study(f, a, b, exact=exact)
            iters = {name: core.iterations_to_tolerance(m, f, a, b, tol=tol, max_iter=MAX_ITER)
                     for name, m in core.METHODS.items()}
        except Exception as err:
            self._set_status(f"Calculation failed: {err}", "error")
            messagebox.showerror("Calculation failed", str(err))
            return
        finally:
            self.config(cursor="")

        self.last = dict(expr=expr, a=a, b=b, n=n, tol=tol, exact=exact,
                         rows=rows, table=table, iters=iters)
        self._show_cards(rows, exact)
        self._show_tables(rows, table, iters)
        self._show_analysis(rows, table, iters, tol, n)
        plots.draw_methods(self.fig_vis, f, a, b, n, rows)
        plots.draw_convergence(self.fig_conv, table)
        plots.draw_efficiency(self.fig_eff, iters, tol)
        for cv in (self.cv_vis, self.cv_conv, self.cv_eff):
            cv.draw_idle()
        ms = (time.perf_counter() - t0) * 1000
        self._set_status(f"Done in {ms:.0f} ms   •   f(x) = {expr}   on   [{a:g}, {b:.6g}]   "
                         f"•   n = {n}", "ok")

    # ---------------- filling the views
    def _show_cards(self, rows, exact):
        t, s = rows
        self.card_ref.set(f"{exact:.8f}", "true / reference integral")
        self.card_trap.set(f"{t['value']:.8f}", f"error {t['abs_error']:.2e}")
        self.card_simp.set(f"{s['value']:.8f}", f"error {s['abs_error']:.2e}")
        et, es = t["abs_error"], s["abs_error"]
        if et == es:
            self.card_win.set("Tie", "same error")
        elif es < et:
            self.card_win.set("Simpson", f"{et / max(es, 1e-18):.3g}x smaller error")
        else:
            self.card_win.set("Trapezoidal", f"{es / max(et, 1e-18):.3g}x smaller error")

    def _show_tables(self, rows, table, iters):
        fill_table(self.tbl_fixed, [
            (r["method"], r["n"], f"{r['value']:.10f}", f"{r['exact']:.10f}",
             f"{r['abs_error']:.3e}", f"{r['rel_error']:.3e}", f"{r['evals']:,}",
             f"{r['time_ms']:.4f}") for r in rows],
            tags=["trap", "simp"])
        fill_table(self.tbl_tol, [
            (name, res["iterations"], f"{res['n']:,}", f"{res['evals']:,}",
             f"{res['value']:.10f}", "Yes" if res["converged"] else "No")
            for name, res in iters.items()], tags=["trap", "simp"])

        order = lambda r: "—" if r["order"] is None else f"{r['order']:.2f}"
        fill_table(self.tbl_conv, [
            (t["n"], f"{t['abs_error']:.3e}", order(t), f"{s['abs_error']:.3e}", order(s))
            for t, s in zip(table["Trapezoidal"], table["Simpson"])])

        hist = []
        tags = []
        for name, res in iters.items():
            for it, n, val, diff in res["history"]:
                hist.append((name, it, f"{n:,}", f"{val:.10f}",
                             "—" if diff is None else f"{diff:.3e}"))
                tags.append("trap" if name == "Trapezoidal" else "simp")
        fill_table(self.tbl_hist, hist, tags=tags)

    def _show_analysis(self, rows, table, iters, tol, n):
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        for line in build_analysis(rows, table, iters, tol, n):
            self.txt.insert("end", "•  " + line + "\n")
        self.txt.config(state="disabled")

    # ---------------- export
    def export_csv(self):
        if not self.last:
            messagebox.showinfo("Nothing to export", "Run a calculation first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV file", "*.csv")],
                                            initialfile="integration_results.csv")
        if not path:
            return
        d = self.last
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["f(x)", d["expr"], "a", d["a"], "b", d["b"], "reference", d["exact"]])
            w.writerow([])
            w.writerow(["Same n comparison"])
            w.writerow(["method", "n", "value", "abs_error", "rel_error", "evaluations", "time_ms"])
            for r in d["rows"]:
                w.writerow([r["method"], r["n"], r["value"], r["abs_error"], r["rel_error"],
                            r["evals"], r["time_ms"]])
            w.writerow([])
            w.writerow(["Convergence study"])
            w.writerow(["method", "n", "value", "abs_error", "order"])
            for name, rows in d["table"].items():
                for r in rows:
                    w.writerow([name, r["n"], r["value"], r["abs_error"], r["order"]])
            w.writerow([])
            w.writerow([f"Iterations to tolerance {d['tol']:g}"])
            w.writerow(["method", "iteration", "n", "value", "difference"])
            for name, res in d["iters"].items():
                for it, n, val, diff in res["history"]:
                    w.writerow([name, it, n, val, diff])
        self._set_status(f"Results exported to {path}", "ok")


def main():
    try:  # sharp text on Windows high-DPI screens
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()


if __name__ == "__main__":
    main()
