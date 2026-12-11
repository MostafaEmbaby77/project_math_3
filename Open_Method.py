"""
Math 3 - Numerical Analysis Project
Open Methods: Newton-Raphson and Secant
Part 1: Core implementation + comparison (no GUI yet)

Stopping criterion: approximate relative error in percent
    Error % = |x_{n+1} - x_n| / |x_{n+1}| * 100  <  tolerance %
(If x_{n+1} is ~ 0 the relative error is undefined, so the absolute
error is used instead, times 100.)
"""

import math
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

X = sp.Symbol("x")


# ----------------------------------------------------------------------
# 1) Parsing the user's function
# ----------------------------------------------------------------------
def parse_function(expr_str: str):
    """
    Convert a string such as 'x^3 - x - 2' or 'cos(x) - x*exp(x)'
    into (sympy_expr, python_function).
    Supports ^ as power and implicit multiplication (2x -> 2*x).
    """
    transformations = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
    expr = parse_expr(expr_str, transformations=transformations,
                      local_dict={"x": X})
    if expr.free_symbols - {X}:
        raise ValueError("The function must only use the variable x.")
    func = sp.lambdify(X, expr, modules=["math"])
    return expr, func


def build_functions(f_str: str, df_str: Optional[str] = None):
    """
    Returns (f, df, f_expr, df_expr).
    If df_str is empty/None, the derivative is computed symbolically.
    """
    f_expr, f = parse_function(f_str)
    if df_str and df_str.strip():
        df_expr, df = parse_function(df_str)
    else:
        df_expr = sp.diff(f_expr, X)
        df = sp.lambdify(X, df_expr, modules=["math"])
    return f, df, f_expr, df_expr


# ----------------------------------------------------------------------
# 2) Input validation (also reused by the GUI later)
# ----------------------------------------------------------------------
def validate_inputs(x0: float, x1: Optional[float],
                    tol_percent: float, max_iter: int):
    """Raises ValueError with a clear message if an input is invalid."""
    if tol_percent <= 0:
        raise ValueError("Tolerance (%) must be greater than 0.")
    if max_iter < 1:
        raise ValueError("Max iterations must be at least 1.")
    if x1 is not None and x0 == x1:
        raise ValueError("x0 and x1 must be different "
                         "(Secant needs two distinct starting points).")


def relative_error_percent(x_new: float, x_old: float) -> float:
    """Approximate relative error in percent."""
    diff = abs(x_new - x_old)
    if abs(x_new) < 1e-12:          # root ~ 0 -> use absolute error
        return diff * 100
    return diff / abs(x_new) * 100


# ----------------------------------------------------------------------
# 3) Result container
# ----------------------------------------------------------------------
@dataclass
class Result:
    method: str
    root: Optional[float] = None
    converged: bool = False
    iterations: int = 0
    final_error_pct: Optional[float] = None   # last Error %
    f_at_root: Optional[float] = None         # f(root)
    f_evals: int = 0
    df_evals: int = 0
    time_sec: float = 0.0
    message: str = ""
    history: List[dict] = field(default_factory=list)

    @property
    def total_evals(self) -> int:
        return self.f_evals + self.df_evals


# ----------------------------------------------------------------------
# 4) Newton-Raphson:  x_{n+1} = x_n - f(x_n) / f'(x_n)
# ----------------------------------------------------------------------
def newton_raphson(f: Callable, df: Callable, x0: float,
                   tol_percent: float = 1e-6, max_iter: int = 100) -> Result:
    validate_inputs(x0, None, tol_percent, max_iter)
    res = Result(method="Newton-Raphson")
    xn = float(x0)
    start = time.perf_counter()

    try:
        for i in range(1, max_iter + 1):
            fx = f(xn)
            dfx = df(xn)
            res.f_evals += 1
            res.df_evals += 1

            if abs(dfx) < 1e-14:
                res.message = f"Stopped: f'(x) ~ 0 at iteration {i} (x = {xn})."
                break

            x_next = xn - fx / dfx
            err_pct = relative_error_percent(x_next, xn)
            res.history.append({
                "Iteration": i, "x_n": xn, "f(x_n)": fx,
                "f'(x_n)": dfx, "x_n+1": x_next, "Error %": err_pct,
            })
            xn = x_next
            res.iterations = i

            if err_pct < tol_percent:
                res.converged = True
                res.message = "Converged."
                break
        else:
            res.message = "Maximum iterations reached without convergence."
    except (ZeroDivisionError, ValueError, OverflowError) as e:
        res.message = f"Math error during computation: {e}"

    res.time_sec = time.perf_counter() - start
    _finalize(res, f, xn)
    return res


# ----------------------------------------------------------------------
# 5) Secant:  x_{n+1} = x_n - f(x_n) (x_n - x_{n-1}) / (f(x_n) - f(x_{n-1}))
# ----------------------------------------------------------------------
def secant(f: Callable, x0: float, x1: float,
           tol_percent: float = 1e-6, max_iter: int = 100) -> Result:
    validate_inputs(x0, x1, tol_percent, max_iter)
    res = Result(method="Secant")
    xp, xn = float(x0), float(x1)
    start = time.perf_counter()

    try:
        fp = f(xp)
        fn = f(xn)
        res.f_evals += 2

        for i in range(1, max_iter + 1):
            denom = fn - fp
            if abs(denom) < 1e-14:
                res.message = (f"Stopped: f(x_n) - f(x_n-1) ~ 0 at "
                               f"iteration {i}.")
                break

            x_next = xn - fn * (xn - xp) / denom
            err_pct = relative_error_percent(x_next, xn)
            res.history.append({
                "Iteration": i, "x_n-1": xp, "x_n": xn,
                "f(x_n-1)": fp, "f(x_n)": fn,
                "x_n+1": x_next, "Error %": err_pct,
            })

            xp, fp = xn, fn
            xn = x_next
            fn = f(xn)
            res.f_evals += 1          # only ONE new evaluation per iteration
            res.iterations = i

            if err_pct < tol_percent:
                res.converged = True
                res.message = "Converged."
                break
        else:
            res.message = "Maximum iterations reached without convergence."
    except (ZeroDivisionError, ValueError, OverflowError) as e:
        res.message = f"Math error during computation: {e}"

    res.time_sec = time.perf_counter() - start
    _finalize(res, f, xn)
    return res


def _finalize(res: Result, f: Callable, x_last: float):
    res.root = x_last
    if res.history:
        res.final_error_pct = res.history[-1]["Error %"]
    try:
        res.f_at_root = f(x_last)
    except (ValueError, ZeroDivisionError, OverflowError):
        res.f_at_root = None


# ----------------------------------------------------------------------
# 6) Comparison helpers
# ----------------------------------------------------------------------
def estimate_order(history: List[dict], root: float) -> Optional[float]:
    """
    Experimental order of convergence p using the last three errors
    measured against the final root:
        p ~ ln(e_{n+1}/e_n) / ln(e_n/e_{n-1})
    Theory: Newton ~ 2, Secant ~ 1.618.
    """
    errs = [abs(h["x_n+1"] - root) for h in history]
    errs = [e for e in errs if e > 1e-15]   # drop the (near) zero error
    if len(errs) < 3:
        return None
    e0, e1, e2 = errs[-3], errs[-2], errs[-1]
    try:
        return math.log(e2 / e1) / math.log(e1 / e0)
    except (ValueError, ZeroDivisionError):
        return None


def timed_run(run: Callable[[], Result], repeats: int = 200) -> Result:
    """Run a method many times to get a meaningful average time."""
    result = run()
    total = 0.0
    for _ in range(repeats):
        total += run().time_sec
    result.time_sec = total / repeats
    return result


def compare_methods(f: Callable, df: Callable, x0: float, x1: float,
                    tol_percent: float = 1e-6, max_iter: int = 100,
                    true_root: Optional[float] = None):
    """
    Run both methods and return (results, summary_rows).
    Newton starts from x0. Secant starts from x0 and x1.
    """
    validate_inputs(x0, x1, tol_percent, max_iter)
    newton = timed_run(lambda: newton_raphson(f, df, x0, tol_percent, max_iter))
    sec = timed_run(lambda: secant(f, x0, x1, tol_percent, max_iter))
    results = [newton, sec]

    rows = []
    for r in results:
        order = estimate_order(r.history, r.root) if r.converged else None
        row = {
            "Method": r.method,
            "Converged": "Yes" if r.converged else "No",
            "Root": r.root,
            "Iterations": r.iterations,
            "|f(root)|": abs(r.f_at_root) if r.f_at_root is not None else None,
            "Last error %": r.final_error_pct,
            "f evals": r.f_evals,
            "f' evals": r.df_evals,
            "Total evals": r.total_evals,
            "Time (s)": r.time_sec,
            "Order p": order,
        }
        if true_root is not None and r.root is not None:
            row["|Root - True|"] = abs(r.root - true_root)
        rows.append(row)
    return results, rows


# ----------------------------------------------------------------------
# 7) Console test (the user types everything - nothing is hard-coded)
# ----------------------------------------------------------------------
def _print_table(history: List[dict]):
    if not history:
        print("   (no iterations)")
        return
    keys = list(history[0].keys())
    print("   " + " | ".join(f"{k:>14}" for k in keys))
    for h in history:
        cells = []
        for k in keys:
            v = h[k]
            cells.append(f"{v:>14}" if isinstance(v, int) else f"{v:>14.8g}")
        print("   " + " | ".join(cells))


if __name__ == "__main__":
    try:
        f_str = input("Enter f(x): ")
        df_str = input("Enter f'(x) (or press Enter to compute it automatically): ")
        x0 = float(input("x0: "))
        x1 = float(input("x1 (second point for Secant, must differ from x0): "))
        tol = float(input("Tolerance in % (e.g. 0.01 means 0.01%): "))
        max_iter = int(input("Max iterations (e.g. 100): "))

        validate_inputs(x0, x1, tol, max_iter)
        f, df, f_expr, df_expr = build_functions(f_str, df_str)
    except Exception as e:
        print(f"Invalid input: {e}")
        raise SystemExit(1)

    print(f"\nf(x)  = {f_expr}")
    print(f"f'(x) = {df_expr}\n")

    results, rows = compare_methods(f, df, x0, x1, tol, max_iter)

    for r in results:
        print(f"=== {r.method} === ({r.message})")
        _print_table(r.history)
        print()

    print("Comparison:")
    for row in rows:
        print(row)
