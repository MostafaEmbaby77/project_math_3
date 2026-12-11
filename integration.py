"""
Numerical Integration - core logic (no GUI here).
Methods: Trapezoidal Rule, Simpson's 1/3 Rule
"""
import math
import time
import numpy as np

# ---------------------------------------------------------------
# 1) Safe function parser  (user types e.g.  "sin(x)*exp(-x**2)")
# ---------------------------------------------------------------
_ALLOWED = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
    "pi": math.pi, "e": math.e,
}


def parse_function(expr):
    """Turn a string like 'x^2 + sin(x)' into a callable f(x) that accepts numpy arrays."""
    expr = expr.strip().replace("^", "**")
    if not expr:
        raise ValueError("Function is empty.")
    code = compile(expr, "<function>", "eval")
    for name in code.co_names:
        if name != "x" and name not in _ALLOWED:
            raise ValueError(f"Unknown name in function: '{name}'")

    def f(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            y = eval(code, {"__builtins__": {}}, {**_ALLOWED, "x": x})
        return np.broadcast_to(np.asarray(y, dtype=float), x.shape).copy()

    f(np.array([0.5, 1.0]))  # quick test so errors show up immediately
    return f


# ---------------------------------------------------------------
# 2) The two methods
# ---------------------------------------------------------------
def trapezoidal(f, a, b, n):
    """Composite Trapezoidal rule with n sub-intervals."""
    if n < 1:
        raise ValueError("n must be >= 1")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2)


def simpson(f, a, b, n):
    """Composite Simpson 1/3 rule. n must be even."""
    if n < 2 or n % 2 != 0:
        raise ValueError("Simpson's rule needs an even n (n >= 2).")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


METHODS = {"Trapezoidal": trapezoidal, "Simpson": simpson}


# ---------------------------------------------------------------
# 3) Reference ("true") value used to measure the error
# ---------------------------------------------------------------
def reference_value(f, a, b):
    """High-accuracy value: scipy quad if available, else Simpson with a huge n."""
    try:
        from scipy.integrate import quad
        return quad(lambda t: float(f(np.array([t]))[0]), a, b, limit=500)[0]
    except Exception:
        return simpson(f, a, b, 2_000_000)


# ---------------------------------------------------------------
# 4) Comparison tools
# ---------------------------------------------------------------
def _time_it(method, f, a, b, n, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        val = method(f, a, b, n)
        best = min(best, time.perf_counter() - t0)
    return val, best


def compare_fixed_n(f, a, b, n, exact=None):
    """Run both methods with the same n. Returns a list of result dicts."""
    if exact is None:
        exact = reference_value(f, a, b)
    if n % 2:  # keep the comparison fair: same even n for both
        n += 1
    rows = []
    for name, m in METHODS.items():
        val, t = _time_it(m, f, a, b, n)
        err = abs(val - exact)
        rows.append({"method": name, "n": n, "value": val, "exact": exact,
                     "abs_error": err,
                     "rel_error": err / abs(exact) if exact != 0 else float("nan"),
                     "evals": n + 1, "time_ms": t * 1000})
    return rows


def convergence_study(f, a, b, ns=(2, 4, 8, 16, 32, 64, 128, 256, 512, 1024), exact=None):
    """Errors for each n, plus observed order of convergence p = log2(e_n / e_2n)."""
    if exact is None:
        exact = reference_value(f, a, b)
    table = {name: [] for name in METHODS}
    for n in ns:
        for name, m in METHODS.items():
            val, t = _time_it(m, f, a, b, n, repeats=3)
            table[name].append({"n": n, "value": val, "abs_error": abs(val - exact),
                                "evals": n + 1, "time_ms": t * 1000})
    for name in table:  # observed order
        rows = table[name]
        for i, r in enumerate(rows):
            if i == 0:
                r["order"] = None
                continue
            e0, e1 = rows[i - 1]["abs_error"], r["abs_error"]
            ratio = r["n"] / rows[i - 1]["n"]
            r["order"] = (math.log(e0 / e1) / math.log(ratio)
                          if e0 > 1e-15 and e1 > 1e-15 else None)
    return exact, table


def iterations_to_tolerance(method, f, a, b, tol=1e-6, n0=2, max_iter=25):
    """Double n each iteration until |I_new - I_old| < tol (stopping criterion
    that does not need the exact value). Returns history + final result."""
    n = n0 if method is trapezoidal else max(2, n0 + n0 % 2)
    prev = method(f, a, b, n)
    history = [(0, n, prev, None)]
    for it in range(1, max_iter + 1):
        n *= 2
        cur = method(f, a, b, n)
        diff = abs(cur - prev)
        history.append((it, n, cur, diff))
        if diff < tol:
            return {"converged": True, "iterations": it, "n": n, "value": cur,
                    "evals": n + 1, "history": history}
        prev = cur
    return {"converged": False, "iterations": max_iter, "n": n, "value": prev,
            "evals": n + 1, "history": history}


# ---------------------------------------------------------------
# 5) Pretty console printing (for testing before the GUI)
# ---------------------------------------------------------------
def print_comparison(rows):
    print(f"{'Method':<12}{'n':>6}{'Value':>18}{'Abs Error':>14}{'Evals':>8}{'Time(ms)':>10}")
    for r in rows:
        print(f"{r['method']:<12}{r['n']:>6}{r['value']:>18.10f}"
              f"{r['abs_error']:>14.3e}{r['evals']:>8}{r['time_ms']:>10.4f}")


def parse_number(text):
    """Accepts numbers like 3.5, -2, pi, pi/2, 2*pi, sqrt(2)."""
    return float(parse_function(text)(np.array([0.0]))[0])


def ask(prompt, convert, default=None, check=None):
    """Keep asking until the user types a valid value."""
    while True:
        raw = input(prompt).strip()
        if raw == "" and default is not None:
            return default
        try:
            value = convert(raw)
            if check and not check(value):
                raise ValueError
            return value
        except Exception as err:
            msg = str(err) or "invalid value"
            print(f"  ! Invalid input ({msg}). Try again.")


def run_once():
    print("\n=== Numerical Integration: Trapezoidal vs Simpson ===")
    print("Allowed: + - * / ^ ( ) x pi e sin cos tan exp log ln sqrt abs ...")
    f = ask("Enter f(x)        : ", parse_function)
    a = ask("Lower limit a     : ", parse_number)
    b = ask("Upper limit b     : ", parse_number, check=lambda v: v != a)
    n = ask("Sub-intervals n (even, default 10): ", int, default=10,
            check=lambda v: v >= 2)
    tol = ask("Tolerance (default 1e-6)         : ", float, default=1e-6,
              check=lambda v: v > 0)
    ex_raw = input("Exact value (press Enter to compute automatically): ").strip()
    exact = parse_number(ex_raw) if ex_raw else reference_value(f, a, b)
    if n % 2:
        n += 1
        print(f"  (n must be even for Simpson, using n = {n})")

    print(f"\nInterval [{a}, {b}]   reference value = {exact:.12f}")

    print("\n--- 1) Same n for both methods ---")
    print_comparison(compare_fixed_n(f, a, b, n, exact))

    print("\n--- 2) Convergence study ---")
    _, tbl = convergence_study(f, a, b, exact=exact)
    for name, rows in tbl.items():
        print(f"\n{name}")
        print(f"{'n':>6}{'Abs Error':>14}{'Order p':>10}")
        for r in rows:
            p = "-" if r["order"] is None else f"{r['order']:.2f}"
            print(f"{r['n']:>6}{r['abs_error']:>14.3e}{p:>10}")

    print(f"\n--- 3) Iterations to reach tol = {tol:g} (n doubles each time) ---")
    for name, m in METHODS.items():
        res = iterations_to_tolerance(m, f, a, b, tol=tol)
        state = "" if res["converged"] else "  (did NOT converge)"
        print(f"{name:<12} iterations={res['iterations']:<3} final n={res['n']:<8} "
              f"evals={res['evals']:<8} value={res['value']:.10f}{state}")


if __name__ == "__main__":
    while True:
        try:
            run_once()
        except (KeyboardInterrupt, EOFError):
            break
        if input("\nRun again? (y/n): ").strip().lower() != "y":
            break
