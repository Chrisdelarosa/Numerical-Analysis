"""
Numerical Methods Comparison: Solving x = cos(x)
Compares Fixed Point Iteration, Naive Linear Search, and Binary Search (Bisection).
"""

import math
import time

# Adjust this to control precision across all methods
tolerance = 1e-6


def error(x):
    return abs(x - math.cos(x))


# --- Method A: Fixed Point Iteration ---
def fixed_point_iteration(tol=tolerance, x0=1.0):
    """
    Repeatedly applies x = cos(x) until convergence.
    Converges because |d/dx cos(x)| < 1 near the root.
    """
    x = x0
    iterations = 0
    start = time.perf_counter()

    while abs(x - math.cos(x)) >= tol:
        x = math.cos(x)
        iterations += 1

    elapsed = time.perf_counter() - start
    return x, abs(x - math.cos(x)), iterations, elapsed


# --- Method B: Naive Linear Search ---
def naive_linear_search(start_x=0.0, end_x=1.5, step=0.01, max_iterations=10_000):
    """
    Walks the domain in fixed increments and stops when error drops below tolerance.
    Simple but resolution is limited by step size — may miss the exact root.
    Capped at max_iterations to prevent running forever if tolerance is tighter than step size.
    """
    x = start_x
    iterations = 0
    start = time.perf_counter()

    while x <= end_x and iterations < max_iterations:
        if error(x) < tolerance:
            break
        x += step
        iterations += 1

    elapsed = time.perf_counter() - start
    return x, error(x), iterations, elapsed


# --- Method C: Binary Search (Bisection Method) ---
def binary_search_bisection(tol=tolerance, lo=0.0, hi=1.5):
    """
    Finds the root of f(x) = x - cos(x) by halving the interval where sign changes.
    Guaranteed to converge; each iteration gains ~1 bit of precision.
    """
    f = lambda x: x - math.cos(x)
    iterations = 0
    start = time.perf_counter()

    mid = (lo + hi) / 2
    while abs(mid - math.cos(mid)) >= tol:
        mid = (lo + hi) / 2
        if f(lo) * f(mid) < 0:
            hi = mid
        else:
            lo = mid
        iterations += 1

    elapsed = time.perf_counter() - start
    return mid, abs(mid - math.cos(mid)), iterations, elapsed


# --- Table printing helper ---
col_w = [24, 14, 14, 12, 16]
header  = f"{'Method':<{col_w[0]}} {'Solution':>{col_w[1]}} {'Error':>{col_w[2]}} {'Iterations':>{col_w[3]}} {'Time (s)':>{col_w[4]}}"
divider = "-" * sum(col_w)


def print_table(results, tol):
    print(f"\nSolving x = cos(x)  |  tolerance = {tol}\n")
    print(header)
    print(divider)
    for method, (x, err, iters, t) in results.items():
        print(
            f"{method:<{col_w[0]}} "
            f"{x:>{col_w[1]}.10f} "
            f"{err:>{col_w[2]}.2e} "
            f"{iters:>{col_w[3]}} "
            f"{t:>{col_w[4]}.6f}"
        )


# --- All three methods at the default tolerance ---
print_table(
    {
        "Fixed Point Iteration": fixed_point_iteration(tolerance),
        "Naive Linear Search":   naive_linear_search(),
        "Binary Search":         binary_search_bisection(tolerance),
    },
    tolerance,
)

# --- Fixed Point and Binary Search at progressively smaller tolerances ---
# Linear search is excluded: its coarse step size limits achievable precision.
print("\n--- Fixed Point & Binary Search at smaller tolerances ---")
for tol in [1e-8, 1e-10, 1e-12]:
    print_table(
        {
            "Fixed Point Iteration": fixed_point_iteration(tol),
            "Binary Search":         binary_search_bisection(tol),
        },
        tol,
    )

print()


# --- Optional: convergence plot ---
try:
    import matplotlib.pyplot as plt

    def collect_errors_fp(tol=1e-12, x0=1.0):
        errors, x = [], x0
        while abs(x - math.cos(x)) >= tol:
            errors.append(abs(x - math.cos(x)))
            x = math.cos(x)
        return errors

    def collect_errors_bisection(tol=1e-12, lo=0.0, hi=1.5):
        f = lambda x: x - math.cos(x)
        errors = []
        mid = (lo + hi) / 2
        while abs(mid - math.cos(mid)) >= tol:
            errors.append(abs(mid - math.cos(mid)))
            mid = (lo + hi) / 2
            if f(lo) * f(mid) < 0:
                hi = mid
            else:
                lo = mid
        return errors

    fp_errors  = collect_errors_fp()
    bis_errors = collect_errors_bisection()

    plt.figure(figsize=(9, 5))
    plt.semilogy(fp_errors,  marker="o", markersize=3, label="Fixed Point Iteration")
    plt.semilogy(bis_errors, marker="s", markersize=3, label="Binary Search (Bisection)")
    plt.axhline(tolerance, color="red", linestyle="--", label=f"Default tolerance ({tolerance})")
    plt.xlabel("Iteration")
    plt.ylabel("Error  |x − cos(x)|  (log scale)")
    plt.title("Convergence Comparison: Fixed Point vs Bisection")
    plt.legend()
    plt.tight_layout()
    plt.savefig("convergence_plot.png", dpi=150)
    print("Convergence plot saved to convergence_plot.png")
    plt.show()

except ImportError:
    print("matplotlib not available — skipping convergence plot.")
