"""Task H: main - runs the seven loops on the team's single data series.

    python main.py

Raw data -> trust -> gap -> trend -> decision -> rate -> total -> forecast.
Real modules are used when present; otherwise stubs.py placeholders run and
are labelled STUB in the output (see "Module status" at the end).
"""
import csv
import importlib
import numpy as np

# ------------------------------------------------------------ module loader
STATUS = {}


def _load(task, modules, names):
    """Return {canonical_name: function}.

    modules: candidate module names, tried in order.
    names:   {canonical_name: [accepted function names]}.
    Uses the teammate's real module when found; otherwise stubs.py.
    """
    for module in modules:
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        except Exception as exc:          # teammate's file crashes on import
            STATUS[task] = f"STUB ({module}.py failed to import: {type(exc).__name__}: {exc})"
            continue
        funcs = {}
        for canon, aliases in names.items():
            for alias in aliases:
                if hasattr(mod, alias):
                    funcs[canon] = getattr(mod, alias)
                    break
        if len(funcs) == len(names):
            STATUS[task] = f"REAL ({module}.py)"
            return funcs
    stubs = importlib.import_module("stubs")
    if not STATUS.get(task, "").startswith("STUB ("):
        STATUS[task] = f"STUB (no {' / '.join(m + '.py' for m in modules)} with the expected functions)"
    return {canon: getattr(stubs, canon) for canon in names}


from report_error import report_error                      # A  (real)
from root_finding import (bisection, newton,                # D  (real)
                          make_decision_function)
from ode_solvers import (euler_solve, rk4_solve,            # G  (real)
                         heating_rhs, heating_exact,
                         compare_with_exact, T0)
STATUS["A"] = "REAL (report_error.py)"
STATUS["D"] = "REAL (root_finding.py)"
STATUS["G"] = "REAL (ode_solvers.py)"

_B = _load("B", ["interpolation", "interpolate", "task_b"],
           {"interpolate": ["interpolate"]})
_C = _load("C", ["line_fit", "least_squares"],
           {"line_fit": ["line_fit"]})
_E = _load("E", ["differentiation", "finite_differences"],
           {"forward_diff": ["forward_diff"], "backward_diff": ["backward_diff"],
            "central_diff": ["central_diff"],
            "second_diff": ["second_derivative", "second_diff"]})
_F = _load("F", ["integration"], {"trapz": ["trapz"], "simpson": ["simpson"]})
STATUS["H"] = "REAL (main.py, test_main.py, README.md)"

LIMIT = 23.0        # C  service limit (same as Task D)
TOLERANCE = 5.0     # %  accepted reading error


# ------------------------------------------------------------------ adapters
# If a teammate's function has a different signature or return keys, this is
# the ONLY place to change.
def call_interpolate(x, y, x_new):                  # -> value, kind
    r = _B["interpolate"](list(map(float, x)), list(map(float, y)), float(x_new))
    kind = "extrapolation" if (r.get("is_extrapolation")
                               or r.get("method") == "extrapolation") \
        else r.get("method", "interpolation")
    return r["value"], kind


def call_line_fit(x, y):                            # -> intercept, slope, sse
    # Real Task C (line_fit.py) fits y = a*x + b, so a = SLOPE, b = INTERCEPT.
    r = _C["line_fit"](list(map(float, x)), list(map(float, y)))
    return r["b"], r["a"], r["sse"]


def call_diffs(f, x, h):                            # -> dict of 4 numbers
    return {"forward": _E["forward_diff"](f, x, h),
            "backward": _E["backward_diff"](f, x, h),
            "central": _E["central_diff"](f, x, h),
            "second": _E["second_diff"](f, x, h)}


def call_integrals(x, y):                           # -> trapz, simpson
    x, y = list(map(float, x)), list(map(float, y))
    return _F["trapz"](x, y), _F["simpson"](x, y)


# ---------------------------------------------------------------------- data
def load_data(path="data.csv"):
    """Return t, y (valid readings only), reference temps, and the missing t's."""
    t, y, ref, missing = [], [], {}, []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            tt = float(r["time_min"])
            ref[tt] = float(r["reference_temp_c"])
            if r["temp_c"].strip() == "":
                missing.append(tt)
            else:
                t.append(tt); y.append(float(r["temp_c"]))
    return np.array(t), np.array(y), ref, missing


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ----------------------------------------------------------------------- run
def run(path="data.csv", verbose=True):
    out = {}
    say = print if verbose else (lambda *a, **k: None)
    t, y, ref, missing = load_data(path)
    out["n_readings"] = len(t)

    # 1. Trust (A) ---------------------------------------------------------
    section("1. Trust (A): can we rely on the reading?  [lecture 1]")
    i10 = int(np.where(t == 10)[0][0])
    r = report_error(ref[10.0], y[i10], TOLERANCE)
    out["trust"] = r
    say(f"t=10: reading {y[i10]:.2f} C vs reference {ref[10.0]:.2f} C -> "
        f"abs {r['abs_error']:.3f} C, rel {r['rel_error']:.4f}, "
        f"{r['percent_error']:.2f}% -> "
        f"{'ACCEPTED' if r['accepted'] else 'REJECTED'} (tolerance {TOLERANCE}%)")
    r4 = report_error(100.0, 96.0, 5.0)             # group test case 1
    say(f"group case: 4% error, 5% tolerance -> "
        f"{'ACCEPTED' if r4['accepted'] else 'REJECTED'}")

    # 2. Gap (B) -----------------------------------------------------------
    section("2. Gap (B): what is the missing value between two readings?  [lecture 3]")
    for tm in missing:
        v, kind = call_interpolate(t, y, tm)
        out["gap"] = (tm, v, kind)
        say(f"t={tm:g} (missing): estimate {v:.3f} C [{kind}], "
            f"reference {ref[tm]:.3f} C, error {abs(v - ref[tm]):.3f} C")
    v_out, kind_out = call_interpolate(t, y, 55.0)
    out["extrapolation"] = (55.0, v_out, kind_out)
    true55 = float(heating_exact(55.0))
    say(f"t=55 (outside data): estimate {v_out:.3f} C [{kind_out}], "
        f"model {true55:.3f} C, error {abs(v_out - true55):.3f} C "
        f"-> {kind_out} is less trustworthy")

    # 3. Trend (C) ---------------------------------------------------------
    section("3. Trend (C): slope of change despite noise  [lecture 4]")
    a, b, sse = call_line_fit(t, y)
    out["trend"] = (a, b, sse)
    say(f"line fit: T = {a:.3f} + {b:.4f} t   SSE = {sse:.3f} C^2")
    say(f"slope = {b:.4f} C/min = {b * 60:.2f} C/hour over t = 0..{t[-1]:g} min "
        "(a line averages a curve that is flattening)")

    # 4. Decision (D) ------------------------------------------------------
    section(f"4. Decision (D): when does the system reach {LIMIT:g} C?  [lecture 5]")
    coeffs = np.polyfit(t, y, 3)
    f, df = make_decision_function(list(coeffs), LIMIT)
    bis = bisection(f, 0, 49, 1e-6)
    new = newton(f, df, 24.5, 1e-6)
    out["decision"] = (bis, new)
    say(f"bisection: t = {bis['root']:.5f} min in {bis['iterations']} iterations "
        f"(bound {bis['error_bound']:.1e})")
    say(f"newton   : t = {new['root']:.5f} min in {new['iterations']} iterations")
    try:
        bisection(f, 0, 10, 1e-6)
    except ValueError as e:
        say(f"invalid bracket [0, 10] rejected: {e}")
    t_cross = new["root"]

    # 5. Rate (E) ----------------------------------------------------------
    section(f"5. Rate (E): how fast is it changing at t = {t_cross:.2f} min?  [lecture 6]")
    trend = lambda x: float(np.polyval(coeffs, x))
    exact_rate = float(np.polyval(np.polyder(coeffs), t_cross))
    out["rate"] = {}
    say(f"{'h':>6} {'forward':>10} {'backward':>10} {'central':>10}   (C/min; "
        f"derivative of the cubic = {exact_rate:.6f})")
    for h in (1.0, 0.1, 0.001):
        d = call_diffs(trend, t_cross, h)
        out["rate"][h] = d
        say(f"{h:6g} {d['forward']:10.6f} {d['backward']:10.6f} {d['central']:10.6f}")
    try:
        call_diffs(trend, t_cross, 0.0)
    except ValueError as e:
        say(f"h = 0 rejected: {e}")

    # 6. Total (F) ---------------------------------------------------------
    section("6. Total (F): accumulated heat-load over time  [lecture 7]")
    tg = np.arange(49, dtype=float)                 # t = 0..48 -> 48 intervals (even)
    yg = np.array([float(np.interp(x, t, y)) for x in tg])   # fill the gap (B)
    tr, sp = call_integrals(tg, yg)
    out["total"] = (tr, sp)
    say(f"integral of T dt over 0..48 min: trapezoid = {tr:.3f}, Simpson = {sp:.3f} "
        f"C*min  (mean temp {sp / 48:.3f} C)")
    try:
        call_integrals(tg[:-1], yg[:-1])            # 47 intervals -> odd
    except ValueError as e:
        say(f"odd number of intervals rejected: {e}")

    # 7. Forecast (G) ------------------------------------------------------
    section("7. Forecast (G): how will the system change later?  [lecture 8]")
    cmp_rows = {}
    for h in (0.5, 0.1):
        for name, solver in (("Euler", euler_solve), ("RK4", rk4_solve)):
            res = compare_with_exact(solver, heating_rhs, heating_exact,
                                     0.0, T0, 49.0, h)
            cmp_rows[(name, h)] = res
            say(f"{name:>5} h={h:<4} T(49) = {res['y'][-1]:.8f}  "
                f"max error = {res['max_error']:.2e} C")
    out["ode"] = cmp_rows
    fc = rk4_solve(heating_rhs, 0.0, T0, 120.0, 0.1)
    say(f"RK4 forecast: T(120) = {fc['y'][-1]:.3f} C, approaching the "
        "equilibrium of 25 C but never reaching it")
    t_ode = float(np.interp(LIMIT, fc["y"], fc["t"]))       # path is increasing
    out["ode_crossing"] = t_ode
    say(f"ODE model reaches {LIMIT:g} C at t = {t_ode:.2f} min "
        f"(cubic-trend answer from D: {t_cross:.2f} min; the ODE uses the "
        "physics, the cubic only the 49 noisy points)")
    try:
        euler_solve(heating_rhs, 0.0, T0, 49.0, -0.5)
    except ValueError as e:
        say(f"negative h rejected: {e}")

    # Decision summary -----------------------------------------------------
    section("DECISION")
    say(f"Result  : the system reaches {LIMIT:g} C at about {t_cross:.1f} min "
        f"(~{int(t_cross)} min {round((t_cross % 1) * 60)} s).")
    say("Accuracy: root-finding error < 1e-6 min, but the real uncertainty is "
        "about +/- 2 min (noise ~2% on a flat curve).")
    say("Limits  : cubic trend valid only inside 0..49 min; ODE forecast assumes "
        "a constant environment temperature.")

    section("Module status")
    for k in sorted(STATUS):
        say(f"  {k}: {STATUS[k]}")
    out["status"] = dict(STATUS)
    return out


if __name__ == "__main__":
    run()
