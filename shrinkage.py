from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np

TENORS = (
    "1M", "2M", "3M", "6M", "9M", "12M", "15M",
    "18M", "21M", "24M", "27M", "30M", "33M", "36M",
)
MODELS = (
    "Separate OLS",
    "Pooled OLS",
    "Rolling CV shrinkage",
    "Adaptive EB shrinkage",
    "Frozen shrinkage",
    "Covariance-adjusted EB",
    "Full-covariance EB",
)
SEPARATE, POOLED, ROLLING, ADAPTIVE, FROZEN, COVARIANCE, FULL = range(7)
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
INK = "#172635"
TEAL = "#087E83"
BLUE = "#4078A9"
ORANGE = "#A9683B"
GREY = "#607381"
GRID = "#E3E9ED"


@dataclass(frozen=True)
class Config:
    train_window: int = 500
    refit_days: int = 20
    beta_hac_lags: int = 5
    loss_hac_lags: int = 20
    bootstrap_reps: int = 1999
    bootstrap_block: int = 20
    seed: int = 20261120


def excel_date(value):
    return datetime(1899, 12, 30) + timedelta(days=float(value))


def locate_workbook(path):
    if path:
        candidate = Path(path).expanduser()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Workbook not found: {candidate.resolve()}")

    candidates = sorted({
        file.resolve()
        for folder in (Path.cwd(), Path(__file__).resolve().parent)
        for file in folder.glob("AllData*.xlsx")
    })
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one AllData*.xlsx file; found {len(candidates)}: "
            f"{[str(file) for file in candidates]}. Use --input PATH."
        )
    return candidates[0]


def load_workbook(path):
    dates, spots, surfaces, maturities, rates, dividends = [], [], [], [], [], []
    grid = None
    block = None

    with ZipFile(path) as workbook:
        with workbook.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ET.iterparse(sheet, events=("end",)):
                if row.tag != NS + "row":
                    continue

                row_number = int(row.attrib["r"])
                slot = (row_number - 1) % 18 + 1
                cells = {}
                for cell in row.findall(NS + "c"):
                    column = "".join(c for c in cell.attrib.get("r", "") if c.isalpha())
                    if column in ("B", "C", "Q", "R") or column in "DEFGHIJKLMNOP":
                        element = cell.find(NS + "v")
                        try:
                            cells[column] = float(element.text) if element is not None else np.nan
                        except (TypeError, ValueError):
                            cells[column] = np.nan

                if slot == 2:
                    block = {"date": cells.get("B", np.nan)}
                elif slot == 3:
                    block["spot"] = cells.get("B", np.nan)
                elif slot == 4:
                    current_grid = np.array([cells.get(column, np.nan) for column in "DEFGHIJKLMNOP"])
                    if grid is None:
                        grid = current_grid
                    elif not np.allclose(grid, current_grid, atol=1e-10, rtol=0):
                        raise ValueError(f"Moneyness grid differs at row {row_number}.")
                    block.update(iv=[], maturity=[], rate=[], dividend=[])
                elif 5 <= slot <= 18:
                    block["iv"].append([cells.get(column, np.nan) for column in "DEFGHIJKLMNOP"])
                    block["maturity"].append(cells.get("C", np.nan))
                    block["rate"].append(cells.get("Q", np.nan))
                    block["dividend"].append(cells.get("R", np.nan))
                    if slot == 18:
                        dates.append(block["date"])
                        spots.append(block["spot"])
                        surfaces.append(block["iv"])
                        maturities.append(block["maturity"])
                        rates.append(block["rate"])
                        dividends.append(block["dividend"])
                row.clear()

    if grid is None or len(dates) < 800:
        raise ValueError("Invalid source workbook or insufficient observations.")

    ordering = np.argsort(dates)
    data = {
        "dates": np.asarray(dates)[ordering],
        "spot": np.asarray(spots)[ordering],
        "iv": np.asarray(surfaces)[ordering],
        "maturity": np.asarray(maturities)[ordering],
        "rate": np.asarray(rates)[ordering],
        "dividend": np.asarray(dividends)[ordering],
        "moneyness": grid,
    }

    if data["iv"].shape != (len(dates), len(TENORS), 13):
        raise ValueError("Expected 14 maturities and 13 moneyness levels per day.")
    if any(not np.isfinite(values).all() for values in data.values()):
        raise ValueError("The source workbook contains missing or non-finite numeric values.")
    if np.any(np.diff(data["dates"]) <= 0) or np.any(data["spot"] <= 0):
        raise ValueError("Dates must be strictly increasing and index levels positive.")
    if not any(
        np.allclose(grid, expected, atol=1e-5)
        for expected in (np.arange(.70, 1.301, .05), np.arange(1.30, .699, -.05))
    ):
        raise ValueError("Expected an unchanged strike-to-spot (K/S) grid from 0.70 to 1.30.")
    if not (0 < data["iv"].min() and data["iv"].max() < 2.5):
        raise ValueError("Implied volatilities must be expressed as decimal fractions.")
    if not (0 < data["maturity"].min() and data["maturity"].max() < 4.1):
        raise ValueError("Time to maturity must be expressed in years.")
    if max(abs(data["rate"]).max(), abs(data["dividend"]).max()) > .5:
        raise ValueError("Interest and dividend rates must be expressed as decimal fractions.")
    return data


def bsm_vega(spot, strike_to_spot, maturity, rate, dividend, volatility):
    d1 = (
        -np.log(strike_to_spot)
        + (rate - dividend + .5 * volatility**2) * maturity
    ) / (volatility * np.sqrt(maturity))
    return (
        spot * np.exp(-dividend * maturity)
        * np.exp(-.5 * d1**2) * np.sqrt(maturity)
        / np.sqrt(2 * np.pi)
    )


def lagged_realized_volatility(log_returns):
    rv = np.full(len(log_returns), np.nan)
    shift = np.full(len(log_returns), np.nan)
    for t in range(40, len(log_returns)):
        recent = np.std(log_returns[t - 20:t], ddof=1) * np.sqrt(252)
        previous = np.std(log_returns[t - 40:t - 20], ddof=1) * np.sqrt(252)
        rv[t] = recent
        if min(recent, previous) > 1e-12:
            shift[t] = abs(np.log(recent / previous))
    return rv, shift


def build_panel(data, tenor):
    maturity_index = TENORS.index(tenor)
    surface = data["iv"][:, maturity_index]
    returns = np.diff(np.log(data["spot"]))
    changes = np.diff(surface, axis=0)
    vega = bsm_vega(
        data["spot"][:-1, None],
        data["moneyness"][None, :],
        data["maturity"][:-1, maturity_index, None],
        data["rate"][:-1, maturity_index, None],
        data["dividend"][:-1, maturity_index, None],
        surface[:-1],
    )
    if not np.isfinite(vega).all() or np.any(vega <= 0):
        raise ValueError("Invalid Black-Scholes-Merton vega weights.")
    rv, shift = lagged_realized_volatility(returns)
    atm_index = int(np.argmin(abs(data["moneyness"] - 1)))
    return {
        "returns": returns,
        "changes": changes,
        "weights": vega**2,
        "dates": data["dates"][1:],
        "moneyness": data["moneyness"],
        "atm_iv": surface[:-1, atm_index],
        "rv": rv,
        "shift": shift,
    }


def fit_estimators(returns, changes, hac_lags):
    centered_x = returns - returns.mean()
    centered_y = changes - changes.mean(axis=0)
    sum_xx = float(centered_x @ centered_x)
    if sum_xx <= 1e-14:
        raise ValueError("Degenerate returns in the estimation window.")

    separate = centered_x @ centered_y / sum_xx
    pooled = np.full_like(separate, separate.mean())
    residuals = centered_y - np.outer(centered_x, separate)
    scores = centered_x[:, None] * residuals
    covariance = scores.T @ scores

    for lag in range(1, min(hac_lags, len(returns) - 1) + 1):
        cross = scores[lag:].T @ scores[:-lag]
        covariance += (1 - lag / (hac_lags + 1)) * (cross + cross.T)
    covariance = (covariance + covariance.T) / (2 * sum_xx**2)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0)
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
    variances = np.maximum(np.diag(covariance), 1e-20)
    cross_section_variance = float(np.var(separate, ddof=1))
    tau_squared = max(0., cross_section_variance - float(np.mean(variances)))
    reliability = tau_squared / (tau_squared + variances)
    adaptive = pooled + reliability * (separate - pooled)

    k = len(separate)
    centering = np.eye(k) - np.ones((k, k)) / k
    covariance_noise = float(np.trace(centering @ covariance) / (k - 1))
    adjusted_tau = max(0., cross_section_variance - covariance_noise)
    adjusted_reliability = adjusted_tau / (adjusted_tau + variances)
    adjusted = pooled + adjusted_reliability * (separate - pooled)
    spectral_weights = adjusted_tau / (adjusted_tau + eigenvalues) if adjusted_tau > 0 else np.zeros(k)
    full_covariance = pooled + eigenvectors @ (
        spectral_weights * (eigenvectors.T @ (separate - pooled))
    )
    return {
        "separate": separate,
        "pooled": pooled,
        "adaptive": adaptive,
        "covariance": adjusted,
        "full": full_covariance,
        "reliability": reliability,
        "x_mean": float(returns.mean()),
        "y_mean": changes.mean(axis=0),
    }


def predict(fitted, returns, slopes):
    return fitted["y_mean"][None, :] + (
        returns[:, None] - fitted["x_mean"]
    ) * slopes[None, :]


def tune_common_weight(returns, changes, weights, config):
    numerator = 0.
    denominator = 0.
    minimum = max(100, len(returns) // 2)

    for end in range(minimum, len(returns), config.refit_days):
        fitted = fit_estimators(returns[:end], changes[:end], config.beta_hac_lags)
        horizon = slice(end, min(end + config.refit_days, len(returns)))
        predicted_pooled = predict(fitted, returns[horizon], fitted["pooled"])
        predicted_separate = predict(fitted, returns[horizon], fitted["separate"])
        displacement = predicted_separate - predicted_pooled
        numerator += float(np.sum(weights[horizon] * (changes[horizon] - predicted_pooled) * displacement))
        denominator += float(np.sum(weights[horizon] * displacement**2))

    return float(np.clip(numerator / denominator, 0., 1.)) if denominator > 1e-20 else .5


def evaluate(panel, window, config, first_test=None):
    x, y, w = panel["returns"], panel["changes"], panel["weights"]
    start = window if first_test is None else first_test
    if not 100 <= window <= start < len(x):
        raise ValueError("Invalid training-window or evaluation-start configuration.")

    test_indices = np.arange(start, len(x))
    predictions = np.empty((len(test_indices), len(panel["moneyness"]), len(MODELS)))
    high_iv = np.empty(len(test_indices), dtype=bool)
    high_rv = np.empty(len(test_indices), dtype=bool)
    folds = []
    frozen_weight = tune_common_weight(x[:window], y[:window], w[:window], config)

    for anchor in range(start, len(x), config.refit_days):
        train = slice(anchor - window, anchor)
        test = slice(anchor, min(anchor + config.refit_days, len(x)))
        fitted = fit_estimators(x[train], y[train], config.beta_hac_lags)
        cv_weight = tune_common_weight(x[train], y[train], w[train], config)
        rolling = fitted["pooled"] + cv_weight * (fitted["separate"] - fitted["pooled"])
        frozen = fitted["pooled"] + frozen_weight * (fitted["separate"] - fitted["pooled"])
        slopes = (
            fitted["separate"], fitted["pooled"], rolling, fitted["adaptive"],
            frozen, fitted["covariance"], fitted["full"],
        )
        predictions[anchor - start:test.stop - start] = np.stack(
            [predict(fitted, x[test], beta) for beta in slopes], axis=2
        )

        rv_history = panel["rv"][train]
        rv_history = rv_history[np.isfinite(rv_history)]
        if len(rv_history) < 100:
            raise ValueError("Insufficient historical realized volatility data.")
        high_iv[anchor - start:test.stop - start] = (
            panel["atm_iv"][test] >= np.median(panel["atm_iv"][train])
        )
        high_rv[anchor - start:test.stop - start] = panel["rv"][test] >= np.median(rv_history)
        folds.append({
            "date": panel["dates"][anchor],
            "common_weight": cv_weight,
            "mean_reliability": float(np.mean(fitted["reliability"])),
            "separate_beta": fitted["separate"],
            "adaptive_beta": fitted["adaptive"],
        })

    actual = y[test_indices]
    selected_weights = w[test_indices]
    numerators = np.sum(selected_weights[:, :, None] * (actual[:, :, None] - predictions)**2, axis=1)
    denominators = selected_weights.sum(axis=1)
    if not np.isfinite(predictions).all() or not np.isfinite(numerators).all():
        raise ValueError("Non-finite model predictions or losses.")
    return {
        "dates": panel["dates"][test_indices],
        "moneyness": panel["moneyness"],
        "actual": actual,
        "predictions": predictions,
        "weights": selected_weights,
        "numerators": numerators,
        "denominators": denominators,
        "high_iv": high_iv,
        "high_rv": high_rv,
        "folds": folds,
        "frozen_weight": frozen_weight,
    }


def weighted_mse(result, mask=None):
    selected = np.ones(len(result["dates"]), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not selected.any():
        raise ValueError("Cannot evaluate an empty group.")
    return result["numerators"][selected].sum(axis=0) / result["denominators"][selected].sum()


def relative_gain(result, benchmark=ROLLING, mask=None):
    values = weighted_mse(result, mask)
    return float(100 * (1 - values[ADAPTIVE] / values[benchmark]))


def bootstrap_indices(n, config):
    generator = np.random.default_rng(config.seed)
    starts = generator.integers(0, n, size=(config.bootstrap_reps, math.ceil(n / config.bootstrap_block)))
    return ((starts[:, :, None] + np.arange(config.bootstrap_block)) % n).reshape(config.bootstrap_reps, -1)[:, :n]


def bootstrap_gain(result, indices, benchmark=ROLLING, mask=None):
    selected = np.ones(len(result["dates"]), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    baseline = np.where(selected, result["numerators"][:, benchmark], 0.)
    adaptive = np.where(selected, result["numerators"][:, ADAPTIVE], 0.)
    if baseline.sum() <= 0:
        raise ValueError("Baseline loss is nonpositive.")
    numerator = baseline[indices].sum(axis=1)
    denominator = adaptive[indices].sum(axis=1)
    replications = np.divide(
        100 * (numerator - denominator), numerator,
        out=np.full(len(numerator), np.nan), where=numerator > 0,
    )
    replications = replications[np.isfinite(replications)]
    if len(replications) < .95 * len(indices):
        raise ValueError("Too few valid bootstrap draws.")
    return float(100 * (1 - adaptive.sum() / baseline.sum())), *map(
        float, np.quantile(replications, [.025, .975])
    )


def hac_regression(y, design, lags, weights=None):
    y = np.asarray(y, dtype=float)
    x = np.asarray(design, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, p = x.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if n < max(40, 10 * p) or np.linalg.matrix_rank(x) < p or np.any(w <= 0):
        raise ValueError("Degenerate HAC regression design or weights.")
    inverse = np.linalg.pinv(x.T @ (w[:, None] * x))
    beta = inverse @ (x.T @ (w * y))
    residual = y - x @ beta
    scores = w[:, None] * x * residual[:, None]
    covariance = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        cross = scores[lag:].T @ scores[:-lag]
        covariance += (1 - lag / (lags + 1)) * (cross + cross.T)
    variance = inverse @ covariance @ inverse
    standard_error = np.sqrt(np.maximum(np.diag(variance), 0))
    statistics = np.divide(beta, standard_error, out=np.full(p, np.nan), where=standard_error > 0)
    statistics[(standard_error == 0) & (np.abs(beta) < 1e-15)] = 0
    p_values = np.array([math.erfc(abs(z) / np.sqrt(2)) if np.isfinite(z) else np.nan for z in statistics])
    return {
        "estimate": beta,
        "se": standard_error,
        "p": p_values,
        "low": beta - 1.96 * standard_error,
        "high": beta + 1.96 * standard_error,
    }


def paired_hac(result, benchmark, config):
    daily = (result["numerators"][:, benchmark] - result["numerators"][:, ADAPTIVE]) / result["denominators"].mean()
    return hac_regression(daily, np.ones((len(daily), 1)), config.loss_hac_lags)


def regime_hac(result, name, config):
    indicator = result[name].astype(float)
    differential = (result["numerators"][:, ROLLING] - result["numerators"][:, ADAPTIVE]) / result["denominators"]
    design = np.column_stack((np.ones(len(indicator)), indicator))
    return hac_regression(differential, design, config.loss_hac_lags, result["denominators"])


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    previous = 0.
    for rank, position in enumerate(order):
        previous = max(previous, min(1., (len(p_values) - rank) * p_values[position]))
        adjusted[position] = previous
    return adjusted


def write_csv(path, columns, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(records)


def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#C2CCD3",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": .8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    return plt, FuncFormatter(lambda value, _: f"{value:g}")


def figure_frame(plt, title, subtitle, note, figsize=(9., 5.4), left=.15):
    figure, axis = plt.subplots(figsize=figsize)
    figure.subplots_adjust(left=left, right=.94, bottom=.19, top=.77)
    figure.text(.09, .96, title, ha="left", va="top", fontsize=14, fontweight="bold")
    figure.text(.09, .895, subtitle, ha="left", va="top", fontsize=9, color=GREY)
    figure.text(.09, .055, note, ha="left", va="bottom", fontsize=8, color=GREY)
    return figure, axis


def save_figure(plt, figure, directory, filename):
    for extension in ("pdf", "png", "svg"):
        figure.savefig(directory / f"{filename}.{extension}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(figure)


def strike_intervals(result, indices):
    baseline = result["weights"] * (result["actual"] - result["predictions"][:, :, ROLLING])**2
    adaptive = result["weights"] * (result["actual"] - result["predictions"][:, :, ADAPTIVE])**2
    estimate = 100 * (1 - adaptive.sum(axis=0) / baseline.sum(axis=0))
    a = baseline[indices].sum(axis=1)
    b = adaptive[indices].sum(axis=1)
    draws = 100 * (1 - b / a)
    low, high = np.quantile(draws, [.025, .975], axis=0)
    return estimate, low, high


def create_figures(primary, matched, config, directory):
    import matplotlib.dates as mdates
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    plt, numeric = setup_plots()
    dates = [excel_date(date) for date in primary["dates"]]
    moneyness = primary["moneyness"]
    ordering = np.argsort(moneyness)
    boot = bootstrap_indices(len(dates), config)
    errors = weighted_mse(primary)

    figure, axis = figure_frame(
        plt, "Out-of-sample model comparison",
        f"3-month options | {len(dates)} trading days | {config.train_window}-day rolling estimation window",
        "Conditional evaluation using observed same-day index returns; lower loss is better.", left=.30,
    )
    chosen = (SEPARATE, POOLED, ROLLING, ADAPTIVE)
    values = errors[list(chosen)] * 10_000
    positions = np.arange(len(chosen))
    axis.scatter(values, positions, color=[GREY, GREY, TEAL, ORANGE], s=85, zorder=3)
    axis.set_yticks(positions, [MODELS[i] for i in chosen])
    axis.invert_yaxis()
    axis.set_xlim(values.min() - .02, values.max() + .03)
    for y, value in zip(positions, values):
        axis.annotate(f"{value:.5f}", (value, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    axis.set_xlabel("Vega²-weighted MSE (squared IV percentage points)")
    axis.grid(axis="x")
    save_figure(plt, figure, directory, "figure_01_model_comparison")

    folds = primary["folds"]
    separate_beta = np.mean([fold["separate_beta"] for fold in folds], axis=0)
    adaptive_beta = np.mean([fold["adaptive_beta"] for fold in folds], axis=0)
    figure, axis = figure_frame(
        plt, "Return sensitivity across moneyness",
        "Averages of rolling slope estimates across out-of-sample folds",
        "Descriptive coefficient estimates; not identified causal effects.",
    )
    axis.plot(moneyness[ordering], separate_beta[ordering], "-o", color=INK, lw=1.6, ms=4, label="Separate OLS")
    axis.plot(moneyness[ordering], adaptive_beta[ordering], "-s", color=TEAL, lw=1.9, ms=4, label="Adaptive EB")
    axis.axhline(separate_beta.mean(), ls="--", color=GREY, label="Pooled slope")
    axis.set_xlabel("Strike-to-spot ratio (K/S)")
    axis.set_ylabel("Slope (IV pp per 1 pp index log return)")
    axis.grid(axis="y")
    axis.legend(fontsize=9)
    save_figure(plt, figure, directory, "figure_02_return_sensitivity")

    figure, axis = figure_frame(
        plt, "Evolution of shrinkage weights",
        "Weight on separate OLS: 0 = full pooling; 1 = no shrinkage",
        "All parameters use historical training data only and remain fixed within each test block.",
    )
    fold_dates = [excel_date(fold["date"]) for fold in folds]
    axis.plot(fold_dates, [fold["common_weight"] for fold in folds], color=INK, lw=1.7, label="Rolling CV common weight")
    axis.plot(fold_dates, [fold["mean_reliability"] for fold in folds], color=TEAL, lw=1.9, label="Mean adaptive reliability")
    axis.set_ylim(-.03, 1.03)
    axis.set_ylabel("Weight on separate OLS (unitless)")
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.grid(axis="y")
    axis.legend(loc="lower left", fontsize=9)
    save_figure(plt, figure, directory, "figure_03_shrinkage_weights")

    by_strike = strike_intervals(primary, boot)
    figure, axis = figure_frame(
        plt, "Adaptive EB performance by moneyness",
        "Relative improvement over rolling CV shrinkage | pointwise 95% block-bootstrap intervals",
        "Exploratory: intervals are not adjusted for 13 simultaneous comparisons.",
    )
    axis.errorbar(
        moneyness[ordering], by_strike[0][ordering],
        yerr=[by_strike[0][ordering] - by_strike[1][ordering], by_strike[2][ordering] - by_strike[0][ordering]],
        fmt="o", color=TEAL, ecolor=GREY, capsize=3, ms=5, lw=1.4,
    )
    axis.axhline(0, ls="--", color=GREY, lw=1)
    axis.set_xlabel("Strike-to-spot ratio (K/S)")
    axis.set_ylabel("Relative MSE reduction vs rolling CV (%)")
    axis.grid(axis="y")
    save_figure(plt, figure, directory, "figure_04_moneyness_intervals")

    groups = (
        ("All trading days", np.ones(len(dates), dtype=bool)),
        ("High lagged ATM IV", primary["high_iv"]),
        ("Low lagged ATM IV", ~primary["high_iv"]),
        ("High lagged realized volatility", primary["high_rv"]),
        ("Low lagged realized volatility", ~primary["high_rv"]),
    )
    subgroup_rows = [(label, int(mask.sum()), *bootstrap_gain(primary, boot, ROLLING, mask)) for label, mask in groups]
    figure, axis = figure_frame(
        plt, "Conditional performance by volatility regime",
        "Adaptive EB vs rolling CV shrinkage | 95% block-bootstrap intervals",
        "Pointwise intervals are descriptive; HAC high-minus-low tests are reported separately.",
        figsize=(9.5, 5.4), left=.39,
    )
    for position, (label, count, value, low, high) in enumerate(subgroup_rows):
        axis.plot((low, high), (position, position), color=GREY, lw=2)
        axis.plot((low, high), (position, position), "|", color=GREY, ms=10)
        axis.scatter(value, position, color=TEAL if value >= 0 else ORANGE, s=48, zorder=3)
    axis.set_yticks(range(len(subgroup_rows)), [f"{name} (n={n})" for name, n, *_ in subgroup_rows])
    axis.invert_yaxis()
    axis.axvline(0, color=INK, ls="--", lw=1)
    axis.set_xlabel("Relative vega²-weighted MSE reduction (%)")
    axis.grid(axis="x")
    save_figure(plt, figure, directory, "figure_05_regime_comparison")

    maturities = ("1M", "3M", "6M", "12M")
    windows = (250, 500, 750)
    matrix = np.array([[relative_gain(matched[(tenor, window)]) for tenor in maturities] for window in windows])
    boundary = max(.05, float(np.max(np.abs(matrix))) * 1.12)
    diverging = LinearSegmentedColormap.from_list("loss_difference", ["#B5795F", "#F4F5F5", TEAL])
    figure, axis = figure_frame(
        plt, "Robustness across window length and tenor",
        "Adaptive EB vs rolling CV | identical test and re-estimation dates",
        "Exploratory relative MSE differences; cell colors do not indicate significance.",
        figsize=(9.2, 5.4), left=.23,
    )
    figure.subplots_adjust(right=.85)
    image = axis.imshow(matrix, cmap=diverging, norm=TwoSlopeNorm(vmin=-boundary, vcenter=0, vmax=boundary), aspect="auto")
    axis.set_xticks(range(len(maturities)), ("1 month", "3 months", "6 months", "12 months"))
    axis.set_yticks(range(len(windows)), [f"{w} days" for w in windows])
    axis.set_xlabel("Option tenor")
    axis.set_ylabel("Rolling estimation window")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            color = "white" if abs(value) > boundary * .60 else INK
            axis.text(j, i, f"{value:+.2f}%", ha="center", va="center", fontsize=10, color=color)
    colorbar = figure.colorbar(image, ax=axis, fraction=.047, pad=.025)
    colorbar.set_label("Relative MSE reduction (%)")
    save_figure(plt, figure, directory, "figure_06_matched_robustness")

    differential = (
        primary["numerators"][:, ROLLING] - primary["numerators"][:, ADAPTIVE]
    ) / primary["denominators"].mean() * 10_000
    figure, axis = figure_frame(
        plt, "Cumulative normalized loss differential",
        "Rolling CV shrinkage minus adaptive EB | positive values favor adaptive EB",
        "Sum of normalized daily loss differences; neither mean MSE nor trading P&L.",
    )
    axis.plot(dates, np.cumsum(differential), color=TEAL, lw=1.9)
    axis.axhline(0, color=GREY, ls="--", lw=1)
    axis.set_ylabel("Cumulative loss difference (squared IV pp)")
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.grid(axis="y")
    save_figure(plt, figure, directory, "figure_07_cumulative_loss")

    return subgroup_rows, (by_strike[0], by_strike[1], by_strike[2]), matrix


def export_results(source, directory, primary, matched, config):
    model_mse = weighted_mse(primary)
    write_csv(
        directory / "01_model_comparison.csv",
        ["model", "weighted_mse_decimal_iv_squared", "weighted_mse_iv_pp_squared"],
        [(model, model_mse[index], model_mse[index] * 10_000) for index, model in enumerate(MODELS)],
    )

    boot = bootstrap_indices(len(primary["dates"]), config)
    comparisons = []
    for benchmark in (ROLLING, SEPARATE, POOLED, FROZEN):
        gain, low, high = bootstrap_gain(primary, boot, benchmark)
        test = paired_hac(primary, benchmark, config)
        comparisons.append((MODELS[benchmark], gain, low, high, *(
            float(test[key][0]) for key in ("estimate", "se", "p", "low", "high")
        )))
    write_csv(
        directory / "02_paired_model_tests.csv",
        ["benchmark", "adaptive_gain_pct", "bootstrap_low_pct", "bootstrap_high_pct", "loss_difference_iv2", "hac_se", "hac_p", "hac_low_iv2", "hac_high_iv2"],
        comparisons,
    )

    contrasts = []
    for regime in ("high_iv", "high_rv"):
        fit = regime_hac(primary, regime, config)
        contrasts.append((regime, *(
            float(fit[key][1]) for key in ("estimate", "se", "p", "low", "high")
        )))
    write_csv(
        directory / "03_regime_hac.csv",
        ["regime", "high_minus_low_iv2", "hac_se", "hac_p", "hac_low_iv2", "hac_high_iv2"],
        contrasts,
    )

    p_values = [comparisons[0][6], contrasts[0][3]]
    adjusted = holm_adjust(p_values)
    write_csv(
        directory / "04_primary_hypotheses.csv",
        ["hypothesis", "hac_p", "holm_adjusted_p"],
        [("Adaptive EB vs rolling CV", p_values[0], adjusted[0]),
         ("High-minus-low lagged ATM IV interaction", p_values[1], adjusted[1])],
    )

    common_dates = matched[("3M", 500)]["dates"]
    if not all(np.array_equal(result["dates"], common_dates) for result in matched.values()):
        raise AssertionError("Robustness comparisons must use identical OOS dates.")
    write_csv(
        directory / "05_matched_robustness.csv",
        ["tenor", "window_days", "oos_days", "mse_separate", "mse_pooled", "mse_rolling_cv", "mse_adaptive_eb", "adaptive_vs_separate_pct", "adaptive_vs_rolling_pct"],
        [(tenor, window, len(result["dates"]), *weighted_mse(result)[:4],
          relative_gain(result, SEPARATE), relative_gain(result, ROLLING))
         for (tenor, window), result in matched.items()],
    )

    write_csv(
        directory / "06_daily_loss_numerators.csv",
        ["date", "sum_lagged_vega_squared", *[f"weighted_loss_numerator_{model}" for model in MODELS]],
        [(excel_date(date).date().isoformat(), primary["denominators"][i], *primary["numerators"][i])
         for i, date in enumerate(primary["dates"])],
    )

    groups, strike, _ = create_figures(primary, matched, config, directory)
    write_csv(
        directory / "07_regime_bootstrap.csv",
        ["regime", "days", "adaptive_gain_pct", "pointwise_ci_low_pct", "pointwise_ci_high_pct"],
        groups,
    )
    write_csv(
        directory / "08_moneyness_bootstrap.csv",
        ["strike_to_spot", "adaptive_gain_pct", "pointwise_ci_low_pct", "pointwise_ci_high_pct"],
        zip(primary["moneyness"], *strike),
    )

    sha256 = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha256.update(chunk)
    manifest = {
        "source_file": source.name,
        "source_sha256": sha256.hexdigest(),
        "configuration": asdict(config),
        "oos_first_date": excel_date(primary["dates"][0]).date().isoformat(),
        "oos_last_date": excel_date(primary["dates"][-1]).date().isoformat(),
        "oos_days": len(primary["dates"]),
        "strike_day_observations": len(primary["dates"]) * len(primary["moneyness"]),
        "matched_oos_days": len(common_dates),
        "frozen_common_weight": primary["frozen_weight"],
        "evaluation": "Conditional, same-day observed index return; not an ex-ante forecast or P&L.",
    }
    (directory / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return model_mse, comparisons


def self_test():
    rng = np.random.default_rng(42)
    returns = rng.normal(0, .01, 300)
    responses = -returns[:, None] * np.linspace(.2, .7, 13) + rng.normal(0, .005, (300, 13))
    fitted = fit_estimators(returns, responses, 5)
    assert np.all((0 <= fitted["reliability"]) & (fitted["reliability"] <= 1))
    assert np.all(np.isfinite(fitted["full"]))
    config = Config()
    assert 0 <= tune_common_weight(returns, responses, np.ones_like(responses), config) <= 1
    assert np.isclose(holm_adjust([.01, .04])[0], .02)
    print("Self-test passed.")


def main():
    parser = argparse.ArgumentParser(description="Conditional OOS analysis of the S&P 500 implied-volatility surface")
    parser.add_argument("--input", type=str)
    parser.add_argument("--output", type=Path, default=Path("research_results"))
    parser.add_argument("--bootstrap", type=int, default=1999)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")

    config = Config(bootstrap_reps=args.bootstrap)
    source = locate_workbook(args.input)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        index = 2
        while (candidate := output.with_name(f"{output.name}_{index:02d}")).exists():
            index += 1
        output = candidate
    output.mkdir(parents=True, exist_ok=True)

    print(f"Loading {source.name}", flush=True)
    data = load_workbook(source)
    print("Estimating primary models and inference", flush=True)
    primary = evaluate(build_panel(data, "3M"), config.train_window, config)
    print("Estimating common-calendar robustness", flush=True)
    matched = {}
    for tenor in ("1M", "3M", "6M", "12M"):
        panel = build_panel(data, tenor)
        for window in (250, 500, 750):
            matched[(tenor, window)] = evaluate(panel, window, config, first_test=750)
        print(f"  {tenor} complete", flush=True)

    print("Exporting results and publication figures", flush=True)
    losses, comparisons = export_results(source, output, primary, matched, config)
    for index in (SEPARATE, POOLED, ROLLING, ADAPTIVE):
        print(f"{MODELS[index]:<27} {losses[index]:.12g}")
    print(f"Adaptive vs rolling CV: {comparisons[0][1]:+.4f}% | HAC p={comparisons[0][6]:.5f}")
    print(f"Saved to {output}", flush=True)


if __name__ == "__main__":
    main()
