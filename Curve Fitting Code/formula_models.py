import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "CSV")
RESULTS_DIR = os.path.join(BASE_DIR, "Results")
OUTPUT_DIR = RESULTS_DIR
BATCH_SIZE = 100

SERIES_CONFIGS = [
    {
        "name": "VNU",
        "input_csv": os.path.join(CSV_DIR, "Cumulative Data (Valid, Novel & Unique).csv"),
        "output_csv": os.path.join(RESULTS_DIR, "vnu_best_formula_fit.csv"),
        "title": "Valid, Novel and Unique Molecules",
        "color": "#d62728",
    },
    {
        "name": "D_Td_Selected",
        "input_csv": os.path.join(CSV_DIR, "Cumulative Data (D6000,Td300).csv"),
        "output_csv": os.path.join(RESULTS_DIR, "dtd_best_formula_fit.csv"),
        "title": "Heat-Resistant Energetic Molecules",
        "color": "#2ca02c",
    },
]

RANKING_CSV = os.path.join(RESULTS_DIR, "formula_ranking_all.csv")
TOP3_SUMMARY_CSV = os.path.join(RESULTS_DIR, "formula_top3_summary_all.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "formula_best_summary_all.csv")
PLOT_PNG = os.path.join(RESULTS_DIR, "formula_best_plot_all.png")
TOP3_PLOT_PNG = os.path.join(RESULTS_DIR, "formula_top3_plot_all.png")

TRAIN_FRACTION = 0.85
MAX_FIT_POINTS = 2500
PREDICT_STEP = 100
HARD_MAX_X = 400_000_000
MIN_EXTRA_X = 50_000_000
MIN_EXTRA_MULTIPLIER = 4.0
STOP_GAIN_PER_100 = 0.2
STOP_CONSECUTIVE_STEPS = 150
STOP_NEAR_PLATEAU_RATIO = 0.992
PLATEAU_MAX_MULTIPLIER = 25.0
CONSISTENCY_TOLERANCE = 1e-6


def downsample_xy(x, y, max_points):
    if len(x) <= max_points:
        return x, y
    keep = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return x[keep], y[keep]


def scale_x(x):
    x = np.asarray(x, dtype=float)
    x_scale = float(np.max(x))
    if x_scale <= 0:
        x_scale = 1.0
    return x / x_scale, x_scale


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), 1e-8)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))


def safe_curve_fit(func, x, y, p0, bounds, maxfev=40000):
    with warnings.catch_warnings():
        warnings.simplefilter("error", OptimizeWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=maxfev)
    return [float(v) for v in popt]


def plateau_from_model(model):
    t = model["type"]
    p = [float(v) for v in model["params"]]
    if t in {
        "cumulative_hyperbola_grid",
        "cumulative_asymptotic_grid",
        "negative_exp_2p",
        "michaelis_menten_2p",
        "chapman_richards_4p",
        "hill_3p",
        "gompertz_3p",
        "bertalanffy_3p",
        "richards_4p",
        "brody_3p",
        "janoschek_4p",
        "mmf_4p",
    }:
        return float(p[0])
    if t == "clench_2p":
        a_val, b_val = p
        return float(a_val / max(b_val, 1e-12))
    if t in {"logistic_4p", "weibull_cdf"}:
        return float(max(p[0], p[1]))
    if t == "asymptotic_exp":
        return float(p[0])
    raise ValueError(f"unknown model type: {t}")


def predict(model, x):
    x = np.asarray(x, dtype=float)
    xs = x / float(model["x_scale"])
    t = model["type"]
    p = [float(v) for v in model["params"]]

    if t == "cumulative_hyperbola_grid":
        l_val, k_val = p
        return l_val * xs / (k_val + xs)
    if t == "cumulative_asymptotic_grid":
        l_val, k_val = p
        return l_val * (1.0 - np.exp(-k_val * xs))
    if t == "michaelis_menten_2p":
        vmax, km = p
        return vmax * xs / (km + xs)
    if t == "clench_2p":
        a_val, b_val = p
        return (a_val * xs) / (1.0 + b_val * xs)
    if t == "logistic_4p":
        y0, y1, k, x0 = p
        return y0 + (y1 - y0) / (1.0 + np.exp(-k * (xs - x0)))
    if t == "weibull_cdf":
        y0, y1, lam, k = p
        z = np.maximum(xs / lam, 0.0)
        return y0 + (y1 - y0) * (1.0 - np.exp(-(z ** k)))
    if t == "asymptotic_exp":
        c, a, b = p
        return c + a * np.exp(-b * xs)
    if t == "negative_exp_2p":
        l_val, k_val = p
        return l_val * (1.0 - np.exp(-k_val * xs))
    if t == "gompertz_3p":
        l_val, k_val, x0 = p
        return l_val * np.exp(-np.exp(-k_val * (xs - x0)))
    if t == "hill_3p":
        l_val, k_val, h_val = p
        z = np.maximum(xs, 0.0)
        return l_val * (z**h_val) / (k_val**h_val + z**h_val)
    if t == "bertalanffy_3p":
        l_val, k_val, m_val = p
        return l_val * np.power(1.0 - np.exp(-k_val * np.maximum(xs, 0.0)), m_val)
    if t == "richards_4p":
        l_val, a_val, k_val, nu_val = p
        return l_val / np.power(1.0 + a_val * np.exp(-k_val * xs), 1.0 / nu_val)
    if t == "chapman_richards_4p":
        l_val, a_val, k_val, m_val = p
        inner = np.maximum(1.0 - a_val * np.exp(-k_val * np.maximum(xs, 0.0)), 0.0)
        return l_val * np.power(inner, m_val)
    if t == "brody_3p":
        l_val, a_val, k_val = p
        return l_val * (1.0 - a_val * np.exp(-k_val * np.maximum(xs, 0.0)))
    if t == "janoschek_4p":
        l_val, y0, k_val, delta_val = p
        z = np.maximum(xs, 0.0)
        return l_val - (l_val - y0) * np.exp(-k_val * np.power(z, delta_val))
    if t == "mmf_4p":
        l_val, y0, b_val, d_val = p
        z = np.maximum(xs, 0.0)
        zd = np.power(z, d_val)
        return (y0 * b_val + l_val * zd) / (b_val + zd)
    raise ValueError(f"unknown model type: {t}")


def is_reasonable_prediction(model, x_eval, y_ref):
    pred = np.asarray(predict(model, x_eval), dtype=float)
    if not np.all(np.isfinite(pred)):
        return False
    if np.min(pred) < -1e-6:
        return False
    if np.min(np.diff(pred)) < -1e-6:
        return False
    plateau = plateau_from_model(model)
    y_max = float(np.max(y_ref))
    if plateau < y_max:
        return False
    if plateau > y_max * PLATEAU_MAX_MULTIPLIER:
        return False
    if pred[-1] > plateau + 1e-6:
        return False
    return True


def fit_cumulative_hyperbola_grid(x, y):
    xs, x_scale = scale_x(x)
    y_max = float(np.max(y))
    l_values = np.linspace(y_max * 1.01, y_max * 4.0, 60)
    k_values = np.logspace(-3, 1.4, 120)
    best_loss = None
    best_params = None
    for l_val in l_values:
        preds = l_val * xs[None, :] / (k_values[:, None] + xs[None, :])
        losses = np.mean((preds - y[None, :]) ** 2, axis=1)
        idx = int(np.argmin(losses))
        loss = float(losses[idx])
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_params = [float(l_val), float(k_values[idx])]
    return {"type": "cumulative_hyperbola_grid", "params": best_params, "x_scale": x_scale}


def fit_cumulative_asymptotic_grid(x, y):
    xs, x_scale = scale_x(x)
    y_max = float(np.max(y))
    l_values = np.linspace(y_max * 1.01, y_max * 4.0, 60)
    k_values = np.logspace(-2.5, 2.0, 120)
    best_loss = None
    best_params = None
    for l_val in l_values:
        preds = l_val * (1.0 - np.exp(-np.outer(k_values, xs)))
        losses = np.mean((preds - y[None, :]) ** 2, axis=1)
        idx = int(np.argmin(losses))
        loss = float(losses[idx])
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_params = [float(l_val), float(k_values[idx])]
    return {"type": "cumulative_asymptotic_grid", "params": best_params, "x_scale": x_scale}


def fit_michaelis_menten_2p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, vmax, km):
        return vmax * z / (km + z)

    p0 = [float(np.max(y) * 1.2), 0.2]
    bounds = ([0.0, 1e-6], [y_upper, 20.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "michaelis_menten_2p", "params": params, "x_scale": x_scale}


def fit_clench_2p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 8.0, 1.0)

    def f(z, a_val, b_val):
        return (a_val * z) / (1.0 + b_val * z)

    y_max = float(np.max(y))
    p0 = [y_max * 4.0, 2.0]
    bounds = ([1e-8, 1e-8], [y_upper * 20.0, 100.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "clench_2p", "params": params, "x_scale": x_scale}


def fit_logistic_4p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, y0, y1, k, x0):
        return y0 + (y1 - y0) / (1.0 + np.exp(-k * (z - x0)))

    p0 = [float(np.percentile(y, 1)), float(np.percentile(y, 99)), 8.0, 0.5]
    bounds = ([0.0, 0.0, -200.0, -2.0], [y_upper, y_upper, 200.0, 3.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "logistic_4p", "params": params, "x_scale": x_scale}


def fit_weibull_cdf(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, y0, y1, lam, k):
        zz = np.maximum(z / lam, 0.0)
        return y0 + (y1 - y0) * (1.0 - np.exp(-(zz**k)))

    p0 = [float(np.percentile(y, 1)), float(np.percentile(y, 99)), 0.5, 2.0]
    bounds = ([0.0, 0.0, 1e-3, 0.1], [y_upper, y_upper, 20.0, 30.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "weibull_cdf", "params": params, "x_scale": x_scale}


def fit_asymptotic_exp(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, c, a, b):
        return c + a * np.exp(-b * z)

    c_guess = float(np.percentile(y, 85))
    a_guess = float(np.percentile(y, 10) - c_guess)
    p0 = [c_guess, a_guess, 5.0]
    bounds = ([0.0, -y_upper, 1e-6], [y_upper, y_upper, 500.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "asymptotic_exp", "params": params, "x_scale": x_scale}


def fit_negative_exp_2p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, k_val):
        return l_val * (1.0 - np.exp(-k_val * z))

    p0 = [float(np.max(y) * 1.2), 5.0]
    bounds = ([0.0, 1e-6], [y_upper, 500.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "negative_exp_2p", "params": params, "x_scale": x_scale}


def fit_gompertz_3p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, k_val, x0):
        return l_val * np.exp(-np.exp(-k_val * (z - x0)))

    p0 = [float(np.max(y) * 1.2), 6.0, 0.4]
    bounds = ([0.0, 1e-6, -2.0], [y_upper, 200.0, 3.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "gompertz_3p", "params": params, "x_scale": x_scale}


def fit_hill_3p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, k_val, h_val):
        zz = np.maximum(z, 0.0)
        return l_val * (zz**h_val) / (k_val**h_val + zz**h_val)

    p0 = [float(np.max(y) * 1.2), 0.3, 2.0]
    bounds = ([0.0, 1e-4, 0.2], [y_upper, 20.0, 20.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "hill_3p", "params": params, "x_scale": x_scale}


def fit_bertalanffy_3p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, k_val, m_val):
        return l_val * np.power(1.0 - np.exp(-k_val * np.maximum(z, 0.0)), m_val)

    p0 = [float(np.max(y) * 1.2), 5.0, 1.5]
    bounds = ([0.0, 1e-6, 0.2], [y_upper, 300.0, 10.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "bertalanffy_3p", "params": params, "x_scale": x_scale}


def fit_richards_4p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, a_val, k_val, nu_val):
        return l_val / np.power(1.0 + a_val * np.exp(-k_val * z), 1.0 / nu_val)

    p0 = [float(np.max(y) * 1.2), 5.0, 8.0, 1.0]
    bounds = ([0.0, 1e-6, 1e-6, 0.05], [y_upper, 500.0, 200.0, 20.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "richards_4p", "params": params, "x_scale": x_scale}


def fit_chapman_richards_4p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, a_val, k_val, m_val):
        inner = np.maximum(1.0 - a_val * np.exp(-k_val * np.maximum(z, 0.0)), 0.0)
        return l_val * np.power(inner, m_val)

    p0 = [float(np.max(y) * 1.15), 0.9, 4.0, 1.3]
    bounds = ([0.0, 0.05, 1e-5, 0.3], [y_upper, 1.0, 80.0, 6.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds, maxfev=12000)
    return {"type": "chapman_richards_4p", "params": params, "x_scale": x_scale}


def fit_brody_3p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, a_val, k_val):
        return l_val * (1.0 - a_val * np.exp(-k_val * np.maximum(z, 0.0)))

    p0 = [float(np.max(y) * 1.2), 0.95, 6.0]
    bounds = ([0.0, 1e-4, 1e-6], [y_upper, 1.0, 300.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "brody_3p", "params": params, "x_scale": x_scale}


def fit_janoschek_4p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, y0, k_val, delta_val):
        zz = np.maximum(z, 0.0)
        return l_val - (l_val - y0) * np.exp(-k_val * np.power(zz, delta_val))

    p0 = [float(np.max(y) * 1.2), float(np.percentile(y, 1)), 6.0, 1.2]
    bounds = ([0.0, 0.0, 1e-6, 0.1], [y_upper, y_upper, 300.0, 8.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "janoschek_4p", "params": params, "x_scale": x_scale}


def fit_mmf_4p(x, y):
    xs, x_scale = scale_x(x)
    y_upper = max(float(np.max(y)) * 4.0, 1.0)

    def f(z, l_val, y0, b_val, d_val):
        zz = np.maximum(z, 0.0)
        zd = np.power(zz, d_val)
        return (y0 * b_val + l_val * zd) / (b_val + zd)

    p0 = [float(np.max(y) * 1.2), float(np.percentile(y, 1)), 0.5, 2.0]
    bounds = ([0.0, 0.0, 1e-6, 0.2], [y_upper, y_upper, 20.0, 12.0])
    params = safe_curve_fit(f, xs, y, p0=p0, bounds=bounds)
    return {"type": "mmf_4p", "params": params, "x_scale": x_scale}


MODEL_FITTERS = {
    "cumulative_hyperbola_grid": fit_cumulative_hyperbola_grid,
    "cumulative_asymptotic_grid": fit_cumulative_asymptotic_grid,
    "michaelis_menten_2p": fit_michaelis_menten_2p,
    "clench_2p": fit_clench_2p,
    "logistic_4p": fit_logistic_4p,
    "weibull_cdf": fit_weibull_cdf,
    "asymptotic_exp": fit_asymptotic_exp,
    "negative_exp_2p": fit_negative_exp_2p,
    "gompertz_3p": fit_gompertz_3p,
    "hill_3p": fit_hill_3p,
    "bertalanffy_3p": fit_bertalanffy_3p,
    "richards_4p": fit_richards_4p,
    "chapman_richards_4p": fit_chapman_richards_4p,
    "brody_3p": fit_brody_3p,
    "janoschek_4p": fit_janoschek_4p,
    "mmf_4p": fit_mmf_4p,
}
FORMULA_MODEL_NAMES = list(MODEL_FITTERS.keys())


def find_extrapolation_end(model, observed_x_max):
    target_min_x = min(HARD_MAX_X, max(observed_x_max + MIN_EXTRA_X, observed_x_max * MIN_EXTRA_MULTIPLIER))
    plateau = float(max(plateau_from_model(model), 1e-8))
    x_now = int(observed_x_max)
    streak = 0
    while x_now < HARD_MAX_X:
        y1 = float(predict(model, np.array([x_now]))[0])
        y2 = float(predict(model, np.array([x_now + PREDICT_STEP]))[0])
        gain = y2 - y1
        if gain < STOP_GAIN_PER_100:
            streak += 1
        else:
            streak = 0
        x_now += PREDICT_STEP
        reached_plateau_zone = y2 >= plateau * STOP_NEAR_PLATEAU_RATIO
        if x_now >= target_min_x and streak >= STOP_CONSECUTIVE_STEPS and reached_plateau_zone:
            break
    return int(min(x_now, HARD_MAX_X))


def load_series(csv_path):
    df = pd.read_csv(csv_path)
    x_batch = pd.to_numeric(df["批次序号"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["累计分子数"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x_batch) & np.isfinite(y)
    x_batch = x_batch[mask]
    y = y[mask]
    order = np.argsort(x_batch)
    x_actual = x_batch[order] * float(BATCH_SIZE)
    y = y[order]
    return x_actual, y


def build_fit_dataframe(x_actual, y, x_pred, y_pred):
    fit_df = pd.DataFrame(
        {
            "实际生成分子数": x_pred.astype(int),
            "原始累计分子数": np.nan,
            "拟合外推累计分子数": np.round(y_pred, 1),
            "区间类型": np.where(x_pred <= float(np.max(x_actual)), "观测区间", "外推区间"),
        }
    )
    observed_index = (x_actual / float(PREDICT_STEP)).astype(int) - 1
    fit_df.loc[observed_index, "原始累计分子数"] = np.round(y, 1)
    return fit_df


def build_candidate_results(x_actual, y, series_name):
    n = len(x_actual)
    split_idx = max(20, int(n * TRAIN_FRACTION))
    split_idx = min(split_idx, n - 5)

    x_train_full = x_actual[:split_idx]
    y_train_full = y[:split_idx]
    x_val = x_actual[split_idx:]
    y_val = y[split_idx:]
    x_train, y_train = downsample_xy(x_train_full, y_train_full, MAX_FIT_POINTS)
    x_fit_full, y_fit_full = downsample_xy(x_actual, y, MAX_FIT_POINTS)

    x_eval_reasonable = np.arange(PREDICT_STEP, int(max(x_actual)) + PREDICT_STEP, PREDICT_STEP, dtype=float)
    candidates = []

    for model_name in FORMULA_MODEL_NAMES:
        fitter = MODEL_FITTERS[model_name]
        row = {
            "序列名称": series_name,
            "模型": model_name,
        }
        try:
            train_model = fitter(x_train, y_train)
            if not is_reasonable_prediction(train_model, x_eval_reasonable, y):
                raise ValueError("预测形状不合理")

            val_pred = np.maximum.accumulate(predict(train_model, x_val))
            row["RMSE_验证集"] = rmse(y_val, val_pred)
            row["MAPE_验证集"] = mape(y_val, val_pred)
            row["平台估计值"] = plateau_from_model(train_model)

            refit_model = fitter(x_fit_full, y_fit_full)
            if not is_reasonable_prediction(refit_model, x_eval_reasonable, y):
                raise ValueError("全量重拟合后预测形状不合理")

            x_end = find_extrapolation_end(refit_model, float(np.max(x_actual)))
            x_pred = np.arange(PREDICT_STEP, x_end + PREDICT_STEP, PREDICT_STEP, dtype=float)
            y_pred = np.maximum.accumulate(predict(refit_model, x_pred))

            row["RMSE_全观测区间"] = rmse(y, np.maximum.accumulate(predict(refit_model, x_actual)))
            row["MAPE_全观测区间"] = mape(y, np.maximum.accumulate(predict(refit_model, x_actual)))
            row["外推终点实际生成分子数"] = int(x_end)

            candidates.append(
                {
                    "row": row,
                    "score": (row["RMSE_验证集"], row["MAPE_验证集"], row["RMSE_全观测区间"]),
                    "model": refit_model,
                    "x_pred": x_pred,
                    "y_pred": y_pred,
                    "fit_df": build_fit_dataframe(x_actual, y, x_pred, y_pred),
                }
            )
        except Exception as exc:
            row["RMSE_验证集"] = np.nan
            row["MAPE_验证集"] = np.nan
            row["平台估计值"] = np.nan
            row["RMSE_全观测区间"] = np.nan
            row["MAPE_全观测区间"] = np.nan
            row["外推终点实际生成分子数"] = np.nan
            row["失败原因"] = str(exc)
            candidates.append({"row": row, "score": None, "model": None, "x_pred": None, "y_pred": None, "fit_df": None})

    return candidates


def select_best_candidate(candidates):
    valid = rank_candidates(candidates)
    if not valid:
        raise RuntimeError("没有可用公式模型")
    return valid[0]


def rank_candidates(candidates):
    valid = [item for item in candidates if item["score"] is not None]
    valid.sort(key=lambda item: item["score"])
    return valid


def rank_dtd_candidates_with_constraint(candidates, vnu_candidate):
    valid = [item for item in candidates if item["score"] is not None]
    if not valid:
        raise RuntimeError("D_Td_Selected 没有可用公式模型")

    vnu_plateau = plateau_from_model(vnu_candidate["model"])
    vnu_x = np.asarray(vnu_candidate["x_pred"], dtype=float)
    vnu_y = np.asarray(vnu_candidate["y_pred"], dtype=float)

    constrained = []
    fallback = []
    remaining = []
    for item in valid:
        plateau_ok = plateau_from_model(item["model"]) <= vnu_plateau + CONSISTENCY_TOLERANCE
        common_x_end = int(min(np.max(vnu_x), np.max(item["x_pred"])))
        common_x = np.arange(PREDICT_STEP, common_x_end + PREDICT_STEP, PREDICT_STEP, dtype=float)
        dtd_common = np.maximum.accumulate(predict(item["model"], common_x))
        vnu_common = np.maximum.accumulate(predict(vnu_candidate["model"], common_x))
        curve_ok = bool(np.all(dtd_common <= vnu_common + CONSISTENCY_TOLERANCE))
        item["row"]["满足VNU上界约束"] = plateau_ok
        item["row"]["满足VNU曲线约束"] = curve_ok
        if plateau_ok and curve_ok:
            constrained.append(item)
        elif plateau_ok:
            fallback.append(item)
        else:
            remaining.append(item)

    constrained.sort(key=lambda item: item["score"])
    fallback.sort(key=lambda item: item["score"])
    remaining.sort(key=lambda item: item["score"])
    return constrained + fallback + remaining


def select_best_dtd_candidate_with_constraint(candidates, vnu_candidate):
    ranked = rank_dtd_candidates_with_constraint(candidates, vnu_candidate)
    if not ranked:
        raise RuntimeError("D_Td_Selected 没有可用公式模型")
    return ranked[0]


def build_summary_row(series_name, selected_candidate, x_actual, output_csv, constraint_note=None):
    model = selected_candidate["model"]
    row = {
        "序列名称": series_name,
        "最佳模型": selected_candidate["row"]["模型"],
        "观测终点实际生成分子数": int(np.max(x_actual)),
        "外推终点实际生成分子数": int(np.max(selected_candidate["x_pred"])),
        "平台估计值": float(plateau_from_model(model)),
        "RMSE_验证集": float(selected_candidate["row"]["RMSE_验证集"]),
        "MAPE_验证集": float(selected_candidate["row"]["MAPE_验证集"]),
        "RMSE_全观测区间": float(selected_candidate["row"]["RMSE_全观测区间"]),
        "MAPE_全观测区间": float(selected_candidate["row"]["MAPE_全观测区间"]),
        "输出CSV": output_csv,
    }
    if constraint_note is not None:
        row["选择说明"] = constraint_note
    return row


def build_top3_rows(series_name, ranked_candidates, constraint_note=None):
    rows = []
    for idx, item in enumerate(ranked_candidates[:3], start=1):
        row = {
            "序列名称": series_name,
            "排名": idx,
            "模型": item["row"]["模型"],
            "平台估计值": float(plateau_from_model(item["model"])),
            "RMSE_验证集": float(item["row"]["RMSE_验证集"]),
            "MAPE_验证集": float(item["row"]["MAPE_验证集"]),
            "RMSE_全观测区间": float(item["row"]["RMSE_全观测区间"]),
            "MAPE_全观测区间": float(item["row"]["MAPE_全观测区间"]),
            "外推终点实际生成分子数": int(np.max(item["x_pred"])),
        }
        if "满足VNU上界约束" in item["row"]:
            row["满足VNU上界约束"] = bool(item["row"]["满足VNU上界约束"])
        if "满足VNU曲线约束" in item["row"]:
            row["满足VNU曲线约束"] = bool(item["row"]["满足VNU曲线约束"])
        if constraint_note is not None:
            row["选择说明"] = constraint_note
        rows.append(row)
    return rows


def plot_best_models(series_results):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 1, figsize=(18, 9), constrained_layout=True)

    for ax, cfg, result in zip(axes, SERIES_CONFIGS, series_results):
        fit_df = result["fit_df"]
        x = pd.to_numeric(fit_df["实际生成分子数"], errors="coerce")
        raw_y = pd.to_numeric(fit_df["原始累计分子数"], errors="coerce")
        pred_y = pd.to_numeric(fit_df["拟合外推累计分子数"], errors="coerce")
        raw_mask = x.notna() & raw_y.notna()
        pred_mask = x.notna() & pred_y.notna()

        ax.plot(x[pred_mask], pred_y[pred_mask], color=cfg["color"], linewidth=2.4, label=f"最佳公式: {result['summary']['最佳模型']}")
        ax.plot(x[raw_mask], raw_y[raw_mask], color="#1f77b4", linewidth=1.6, alpha=0.85, label="原始累计")
        ax.axhline(result["summary"]["平台估计值"], color="#7f7f7f", linestyle="--", linewidth=1.3, alpha=0.85, label=f"平台估计: {result['summary']['平台估计值']:.1f}")
        ax.set_title(f"{cfg['title']}累计公式拟合")
        ax.set_xlabel("实际生成分子数")
        ax.set_ylabel("累计分子数")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right")
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    fig.suptitle("基于实际生成分子数的累计数据最佳公式拟合结果", fontsize=16)
    fig.savefig(PLOT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_top3_models(series_top_results):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 1, figsize=(18, 10), constrained_layout=True)
    curve_colors = ["#d62728", "#ff7f0e", "#9467bd"]

    for ax, cfg, result in zip(axes, SERIES_CONFIGS, series_top_results):
        raw_x = pd.to_numeric(result["best_fit_df"]["实际生成分子数"], errors="coerce")
        raw_y = pd.to_numeric(result["best_fit_df"]["原始累计分子数"], errors="coerce")
        raw_mask = raw_x.notna() & raw_y.notna()
        ax.plot(raw_x[raw_mask], raw_y[raw_mask], color="#1f77b4", linewidth=1.7, alpha=0.9, label="原始累计")

        for color, item in zip(curve_colors, result["top_candidates"]):
            fit_df = item["fit_df"]
            x = pd.to_numeric(fit_df["实际生成分子数"], errors="coerce")
            pred_y = pd.to_numeric(fit_df["拟合外推累计分子数"], errors="coerce")
            pred_mask = x.notna() & pred_y.notna()
            plateau = plateau_from_model(item["model"])
            label = f"#{item['rank']} {item['row']['模型']} | 平台 {plateau:.1f}"
            ax.plot(x[pred_mask], pred_y[pred_mask], color=color, linewidth=2.0, alpha=0.95, label=label)
            ax.axhline(plateau, color=color, linestyle="--", linewidth=1.0, alpha=0.45)

        ax.set_title(f"{cfg['title']}累计公式拟合前三名对比")
        ax.set_xlabel("实际生成分子数")
        ax.set_ylabel("累计分子数")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=9)
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    fig.suptitle("基于实际生成分子数的累计数据前三公式对比", fontsize=16)
    fig.savefig(TOP3_PLOT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    x_vnu, y_vnu = load_series(SERIES_CONFIGS[0]["input_csv"])
    x_dtd, y_dtd = load_series(SERIES_CONFIGS[1]["input_csv"])

    vnu_candidates = build_candidate_results(x_vnu, y_vnu, "VNU")
    vnu_ranked = rank_candidates(vnu_candidates)
    best_vnu = select_best_candidate(vnu_candidates)

    dtd_candidates = build_candidate_results(x_dtd, y_dtd, "D_Td_Selected")
    dtd_ranked = rank_dtd_candidates_with_constraint(dtd_candidates, best_vnu)
    best_dtd = select_best_dtd_candidate_with_constraint(dtd_candidates, best_vnu)

    best_vnu["fit_df"].to_csv(SERIES_CONFIGS[0]["output_csv"], index=False, encoding="utf-8-sig")
    best_dtd["fit_df"].to_csv(SERIES_CONFIGS[1]["output_csv"], index=False, encoding="utf-8-sig")

    all_ranking_rows = [item["row"] for item in vnu_candidates] + [item["row"] for item in dtd_candidates]
    ranking_df = pd.DataFrame(all_ranking_rows)
    sort_columns = [col for col in ["序列名称", "RMSE_验证集", "MAPE_验证集", "RMSE_全观测区间"] if col in ranking_df.columns]
    ranking_df = ranking_df.sort_values(sort_columns, na_position="last")
    ranking_df.to_csv(RANKING_CSV, index=False, encoding="utf-8-sig")

    top3_rows = []
    top3_rows.extend(build_top3_rows("VNU", vnu_ranked))
    top3_rows.extend(build_top3_rows("D_Td_Selected", dtd_ranked, constraint_note="按VNU约束优先级和拟合误差综合排序"))
    top3_df = pd.DataFrame(top3_rows)
    top3_df.to_csv(TOP3_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    summary_rows = [
        build_summary_row("VNU", best_vnu, x_vnu, SERIES_CONFIGS[0]["output_csv"]),
        build_summary_row("D_Td_Selected", best_dtd, x_dtd, SERIES_CONFIGS[1]["output_csv"], constraint_note="在不超过VNU平台/曲线的候选中选择最优公式"),
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    plot_best_models(
        [
            {"config": SERIES_CONFIGS[0], "fit_df": best_vnu["fit_df"], "summary": summary_rows[0], "model": best_vnu["model"]},
            {"config": SERIES_CONFIGS[1], "fit_df": best_dtd["fit_df"], "summary": summary_rows[1], "model": best_dtd["model"]},
        ]
    )
    plot_top3_models(
        [
            {
                "config": SERIES_CONFIGS[0],
                "best_fit_df": best_vnu["fit_df"],
                "top_candidates": [{**item, "rank": idx} for idx, item in enumerate(vnu_ranked[:3], start=1)],
            },
            {
                "config": SERIES_CONFIGS[1],
                "best_fit_df": best_dtd["fit_df"],
                "top_candidates": [{**item, "rank": idx} for idx, item in enumerate(dtd_ranked[:3], start=1)],
            },
        ]
    )

    print(f"已输出: {RANKING_CSV}")
    print(f"已输出: {TOP3_SUMMARY_CSV}")
    print(f"已输出: {SUMMARY_CSV}")
    print(f"已输出: {SERIES_CONFIGS[0]['output_csv']}")
    print(f"已输出: {SERIES_CONFIGS[1]['output_csv']}")
    print(f"已输出: {PLOT_PNG}")
    print(f"已输出: {TOP3_PLOT_PNG}")


if __name__ == "__main__":
    main()
