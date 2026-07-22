import importlib.util
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "CSV"
RESULTS_DIR = BASE_DIR / "Results"

MODULE_PATH = BASE_DIR / "formula_models.py"
OUTPUT_DIR = RESULTS_DIR
TRACE_PATH = OUTPUT_DIR / "run_formula_selection_trace.txt"
VNU_INPUT = CSV_DIR / "Cumulative Data (Valid, Novel & Unique).csv"
DTD_INPUT_REBUILT = CSV_DIR / "Cumulative Data (D6000,Td300).csv"

BROAD_MODELS = [
    "weibull_cdf",
    "bertalanffy_3p",
    "janoschek_4p",
    "mmf_4p",
    "hill_3p",
    "cumulative_asymptotic_grid",
    "asymptotic_exp",
    "brody_3p",
    "cumulative_hyperbola_grid",
    "michaelis_menten_2p",
    "logistic_4p",
    "gompertz_3p",
    "richards_4p",
]

PAPER_MODELS = [
    "weibull_cdf",
    "clench_2p",
    "negative_exp_2p",
    "chapman_richards_4p",
    "bertalanffy_3p",
    "janoschek_4p",
    "hill_3p",
]

PRESETS = [
    {
        "name": "broad",
        "models": BROAD_MODELS,
        "hard_max_x": 650_000_000,
        "min_extra_x": 120_000_000,
        "min_extra_multiplier": 6.0,
        "stop_consecutive_steps": 250,
        "stop_near_plateau_ratio": 0.996,
        "ranking_csv": OUTPUT_DIR / "formula_ranking_broad.csv",
        "top3_csv": OUTPUT_DIR / "formula_top3_summary_broad.csv",
        "summary_csv": OUTPUT_DIR / "formula_best_summary_broad.csv",
        "vnu_fit_csv": OUTPUT_DIR / "vnu_formula_fit_broad.csv",
        "dtd_fit_csv": OUTPUT_DIR / "dtd_formula_fit_broad.csv",
    },
    {
        "name": "paper",
        "models": PAPER_MODELS,
        "hard_max_x": 500_000_000,
        "min_extra_x": 100_000_000,
        "min_extra_multiplier": 5.0,
        "stop_consecutive_steps": 220,
        "stop_near_plateau_ratio": 0.995,
        "ranking_csv": OUTPUT_DIR / "formula_ranking_paper.csv",
        "top3_csv": OUTPUT_DIR / "formula_top3_summary_paper.csv",
        "summary_csv": OUTPUT_DIR / "formula_best_summary_paper.csv",
        "vnu_fit_csv": OUTPUT_DIR / "vnu_formula_fit_paper.csv",
        "dtd_fit_csv": OUTPUT_DIR / "dtd_formula_fit_paper.csv",
    },
]


def load_module():
    spec = importlib.util.spec_from_file_location("fit_models_rebuilt_dtd", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def append_trace(text):
    with TRACE_PATH.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def build_candidates_with_trace(module, x_actual, y, series_name, preset_name):
    n = len(x_actual)
    split_idx = max(20, int(n * module.TRAIN_FRACTION))
    split_idx = min(split_idx, n - 5)

    x_train_full = x_actual[:split_idx]
    y_train_full = y[:split_idx]
    x_val = x_actual[split_idx:]
    y_val = y[split_idx:]
    x_train, y_train = module.downsample_xy(x_train_full, y_train_full, module.MAX_FIT_POINTS)
    x_fit_full, y_fit_full = module.downsample_xy(x_actual, y, module.MAX_FIT_POINTS)
    x_eval_reasonable = pd.Series(range(module.PREDICT_STEP, int(max(x_actual)) + module.PREDICT_STEP, module.PREDICT_STEP), dtype=float).to_numpy()

    candidates = []
    for model_name in module.FORMULA_MODEL_NAMES:
        append_trace(f"fit start preset={preset_name} series={series_name} model={model_name}")
        fitter = module.MODEL_FITTERS[model_name]
        row = {"序列名称": series_name, "模型": model_name}
        try:
            train_model = fitter(x_train, y_train)
            if not module.is_reasonable_prediction(train_model, x_eval_reasonable, y):
                raise ValueError("预测形状不合理")

            val_pred = module.np.maximum.accumulate(module.predict(train_model, x_val))
            row["RMSE_验证集"] = module.rmse(y_val, val_pred)
            row["MAPE_验证集"] = module.mape(y_val, val_pred)
            row["平台估计值"] = module.plateau_from_model(train_model)

            refit_model = fitter(x_fit_full, y_fit_full)
            if not module.is_reasonable_prediction(refit_model, x_eval_reasonable, y):
                raise ValueError("全量重拟合后预测形状不合理")

            x_end = module.find_extrapolation_end(refit_model, float(module.np.max(x_actual)))
            x_pred = module.np.arange(module.PREDICT_STEP, x_end + module.PREDICT_STEP, module.PREDICT_STEP, dtype=float)
            y_pred = module.np.maximum.accumulate(module.predict(refit_model, x_pred))

            row["RMSE_全观测区间"] = module.rmse(y, module.np.maximum.accumulate(module.predict(refit_model, x_actual)))
            row["MAPE_全观测区间"] = module.mape(y, module.np.maximum.accumulate(module.predict(refit_model, x_actual)))
            row["外推终点实际生成分子数"] = int(x_end)

            candidates.append(
                {
                    "row": row,
                    "score": (row["RMSE_验证集"], row["MAPE_验证集"], row["RMSE_全观测区间"]),
                    "model": refit_model,
                    "x_pred": x_pred,
                    "y_pred": y_pred,
                    "fit_df": module.build_fit_dataframe(x_actual, y, x_pred, y_pred),
                }
            )
            append_trace(
                f"fit ok preset={preset_name} series={series_name} model={model_name} "
                f"rmse_val={row['RMSE_验证集']:.4f} rmse_all={row['RMSE_全观测区间']:.4f}"
            )
        except Exception as exc:
            row["RMSE_验证集"] = module.np.nan
            row["MAPE_验证集"] = module.np.nan
            row["平台估计值"] = module.np.nan
            row["RMSE_全观测区间"] = module.np.nan
            row["MAPE_全观测区间"] = module.np.nan
            row["外推终点实际生成分子数"] = module.np.nan
            row["失败原因"] = str(exc)
            candidates.append({"row": row, "score": None, "model": None, "x_pred": None, "y_pred": None, "fit_df": None})
            append_trace(f"fit fail preset={preset_name} series={series_name} model={model_name} reason={exc}")
    return candidates


def run_preset(preset):
    append_trace(f"start preset={preset['name']}")
    module = load_module()
    append_trace(f"module loaded preset={preset['name']}")
    module.FORMULA_MODEL_NAMES = list(preset["models"])
    module.HARD_MAX_X = preset["hard_max_x"]
    module.MIN_EXTRA_X = preset["min_extra_x"]
    module.MIN_EXTRA_MULTIPLIER = preset["min_extra_multiplier"]
    module.STOP_CONSECUTIVE_STEPS = preset["stop_consecutive_steps"]
    module.STOP_NEAR_PLATEAU_RATIO = preset["stop_near_plateau_ratio"]
    module.SERIES_CONFIGS[0]["input_csv"] = str(VNU_INPUT)
    module.SERIES_CONFIGS[1]["input_csv"] = str(DTD_INPUT_REBUILT)
    module.SERIES_CONFIGS[0]["output_csv"] = str(preset["vnu_fit_csv"])
    module.SERIES_CONFIGS[1]["output_csv"] = str(preset["dtd_fit_csv"])

    x_vnu, y_vnu = module.load_series(str(VNU_INPUT))
    append_trace(f"vnu loaded preset={preset['name']} n={len(x_vnu)}")
    vnu_candidates = build_candidates_with_trace(module, x_vnu, y_vnu, "VNU", preset["name"])
    append_trace(f"vnu candidates preset={preset['name']} count={len(vnu_candidates)}")
    vnu_ranked = module.rank_candidates(vnu_candidates)
    append_trace(f"vnu ranked preset={preset['name']} valid={len(vnu_ranked)}")
    best_vnu = vnu_ranked[0]

    x_dtd, y_dtd = module.load_series(str(DTD_INPUT_REBUILT))
    append_trace(f"dtd loaded preset={preset['name']} n={len(x_dtd)}")
    dtd_candidates = build_candidates_with_trace(module, x_dtd, y_dtd, "D_Td_Selected", preset["name"])
    append_trace(f"dtd candidates preset={preset['name']} count={len(dtd_candidates)}")
    dtd_ranked = module.rank_dtd_candidates_with_constraint(dtd_candidates, best_vnu)
    append_trace(f"dtd ranked preset={preset['name']} valid={len(dtd_ranked)}")
    best_dtd = dtd_ranked[0]

    ranking_df = pd.DataFrame([item["row"] for item in vnu_candidates] + [item["row"] for item in dtd_candidates])
    sort_columns = [col for col in ["序列名称", "RMSE_验证集", "MAPE_验证集", "RMSE_全观测区间"] if col in ranking_df.columns]
    ranking_df = ranking_df.sort_values(sort_columns, na_position="last")
    ranking_df.to_csv(preset["ranking_csv"], index=False, encoding="utf-8-sig")
    append_trace(f"ranking written preset={preset['name']}")

    top3_rows = []
    top3_rows.extend(module.build_top3_rows("VNU", vnu_ranked))
    top3_rows.extend(module.build_top3_rows("D_Td_Selected", dtd_ranked, constraint_note="按VNU约束优先级和拟合误差综合排序"))
    pd.DataFrame(top3_rows).to_csv(preset["top3_csv"], index=False, encoding="utf-8-sig")
    append_trace(f"top3 written preset={preset['name']}")

    summary_rows = [
        module.build_summary_row("VNU", best_vnu, x_vnu, str(preset["vnu_fit_csv"])),
        module.build_summary_row(
            "D_Td_Selected",
            best_dtd,
            x_dtd,
            str(preset["dtd_fit_csv"]),
            constraint_note="在不超过VNU平台/曲线的候选中选择最优公式",
        ),
    ]
    pd.DataFrame(summary_rows).to_csv(preset["summary_csv"], index=False, encoding="utf-8-sig")
    append_trace(f"summary written preset={preset['name']}")

    best_vnu["fit_df"].to_csv(preset["vnu_fit_csv"], index=False, encoding="utf-8-sig")
    best_dtd["fit_df"].to_csv(preset["dtd_fit_csv"], index=False, encoding="utf-8-sig")
    append_trace(f"fit csv written preset={preset['name']}")

    return {
        "preset": preset["name"],
        "ranking_csv": str(preset["ranking_csv"]),
        "top3_csv": str(preset["top3_csv"]),
        "summary_csv": str(preset["summary_csv"]),
        "vnu_best_model": best_vnu["row"]["模型"],
        "dtd_best_model": best_dtd["row"]["模型"],
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TRACE_PATH.write_text("start\n", encoding="utf-8")
    results = [run_preset(preset) for preset in PRESETS]
    for result in results:
        append_trace(str(result))
        print(result)


if __name__ == "__main__":
    main()
