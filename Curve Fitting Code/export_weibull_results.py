import importlib.util
import os

import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "CSV")
RESULTS_DIR = os.path.join(BASE_DIR, "Results")

MODULE_PATH = os.path.join(BASE_DIR, "formula_models.py")
OUTPUT_DIR = RESULTS_DIR
COMMON_END = 400_000_000
LOCAL_END = 15_000_000
STEP = 100

VNU_INPUT = os.path.join(CSV_DIR, "Cumulative Data (Valid, Novel & Unique).csv")
DTD_INPUT = os.path.join(CSV_DIR, "Cumulative Data (D6000,Td300).csv")

VNU_OUT = os.path.join(OUTPUT_DIR, "vnu_weibull_fit_400m.csv")
DTD_OUT = os.path.join(OUTPUT_DIR, "dtd_weibull_fit_400m.csv")
MERGED_OUT = os.path.join(OUTPUT_DIR, "combined_weibull_fit_400m.csv")
LOCAL_COMPARE_OUT = os.path.join(OUTPUT_DIR, "combined_weibull_fit_local_15m.csv")


def load_module():
    spec = importlib.util.spec_from_file_location("fit_models_400m_rebuilt_dtd", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_series_df(module, series_csv_path):
    x_actual, y = module.load_series(series_csv_path)
    model = module.fit_weibull_cdf(x_actual, y)
    x_pred = np.arange(STEP, COMMON_END + STEP, STEP, dtype=float)
    y_pred = np.maximum.accumulate(module.predict(model, x_pred))
    fit_df = module.build_fit_dataframe(x_actual, y, x_pred, y_pred)
    fit_df["平台估计值"] = round(module.plateau_from_model(model), 1)
    return fit_df


def build_partition_merged(vnu_df, dtd_df):
    merged = pd.DataFrame()
    merged["实际生成分子数"] = vnu_df["实际生成分子数"]
    merged["有效分子_观测原始累计"] = vnu_df["原始累计分子数"].where(vnu_df["区间类型"] == "观测区间")
    merged["有效分子_weibull外推"] = vnu_df["拟合外推累计分子数"].where(vnu_df["区间类型"] == "外推区间")
    merged["含能分子_观测原始累计"] = dtd_df["原始累计分子数"].where(dtd_df["区间类型"] == "观测区间")
    merged["含能分子_weibull外推"] = dtd_df["拟合外推累计分子数"].where(dtd_df["区间类型"] == "外推区间")
    merged["有效分子_weibull平台线"] = float(vnu_df["平台估计值"].iloc[0])
    merged["含能分子_weibull平台线"] = float(dtd_df["平台估计值"].iloc[0])
    return merged


def build_local_compare(vnu_df, dtd_df):
    vnu_local = vnu_df[vnu_df["实际生成分子数"] <= LOCAL_END].copy()
    dtd_local = dtd_df[dtd_df["实际生成分子数"] <= LOCAL_END].copy()

    out = pd.DataFrame()
    out["实际生成分子数"] = vnu_local["实际生成分子数"]
    out["有效分子_观测原始累计"] = vnu_local["原始累计分子数"]
    out["有效分子_weibull预测全区间"] = vnu_local["拟合外推累计分子数"]
    out["含能分子_观测原始累计"] = dtd_local["原始累计分子数"]
    out["含能分子_weibull预测全区间"] = dtd_local["拟合外推累计分子数"]
    out["有效分子_weibull平台线"] = float(vnu_local["平台估计值"].iloc[0])
    out["含能分子_weibull平台线"] = float(dtd_local["平台估计值"].iloc[0])
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    module = load_module()

    vnu_df = build_series_df(module, VNU_INPUT)
    dtd_df = build_series_df(module, DTD_INPUT)

    vnu_df.to_csv(VNU_OUT, index=False, encoding="utf-8-sig")
    dtd_df.to_csv(DTD_OUT, index=False, encoding="utf-8-sig")

    merged_df = build_partition_merged(vnu_df, dtd_df)
    merged_df.to_csv(MERGED_OUT, index=False, encoding="utf-8-sig")

    local_compare_df = build_local_compare(vnu_df, dtd_df)
    local_compare_df.to_csv(LOCAL_COMPARE_OUT, index=False, encoding="utf-8-sig")

    print(f"已输出: {VNU_OUT}")
    print(f"已输出: {DTD_OUT}")
    print(f"已输出: {MERGED_OUT}")
    print(f"已输出: {LOCAL_COMPARE_OUT}")


if __name__ == "__main__":
    main()
