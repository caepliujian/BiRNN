import os

import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "CSV")
RESULTS_DIR = os.path.join(BASE_DIR, "Results")

INPUT_CSV = os.path.join(CSV_DIR, "Filtered Molecules (Valid, Novel & Unique).csv")
OUTPUT_DIR = RESULTS_DIR
OUTPUT_NEW_DIR = CSV_DIR

SOURCE_ROW_INDEX_COLUMN = "source_row_index"
D_COLUMN = "D(m/s)_Pred"
TD_COLUMN = "Td(°C)_Pred"
MIN_D = 6000.0
MIN_TD = 300.0
BUCKET_SIZE = 100
TOTAL_GENERATED_MOLECULES = 10_000_000

FILTERED_OUTPUT_CSV = os.path.join(CSV_DIR, "Heat-Resistant Energetic Molecules (D6000,Td300).csv")
BUCKET_OUTPUT_CSV = os.path.join(RESULTS_DIR, "dtd_selected_bucket_counts.csv")
CUMULATIVE_OUTPUT_CSV = os.path.join(RESULTS_DIR, "dtd_selected_cumulative_counts_full.csv")
SIMPLE_CUMULATIVE_OUTPUT_CSV = os.path.join(CSV_DIR, "Cumulative Data (D6000,Td300).csv")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_NEW_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    source_idx = pd.to_numeric(df[SOURCE_ROW_INDEX_COLUMN], errors="coerce")
    d_values = pd.to_numeric(df[D_COLUMN], errors="coerce")
    td_values = pd.to_numeric(df[TD_COLUMN], errors="coerce")

    valid_mask = source_idx.notna()
    select_mask = valid_mask & (d_values >= MIN_D) & (td_values >= MIN_TD)
    filtered_df = df.loc[select_mask].copy()
    filtered_df.to_csv(FILTERED_OUTPUT_CSV, index=False, encoding="utf-8-sig")

    max_source_row_index = int(source_idx.loc[valid_mask].max())
    total_molecules = max(int(TOTAL_GENERATED_MOLECULES), max_source_row_index + 1)
    total_bucket_count = int(np.ceil(total_molecules / BUCKET_SIZE))

    selected_source_idx = source_idx.loc[select_mask].astype(np.int64).to_numpy()
    bucket_indices_zero_based = (selected_source_idx // BUCKET_SIZE).astype(np.int64)
    unique_bucket_indices, counts = np.unique(bucket_indices_zero_based, return_counts=True)
    bucket_count_map = {int(bucket_index): int(count) for bucket_index, count in zip(unique_bucket_indices, counts)}

    records = []
    cumulative_count = 0
    cumulative_molecule_count = 0
    for bucket_index_zero_based in range(total_bucket_count):
        bucket_index = bucket_index_zero_based + 1
        start_idx = bucket_index_zero_based * BUCKET_SIZE
        end_idx = min(start_idx + BUCKET_SIZE - 1, total_molecules - 1)
        molecule_count_in_bucket = end_idx - start_idx + 1
        selected_count = bucket_count_map.get(bucket_index_zero_based, 0)
        cumulative_count += selected_count
        cumulative_molecule_count += molecule_count_in_bucket

        records.append(
            {
                "bucket_index": bucket_index,
                "start_row_index": start_idx,
                "end_row_index": end_idx,
                "molecule_count_in_bucket": molecule_count_in_bucket,
                "selected_count": selected_count,
                "selected_ratio": selected_count / molecule_count_in_bucket if molecule_count_in_bucket > 0 else 0.0,
                "cumulative_molecule_count": cumulative_molecule_count,
                "cumulative_count": cumulative_count,
                "cumulative_ratio_seen": cumulative_count / cumulative_molecule_count if cumulative_molecule_count > 0 else 0.0,
            }
        )

    bucket_df = pd.DataFrame(records)
    bucket_df["rolling_mean_5"] = bucket_df["selected_count"].rolling(50, min_periods=1).mean()
    bucket_df["rolling_mean_20"] = bucket_df["selected_count"].rolling(2000, min_periods=1).mean()

    bucket_output_df = bucket_df[
        [
            "bucket_index",
            "start_row_index",
            "end_row_index",
            "molecule_count_in_bucket",
            "selected_count",
            "selected_ratio",
            "rolling_mean_5",
            "rolling_mean_20",
        ]
    ].copy()
    bucket_output_df.to_csv(BUCKET_OUTPUT_CSV, index=False, encoding="utf-8-sig")

    cumulative_output_df = bucket_df[
        [
            "bucket_index",
            "start_row_index",
            "end_row_index",
            "molecule_count_in_bucket",
            "selected_count",
            "cumulative_molecule_count",
            "cumulative_count",
            "cumulative_ratio_seen",
        ]
    ].copy()
    cumulative_output_df.insert(5, "incremental_count", cumulative_output_df["selected_count"])
    cumulative_output_df.to_csv(CUMULATIVE_OUTPUT_CSV, index=False, encoding="utf-8-sig")

    simple_cumulative_df = cumulative_output_df[["bucket_index", "cumulative_count"]].rename(
        columns={"bucket_index": "批次序号", "cumulative_count": "累计分子数"}
    )
    simple_cumulative_df.to_csv(SIMPLE_CUMULATIVE_OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"输入行数: {len(df)}")
    print(f"最大原始序号: {max_source_row_index}")
    print(f"按阈值筛选后的含能分子数: {len(filtered_df)}")
    print(f"总 bucket 数: {total_bucket_count}")
    print(f"已输出: {FILTERED_OUTPUT_CSV}")
    print(f"已输出: {BUCKET_OUTPUT_CSV}")
    print(f"已输出: {CUMULATIVE_OUTPUT_CSV}")
    print(f"已输出: {SIMPLE_CUMULATIVE_OUTPUT_CSV}")


if __name__ == "__main__":
    main()
