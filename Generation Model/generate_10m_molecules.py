import csv
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from fb_rnn import BiSyLSTM
from helper import clean_molecule
from one_hot_encoder import SMILESEncoder


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_fold_1_epochs_9")
OUTPUT_DIR = os.path.join(BASE_DIR, "generated")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "molecules_fold_1_epochs_9_T_0.7_target_10000000.csv")

MOLECULE_SIZE = 151
ENCODING_SIZE = 55
HIDDEN_UNITS = 256
TEMPERATURE = 0.7
TARGET_COUNT = 10_000_000
SAMPLE_BATCH_SIZE = 128
STARTING_TOKEN = "G"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    current_seed = int(time.time() * 1000) % 1_000_000
    np.random.seed(current_seed)
    torch.manual_seed(current_seed)

    encoder = SMILESEncoder()
    starting_token = encoder.encode([STARTING_TOKEN])

    model = BiSyLSTM(
        molecule_size=MOLECULE_SIZE,
        encoding_dim=ENCODING_SIZE,
        lr=0.001,
        hidden_units=HIDDEN_UNITS,
    )
    model.build(MODEL_PATH)

    generated_count = 0
    last_time = time.time()

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["SMILES", "Generation_Time_s"])

        with tqdm(total=TARGET_COUNT, desc="Generating molecules", unit="molecule") as pbar:
            while generated_count < TARGET_COUNT:
                batch_size = min(SAMPLE_BATCH_SIZE, TARGET_COUNT - generated_count)
                batch = model.sample_batch(middle_token=starting_token, T=TEMPERATURE, batch_size=batch_size)
                smiles_batch = encoder.decode(batch)

                for smiles in smiles_batch:
                    cleaned = clean_molecule(smiles, "BiSyLSTM")
                    now = time.time()
                    writer.writerow([cleaned, now - last_time])
                    last_time = now
                    generated_count += 1
                    pbar.update(1)
                    if generated_count >= TARGET_COUNT:
                        break

    print(f"Saved molecules to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
