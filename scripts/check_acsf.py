#!/usr/bin/env python3

import sys
import json
import time
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
import datetime
import os
import math
import random
from typing import Optional
import argparse # argparseをインポート

# Project root resolution should be placed before importing hdnnp
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# ANSIカラーコード
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"

def log(message, level="INFO"):
    """指定されたレベルでメッセージを色付きでコンソールに出力します。"""
    colors = {"INFO": GREEN, "DEBUG": CYAN, "WARN": YELLOW, "ERROR": RED}
    print(f"{colors.get(level, RESET)}[{level}]{RESET} {message}")

try:
    # configからCPU使用率を読み込む
    ratio = hdnnp_config.CPU_USAGE_RATIO
    if not (0.0 < ratio <= 1.0):
        log(f"CPU_USAGE_RATIO in config must be between 0.0 and 1.0, but got {ratio}. Defaulting to 0.8.", level="WARN")
        ratio = 0.8
        
    total_cores = os.cpu_count()
    # 指定された割合でCPUスレッド数を計算
    num_threads = max(1, math.floor(total_cores * ratio))
    torch.set_num_threads(num_threads)
    # ログメッセージを修正
    log(f"PyTorch thread count set to {num_threads} ({total_cores} total cores available, {ratio*100:.0f}% usage).")
except Exception as e:
    log(f"Could not set PyTorch thread count automatically. Error: {e}", level="WARN")

from hdnnp.data_loader import get_dataloader
from hdnnp.symmetry_calculator_periodic import SymmetryCalculator
from hdnnp.acsf_processing import normalize_acsf, filter_irrelevant_acsfs

def update_config_from_json(config_path: Path):
    """JSONファイルから設定を読み込み、configモジュールを上書きする"""
    if not config_path.exists():
        log(f"Configuration file not found at {config_path}. Using default config.", level="WARN")
        return
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            saved_config = json.load(f)
        
        log(f"Loading and applying settings from {config_path}")
        for key, value in saved_config.items():
            if hasattr(hdnnp_config, key):
                if key == "DEFAULT_TORCH_DTYPE":
                    resolved_dtype = hdnnp_config.resolve_torch_dtype(value)
                    setattr(hdnnp_config, key, resolved_dtype)
                    torch.set_default_dtype(resolved_dtype)
                elif isinstance(getattr(hdnnp_config, key), Path):
                    setattr(hdnnp_config, key, Path(value))
                else:
                    setattr(hdnnp_config, key, value)
        log("Settings applied successfully.")
    except Exception as e:
        log(f"Error loading config from {config_path}: {e}. Using default config.", level="ERROR")

def set_random_seed(seed: int):
    """乱数シードを設定して再現性を確保します。"""
    torch.manual_seed(seed)
    # if use multi-GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # CuDNNの設定
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    log(f"Random seed set to {seed} for reproducibility.")

def calculate_and_save_sf_range(
    dataloader: torch.utils.data.DataLoader,
    sym_calc: SymmetryCalculator,
    device: torch.device,
):
    """
    データセット全体の対称性関数を計算し、各成分の最小値と最大値を保存します。
    LBFGS用に全データを1バッチで読み込むことを想定しています。
    """
    log("Calculating symmetry function range over the entire training set for extrapolation check...")
    
    try:
        data_batch = next(iter(dataloader))
    except StopIteration:
        log("Dataloader is empty. Cannot calculate SF range.", level="WARN")
        return

    R_padded = data_batch['R'].to(device)
    Z_padded = data_batch['Z'].to(device)
    cell_batch = data_batch['cell'].to(device)
    N_atoms_batch = data_batch['N_atoms'].to(device).int()

    acsf_values = {}
    all_g_vectors = []
    with torch.no_grad():
        for i in range(len(R_padded)):
            n_atoms = N_atoms_batch[i].item()
            if n_atoms == 0:
                continue
            
            R = R_padded[i, :n_atoms]
            Z = Z_padded[i, :n_atoms]
            cell = cell_batch[i]
            
            # 対称性関数を計算
            g_vectors = sym_calc.compute(R, Z, cell)
            all_g_vectors.append(g_vectors)

            # 各原子について、その元素に対して有効なACSFのみを辞書に追加
            for atom_idx in range(n_atoms):
                z_val = int(Z[atom_idx].item())
                species_symbols = sym_calc.z2element_map.get(z_val)
                species_idx = sym_calc.species_map.get(species_symbols)
                            
                if species_idx is None:
                    continue
                            
                # この元素種に対して有効なACSFのインデックス
                valid_acsf_indices = sym_calc.valid_acsf_indices_per_species.get(species_idx, [])
                            
                # 有効なACSFのみを辞書に追加
                for acsf_idx in valid_acsf_indices:
                    if acsf_idx not in acsf_values:
                        acsf_values[acsf_idx] = []
                    acsf_values[acsf_idx].append(g_vectors[atom_idx, acsf_idx].item())
            
    if not acsf_values:
        log("No valid ACSF values found to calculate SF range.", level="WARN")
        return
    
    if not all_g_vectors:
        log("No valid structures found to calculate SF range.", level="WARN")
        return
    
    # 最小値・最大値を計算
    # 無関係なACSF（辞書に格納されていない）は g_min/g_max に 0 のまま
    num_total_sf = sym_calc.g2_dim_total + sym_calc.num_species * sym_calc.g3_dim_total
    g_min_full = torch.zeros(num_total_sf, dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
    g_max_full = torch.zeros(num_total_sf, dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
    
    for acsf_idx, values_list in acsf_values.items():
        if len(values_list) > 0:
            g_min_full[acsf_idx] = torch.tensor(min(values_list), dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
            g_max_full[acsf_idx] = torch.tensor(max(values_list), dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)

    full_g_tensor = torch.cat(all_g_vectors, dim=0)
    log(f"  - Total atoms processed: {full_g_tensor.shape[0]}")
    log(f"  - SF vector dimension: {full_g_tensor.shape[1]}")

    """
    full_g_tensor = torch.cat(all_g_vectors, dim=0)
    
    # 最小値と最大値を計算
    g_min = torch.min(full_g_tensor, dim=0).values
    g_max = torch.max(full_g_tensor, dim=0).values
    return all_g_vectors, g_min, g_max
    """
    valid_indices_per_species = sym_calc.valid_acsf_indices_per_species
    species_map = sym_calc.species_map
    z2element_map = sym_calc.z2element_map

    all_g_vectors_filtered = []
    for i in range(len(all_g_vectors)):
        G = all_g_vectors[i]
        n_atoms = G.shape[0]
        Z = Z_padded[i, :n_atoms]
        G_norm = normalize_acsf(G, g_min_full, g_max_full)
        
        G_filtered = filter_irrelevant_acsfs(G_norm, Z, valid_indices_per_species, species_map, z2element_map)
        all_g_vectors_filtered.append(G_filtered)

    return all_g_vectors_filtered, g_min_full, g_max_full

def load_sf_range_and_calculate(
    dataloader: torch.utils.data.DataLoader, 
    sym_calc: SymmetryCalculator, 
    device: torch.device,
    sf_range_data: dict = None,
):
    try:
        data_batch = next(iter(dataloader))
    except StopIteration:
        log("Dataloader is empty. Cannot calculate SF range.", level="WARN")
        return    

    R_padded = data_batch['R'].to(device)
    Z_padded = data_batch['Z'].to(device)
    cell_batch = data_batch['cell'].to(device)
    N_atoms_batch = data_batch['N_atoms'].to(device).int()

    all_g_vectors = []
    with torch.no_grad():
        for i in range(len(R_padded)):
            n_atoms = N_atoms_batch[i].item()
            if n_atoms == 0:
                continue
            
            R = R_padded[i, :n_atoms]
            Z = Z_padded[i, :n_atoms]
            cell = cell_batch[i]
            
            # 対称性関数を計算
            g_vectors = sym_calc.compute(R, Z, cell)
            all_g_vectors.append(g_vectors)
    
    if not all_g_vectors:
        log("No valid structures found to calculate SF range.", level="WARN")
        return

    use_normalization = sf_range_data is not None
    if use_normalization:
        g_min = sf_range_data['G_min'].to(device=device, dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
        g_max = sf_range_data['G_max'].to(device=device, dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
        valid_indices_per_species = sym_calc.valid_acsf_indices_per_species
        species_map = sym_calc.species_map
        z2element_map = sym_calc.z2element_map

    all_g_vectors_filtered = []
    for i in range(len(all_g_vectors)):
        G = all_g_vectors[i]
        n_atoms = G.shape[0]
        Z = Z_padded[i, :n_atoms]
        G_norm = normalize_acsf(G, g_min, g_max)
        
        G_filtered = filter_irrelevant_acsfs(G_norm, Z, valid_indices_per_species, species_map, z2element_map)
        all_g_vectors_filtered.append(G_filtered)

    return all_g_vectors_filtered

def save_acsf_to_csv(sym_calc, all_g_vectors_dict, g_min, g_max, output_path: Path):
    """
    Save ACSF vectors to a CSV file with the following format:
    - Line 1: System name
    - Lines 2+: ACSF vectors for each atom (one row per atom, one column per ACSF component)
    - Empty line before next system
    - Last 2 lines: Min and Max values for each ACSF component
    """
    import csv
    
    log(f"Saving ACSF vectors to {output_path}...")
    
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        for system_name, g_vectors in all_g_vectors_dict.items():
            # Write system name
            writer.writerow([system_name])

            writer.writerow(["ACSF"] + sym_calc.sf_index_map)
            
            # Convert to numpy if it's a tensor
            if isinstance(g_vectors, torch.Tensor):
                g_vectors = g_vectors.cpu().numpy()
            
            # Write ACSF vectors for each atom (n_atoms, n_ACSF)
            for i, atom_acsf in enumerate(g_vectors):
                atom_name = f"atom_{i}"
                writer.writerow([atom_name] + atom_acsf.tolist())
            
            # Empty line after system
            writer.writerow([])
        
        # Last 2 lines: min and max values
        g_min_np = g_min.cpu().numpy() if isinstance(g_min, torch.Tensor) else g_min
        g_max_np = g_max.cpu().numpy() if isinstance(g_max, torch.Tensor) else g_max
        
        writer.writerow(['g_min'] + g_min_np.tolist())
        writer.writerow(['g_max'] + g_max_np.tolist())
    
    log(f"ACSF vectors successfully saved to {output_path}")

def main():
    # --- コマンドライン引数の設定 ---
    parser = argparse.ArgumentParser(description="HDNNP Training Script")
    parser.add_argument('--R_CUT', type=float, help=f"Override R_CUT (default: {hdnnp_config.R_CUT})")
    parser.add_argument('-c', '--CHECKPOINT_DIR', type=Path, help="Set a custom checkpoint directory for outputs")
    parser.add_argument('-d', '--DATASET', type=str, help="dataset type, e.g., 'train', 'validation', 'test'")
    
    args = parser.parse_args()

    PROCESSED_DIR = Path("/home/takushima/HDNNP/data/Al13Fe4_111_test/fe5processed")
    CHECK_DIR = PROCESSED_DIR / args.DATASET
    SPLITS_JSON = PROCESSED_DIR / hdnnp_config.SPLITS_FILENAME

    # --- configの値を引数で上書き ---
    if args.R_CUT is not None:
        hdnnp_config.R_CUT = args.R_CUT
        log(f"[CONFIG OVERRIDE] Set R_CUT to {hdnnp_config.R_CUT}", "WARN")

    # --- 出力ディレクトリの決定 ---
    if args.CHECKPOINT_DIR:
        CHECKPOINT_DIR = args.CHECKPOINT_DIR
    else:
        # 引数指定がない場合、configのデフォルトのchkptディレクトリを使用
        CHECKPOINT_DIR = hdnnp_config.CHECKPOINT_DIR
    log(f"Results will be saved in: {CHECKPOINT_DIR.resolve()}")
    
    config_path = CHECKPOINT_DIR / "config_used.json"
    update_config_from_json(config_path)
    
    # ログディレクトリもCHECKPOINT_DIRを基準にする
    LOG_DIR = CHECKPOINT_DIR / "log"

    # --- 以下、元のmain関数の処理 ---
    if hdnnp_config.SET_RANDOM_SEED:
        set_random_seed(hdnnp_config.RANDOM_SEED_VALUE)

    if hdnnp_config.SET_RANDOM_SEED:
        set_random_seed(hdnnp_config.RANDOM_SEED_VALUE)

    if hdnnp_config.DEVICE == "auto":
        DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        DEVICE = torch.device(hdnnp_config.DEVICE)
    log(f"Using device: {DEVICE}")

    log("Loading symmetry calculator...")
    sym_calc = SymmetryCalculator()
    INPUT_DIM = sym_calc.total_sf_dim
    log(f"Symmetry calculator loaded. Input dim: {INPUT_DIM}")

    log("Loading training/validation splits...")
    if not SPLITS_JSON.exists():
        log(f"Error: splits.json not found at {SPLITS_JSON}", level="ERROR")
        sys.exit(1)
    with open(SPLITS_JSON, 'r', encoding='utf-8') as f:
        splits = json.load(f)

    if args.DATASET not in splits or not splits[args.DATASET]:
        log(f"Error: No {args.DATASET} data found in {SPLITS_JSON}", level="ERROR")
        sys.exit(1)
    n_data = len(splits[args.DATASET])
    log(f"{args.DATASET.capitalize()} samples: {n_data}")

    log("Loading training data...")

    data_loader_full_no_shuffle = get_dataloader(
        splits_json=SPLITS_JSON,
        processed_dir=CHECK_DIR,
        split=args.DATASET,
        batch_size=n_data,
        shuffle=False,
        num_workers=hdnnp_config.DATALOADER_NUM_WORKERS,
        pin_memory=(DEVICE.type == 'cuda' and hdnnp_config.DATALOADER_PIN_MEMORY)
    )
    log("Training data loaded.")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    sf_range_path = CHECKPOINT_DIR / hdnnp_config.SF_RANGE_FILENAME
    if not sf_range_path.exists():
        all_g_vectors_list, g_min, g_max = calculate_and_save_sf_range(data_loader_full_no_shuffle, sym_calc, DEVICE)
    else:
        sf_range_data = torch.load(sf_range_path, weights_only=False)
        all_g_vectors_list = load_sf_range_and_calculate(data_loader_full_no_shuffle, sym_calc, DEVICE, sf_range_data)
        g_min = sf_range_data['G_min'].to(device=DEVICE, dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
        g_max = sf_range_data['G_max'].to(device=DEVICE, dtype=hdnnp_config.DEFAULT_TORCH_DTYPE)
    all_g_vectors_dict = {}
    for i in range(n_data):
        system_name = splits[args.DATASET][i]
        all_g_vectors_dict[system_name] = all_g_vectors_list[i]

    # --- ACSF vectors to CSV file ---
    csv_output_path = CHECKPOINT_DIR / "acsf_vectors.csv"
    save_acsf_to_csv(sym_calc, all_g_vectors_dict, g_min, g_max, csv_output_path)

if __name__ == '__main__':
    main()