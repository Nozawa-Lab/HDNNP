"""
hdnnp.acsf_processing

ACSF（対称性関数）の正規化とフィルタリング処理
"""

from typing import Dict, List
import torch
from torch import Tensor


def build_valid_acsf_indices(sym_calc) -> Dict[int, List[int]]:
    """
    SymmetryCalculatorから各元素種に対して有効なACSF列のインデックスを構築
    
    Args:
        sym_calc: SymmetryCalculator インスタンス
    
    Returns:
        valid_indices_per_species: Dict[central_species_idx, List[column_indices]]
        例：{0: [0, 1, 2, 10, 11, 12, ...], 1: [1, 3, 4, 20, 21, ...], ...}
    """
    valid_indices_per_species = {}
    
    g2_dim_total = sym_calc.g2_dim_total
    g3_dim_total = sym_calc.g3_dim_total
    num_species = sym_calc.num_species
    num_g2_base_params = sym_calc.num_g2_base_params
    num_g3_base_params = sym_calc.num_g3_base_params
    lookup = sym_calc.species_pair_lookup_matrix
    
    for central_species in range(num_species):
        indices = []
        
        # G2部分: 中心元素が関係する全てのペア
        for neighbor_species in range(num_species):
            # lookup_matrix を使ってチャネルを取得
            # 無向なのでmin/maxで統一
            pair_idx = min(central_species, neighbor_species)
            pair_idx_max = max(central_species, neighbor_species)
            # species_pair_lookup_matrix は (num_species, num_species) で
            # 下三角行列の形式で保持されている
            channel = lookup[pair_idx_max, pair_idx].item()
            if channel >= 0:  # 有効なチャネル
                for base_param_idx in range(num_g2_base_params):
                    col = int(channel) * num_g2_base_params + base_param_idx
                    indices.append(col)
        
        # G3部分: 中心元素が central_species の範囲全て
        g3_start = g2_dim_total + central_species * g3_dim_total
        g3_end = g3_start + g3_dim_total
        indices.extend(range(g3_start, g3_end))
        
        valid_indices_per_species[central_species] = indices
    
    return valid_indices_per_species


def normalize_acsf(G: Tensor, 
                   g_min: Tensor, 
                   g_max: Tensor,) -> Tensor:
    """
    ACSF値を規格化（[-1, 1]範囲）
    
    全ACSFに対して規格化を行う。無効なACSF（g_min=g_max=0）は
    ゼロ除算対策により実質0のまま保持され、後続の
    filter_irrelevant_acsfs() で除外される。
    
    Args:
        G: 規格化前のACSF (n_atoms, g2_dim_total + num_species * g3_dim_total)
        g_min: ACSFの最小値（有効なACSFのみ値を持つ）
        g_max: ACSFの最大値（有効なACSFのみ値を持つ）
        valid_indices_per_species: 各元素種ごとの有効なACSF列インデックス
    
    Returns:
        G_norm: 規格化されたACSF (同じ形状)
    """
    device = G.device
    dtype = G.dtype
    
    # 全ACSFに対して規格化計算
    range_values = g_max - g_min
    # ゼロ除算対策（無効なACSFは g_min=g_max=0 なので分母が0になる）
    range_values = torch.clamp(range_values, min=1e-15)
    
    # 規格化: G_norm = 2 * (G - g_min) / (g_max - g_min) - 1
    g_min_device = g_min.to(device=device, dtype=dtype)
    range_device = range_values.to(device=device, dtype=dtype)
    G_norm = 2 * (G - g_min_device) / range_device - 1
    
    return G_norm


def filter_irrelevant_acsfs(G_norm: Tensor, 
                           Z: Tensor,
                           valid_indices_per_species: Dict[int, List[int]],
                           species_map: Dict[str, int],
                           z2element_map: Dict[int, str]) -> Tensor:
    """
    規格化されたACSFから無関係なACSFを除外
    
    Args:
        G_norm: 規格化されたACSF (n_atoms, g2_dim_total + num_species * g3_dim_total)
        Z: 原子番号 (n_atoms,)
        valid_indices_per_species: 各元素種ごとの有効なACSF列インデックス
        species_map: 元素記号→インデックス
        z2element_map: 原子番号→元素記号
    
    Returns:
        G_filtered: フィルタリング後のACSF (n_atoms, num_valid_acsfs_per_element)
    """
    device = G_norm.device
    dtype = G_norm.dtype
    n_atoms = G_norm.shape[0]
    
    # 各原子について、その元素種に対応する有効な列を抽出
    G_filtered_list = []
    
    for atom_idx in range(n_atoms):
        z_val = int(Z[atom_idx].item())
        element_symbol = z2element_map.get(z_val)
        
        if element_symbol is None:
            raise ValueError(f"Atomic number {z_val} not found in z2element_map.")
        
        species_idx = species_map.get(element_symbol)
        
        if species_idx is None:
            raise ValueError(
                f"Element symbol '{element_symbol}' (from Z={z_val}) not in species_map."
            )
        
        # この元素種に対して有効なACSF列を取得
        valid_cols = valid_indices_per_species[species_idx]
        valid_cols_tensor = torch.tensor(valid_cols, dtype=torch.long, device=device)
        
        # 該当原子のACSFを抽出
        G_atom_filtered = G_norm[atom_idx, valid_cols_tensor]
        G_filtered_list.append(G_atom_filtered)
    
    # 全原子をスタック
    G_filtered = torch.stack(G_filtered_list, dim=0)
    
    return G_filtered
