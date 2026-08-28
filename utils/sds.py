"""
Spatial Distribution Score (SDS) for hypothesis selection.

Based on PointTruss (NeurIPS 2025):
    SDS(P, Q, R, t) = rho_inlier * sqrt(rho_coverage) * rho_error

This module provides SDS scoring functions to replace the naive
`argmax(inlier_num)` hypothesis selection in BUFFER-X's cross-scale consensus.

Key Features:
- v1: rho_inlier * rho_error - no coverage, for quick validation
- v2 (full): rho_inlier * sqrt(rho_coverage) * rho_error
- Top-K pre-filtering for performance optimization
- Supports per-point dynamic thresholds (tau_i) via normalized residuals

Author: BUFFER-X Team
"""

import torch
import numpy as np
from typing import Tuple, Optional, Dict


def compute_rho_inlier(inlier_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute inlier ratio: rho_inlier = |I| / |P|

    Args:
        inlier_mask: [H, N] boolean tensor, True = inlier
        eps: small constant to avoid division by zero

    Returns:
        rho_inlier: [H] tensor
    """
    num_inliers = inlier_mask.sum(dim=-1).float()  # [H]
    num_total = inlier_mask.shape[-1]
    return num_inliers / (num_total + eps)


def compute_rho_error(
    normalized_residuals: torch.Tensor,
    inlier_mask: torch.Tensor,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute alignment error term: rho_error = 1 - mean(u_i) for i in I
    where u_i = r_i / tau_i (normalized residual)

    Args:
        normalized_residuals: [H, N] tensor, u_{h,i} = r_{h,i} / tau_i
        inlier_mask: [H, N] boolean tensor
        eps: small constant

    Returns:
        rho_error: [H] tensor, clamped to [0, 1]
    """
    # Masked mean of normalized residuals
    masked_residuals = normalized_residuals * inlier_mask.float()  # [H, N]
    sum_residuals = masked_residuals.sum(dim=-1)  # [H]
    num_inliers = inlier_mask.sum(dim=-1).float()  # [H]

    # Avoid division by zero for hypotheses with no inliers
    mean_residual = sum_residuals / (num_inliers + eps)  # [H]

    rho_error = 1.0 - mean_residual
    return rho_error.clamp(0.0, 1.0)


def compute_rho_coverage_single(
    src_pts: torch.Tensor,
    inlier_mask: torch.Tensor,
    eps: float = 1e-6
) -> float:
    """
    Compute AABB coverage ratio for a single hypothesis.

    rho_coverage = prod_d(range_d(I)) / prod_d(range_d(P))

    Args:
        src_pts: [N, 3] source keypoints
        inlier_mask: [N] boolean tensor for this hypothesis
        eps: small constant

    Returns:
        rho_coverage: scalar, clamped to [0, 1]
    """
    inlier_idx = torch.where(inlier_mask)[0]

    if inlier_idx.numel() < 3:
        # PointTruss: |I| < 10 -> SDS = 0, but we use 3 as minimum for AABB
        return 0.0

    # Inlier points
    inlier_pts = src_pts[inlier_idx]  # [K, 3]

    # AABB range for inliers
    range_I = (inlier_pts.max(dim=0).values - inlier_pts.min(dim=0).values).clamp_min(eps)

    # AABB range for all points
    range_P = (src_pts.max(dim=0).values - src_pts.min(dim=0).values).clamp_min(eps)

    # Volume ratio
    vol_I = range_I.prod()
    vol_P = range_P.prod()

    rho_coverage = (vol_I / vol_P).clamp(0.0, 1.0)

    return rho_coverage.item()


def compute_rho_coverage_batch(
    src_pts: torch.Tensor,
    inlier_mask: torch.Tensor,
    top_k_indices: torch.Tensor,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute AABB coverage ratio for top-K hypotheses.

    Args:
        src_pts: [N, 3] source keypoints
        inlier_mask: [H, N] boolean tensor
        top_k_indices: [K] indices of top-K hypotheses
        eps: small constant

    Returns:
        rho_coverage: [K] tensor
    """
    K = top_k_indices.shape[0]
    device = src_pts.device

    # Pre-compute range_P (same for all hypotheses)
    range_P = (src_pts.max(dim=0).values - src_pts.min(dim=0).values).clamp_min(eps)
    vol_P = range_P.prod()

    rho_coverage = torch.zeros(K, device=device)

    for i, h_idx in enumerate(top_k_indices):
        mask = inlier_mask[h_idx]
        inlier_idx = torch.where(mask)[0]

        if inlier_idx.numel() < 3:
            rho_coverage[i] = 0.0
            continue

        inlier_pts = src_pts[inlier_idx]
        range_I = (inlier_pts.max(dim=0).values - inlier_pts.min(dim=0).values).clamp_min(eps)
        vol_I = range_I.prod()

        rho_coverage[i] = (vol_I / vol_P).clamp(0.0, 1.0)

    return rho_coverage


def compute_sds_v1(
    inlier_mask: torch.Tensor,
    normalized_residuals: torch.Tensor,
    min_inliers: int = 10,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute SDS v1 (without coverage): rho_inlier * rho_error

    This is a simplified version for quick validation.
    Without coverage, we simply use rho_inlier * rho_error.

    Args:
        inlier_mask: [H, N] boolean tensor
        normalized_residuals: [H, N] tensor, u = r / tau
        min_inliers: minimum inliers required (PointTruss uses 10)
        eps: small constant

    Returns:
        sds_scores: [H] tensor
    """
    rho_inlier = compute_rho_inlier(inlier_mask, eps)
    rho_error = compute_rho_error(normalized_residuals, inlier_mask, eps)

    # SDS v1 = rho_inlier * rho_error (no coverage term)
    sds = rho_inlier * rho_error

    # Zero out hypotheses with too few inliers
    num_inliers = inlier_mask.sum(dim=-1)
    sds[num_inliers < min_inliers] = 0.0

    return sds


def compute_sds_full(
    src_pts: torch.Tensor,
    inlier_mask: torch.Tensor,
    normalized_residuals: torch.Tensor,
    top_k: int = 256,
    min_inliers: int = 10,
    eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute full SDS with coverage: rho_inlier * sqrt(rho_coverage) * rho_error

    Formula from PointTruss (NeurIPS 2025):
        SDS = rho_inlier * sqrt(rho_coverage) * rho_error

    Uses Top-K pre-filtering for performance:
    1. Pre-filter by inlier count to get top-K candidates
    2. Compute full SDS only on top-K

    Args:
        src_pts: [N, 3] source keypoints
        inlier_mask: [H, N] boolean tensor
        normalized_residuals: [H, N] tensor
        top_k: number of top candidates to compute coverage for
        min_inliers: minimum inliers required
        eps: small constant

    Returns:
        sds_scores: [H] tensor (non-top-K hypotheses have SDS based on v1)
        top_k_indices: [K] indices of top-K hypotheses
    """
    H = inlier_mask.shape[0]
    device = inlier_mask.device

    # Step 1: Compute v1 scores for all hypotheses (cheap)
    rho_inlier = compute_rho_inlier(inlier_mask, eps)
    rho_error = compute_rho_error(normalized_residuals, inlier_mask, eps)

    # Pre-filter: use inlier count for top-K selection
    inlier_num = inlier_mask.sum(dim=-1)
    actual_k = min(top_k, H)
    _, top_k_indices = torch.topk(inlier_num, actual_k)

    # Step 2: Compute coverage only for top-K (expensive)
    rho_coverage_topk = compute_rho_coverage_batch(src_pts, inlier_mask, top_k_indices, eps)

    # Step 3: Compute full SDS for top-K
    # SDS = rho_inlier * sqrt(rho_coverage) * rho_error
    rho_inlier_topk = rho_inlier[top_k_indices]
    rho_error_topk = rho_error[top_k_indices]

    sds_topk = rho_inlier_topk * torch.sqrt(rho_coverage_topk + eps) * rho_error_topk

    # Zero out hypotheses with too few inliers
    inlier_num_topk = inlier_num[top_k_indices]
    sds_topk[inlier_num_topk < min_inliers] = 0.0

    # Create full SDS tensor (use v1 for non-top-K, full for top-K)
    sds_scores = rho_inlier * rho_error  # v1 as fallback
    sds_scores[inlier_num < min_inliers] = 0.0
    sds_scores[top_k_indices] = sds_topk  # Override with full SDS

    return sds_scores, top_k_indices


def select_best_hypothesis_sds(
    src_pts: torch.Tensor,
    diffs: torch.Tensor,
    thr: torch.Tensor,
    use_coverage: bool = True,
    top_k: int = 256,
    min_inliers: int = 10,
    eps: float = 1e-6
) -> Tuple[int, Dict]:
    """
    Select best hypothesis using SDS scoring.

    This is the main entry point to replace `argmax(inlier_num)`.

    Args:
        src_pts: [N, 3] source keypoints (ss_kpts after concatenation)
        diffs: [H, N] residual distances for each hypothesis
        thr: [N] per-point inlier threshold (dynamic tau)
        use_coverage: if True, use full SDS; if False, use v1 (no coverage)
        top_k: number of top candidates for coverage computation
        min_inliers: minimum inliers required
        eps: small constant

    Returns:
        best_idx: index of best hypothesis
        debug_info: dict with intermediate values for debugging/logging
    """
    # Compute normalized residuals: u = r / tau
    normalized_residuals = diffs / (thr[None, :] + eps)  # [H, N]

    # Compute inlier mask
    inlier_mask = normalized_residuals < 1.0  # [H, N]

    if use_coverage:
        sds_scores, top_k_indices = compute_sds_full(
            src_pts, inlier_mask, normalized_residuals,
            top_k=top_k, min_inliers=min_inliers, eps=eps
        )
    else:
        sds_scores = compute_sds_v1(
            inlier_mask, normalized_residuals,
            min_inliers=min_inliers, eps=eps
        )
        top_k_indices = None

    # Select best
    best_idx = torch.argmax(sds_scores).item()

    # Compute debug info
    inlier_num = inlier_mask.sum(dim=-1)
    best_inlier_mask = inlier_mask[best_idx]

    debug_info = {
        'best_idx': best_idx,
        'best_sds': sds_scores[best_idx].item(),
        'best_inlier_num': inlier_num[best_idx].item(),
        'best_rho_inlier': compute_rho_inlier(inlier_mask, eps)[best_idx].item(),
        'best_rho_error': compute_rho_error(normalized_residuals, inlier_mask, eps)[best_idx].item(),
        'total_hypotheses': diffs.shape[0],
        'use_coverage': use_coverage,
    }

    if use_coverage:
        # Compute coverage for best hypothesis
        rho_coverage = compute_rho_coverage_single(src_pts, best_inlier_mask, eps)
        debug_info['best_rho_coverage'] = rho_coverage

    # Compare with naive selection
    naive_best_idx = torch.argmax(inlier_num).item()
    debug_info['naive_best_idx'] = naive_best_idx
    debug_info['naive_best_inlier_num'] = inlier_num[naive_best_idx].item()
    debug_info['selection_changed'] = (best_idx != naive_best_idx)

    return best_idx, debug_info


# ============================================================================
# Ablation / Analysis Utilities
# ============================================================================

def analyze_hypothesis_distribution(
    src_pts: torch.Tensor,
    diffs: torch.Tensor,
    thr: torch.Tensor,
    gt_T: Optional[np.ndarray] = None,
    eps: float = 1e-6
) -> Dict:
    """
    Analyze the distribution of SDS components across all hypotheses.
    Useful for understanding why SDS selects differently from inlier_num.

    Args:
        src_pts: [N, 3] source keypoints
        diffs: [H, N] residual distances
        thr: [N] per-point threshold
        gt_T: optional [4, 4] ground truth transformation for oracle analysis
        eps: small constant

    Returns:
        analysis: dict with statistics
    """
    normalized_residuals = diffs / (thr[None, :] + eps)
    inlier_mask = normalized_residuals < 1.0

    rho_inlier = compute_rho_inlier(inlier_mask, eps)
    rho_error = compute_rho_error(normalized_residuals, inlier_mask, eps)
    inlier_num = inlier_mask.sum(dim=-1)

    # Compute SDS v1 for all
    sds_v1 = rho_inlier * rho_error
    sds_v1[inlier_num < 10] = 0.0

    analysis = {
        'num_hypotheses': diffs.shape[0],
        'num_keypoints': diffs.shape[1],
        'inlier_num': {
            'mean': inlier_num.float().mean().item(),
            'std': inlier_num.float().std().item(),
            'max': inlier_num.max().item(),
            'min': inlier_num.min().item(),
        },
        'rho_inlier': {
            'mean': rho_inlier.mean().item(),
            'std': rho_inlier.std().item(),
        },
        'rho_error': {
            'mean': rho_error.mean().item(),
            'std': rho_error.std().item(),
        },
        'sds_v1': {
            'mean': sds_v1.mean().item(),
            'std': sds_v1.std().item(),
            'max': sds_v1.max().item(),
        },
        'naive_best_idx': torch.argmax(inlier_num).item(),
        'sds_v1_best_idx': torch.argmax(sds_v1).item(),
    }

    return analysis
