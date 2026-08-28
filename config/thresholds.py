"""
Unified threshold configuration for BUFFER-X.

This module centralizes all thresholds used across the codebase to ensure consistency
between training, testing, and diagnostic analysis.

Threshold Categories:
1. Evaluation Thresholds: RTE/RRE thresholds for success/failure determination
2. Oracle Thresholds: Distance thresholds for computing oracle inliers
3. Solver Thresholds: RANSAC and pose solver parameters
4. Diagnostic Thresholds: Degeneracy detection and attribution analysis
"""

from easydict import EasyDict as edict


# =============================================================================
# BASE THRESHOLD CONFIGURATIONS
# =============================================================================
# Define base configurations for indoor/outdoor to reduce redundancy.
# Dataset-specific configs can copy and override these as needed.

BASE_INDOOR_THRESHOLDS = {
    'type': 'indoor',
    # Evaluation thresholds (for test.py success/failure)
    # RTE < 0.3m is the standard 3DMatch Registration Recall criterion
    'rte': 0.3,           # meters - Relative Translation Error threshold (benchmark standard)
    'rre': 15.0,          # degrees - Relative Rotation Error threshold
    # Oracle thresholds (for diagnostic analysis)
    'oracle': 0.1,        # meters - distance threshold for oracle inlier computation
    # Solver thresholds
    # RANSAC threshold = 1x voxel size (5cm for indoor 3DMatch)
    # Note: oracle (0.1m) > max_corr_dist (0.05m) means some oracle inliers
    # may be rejected by RANSAC. This is intentional to maintain benchmark precision.
    'max_corr_dist': 0.05, # meters - RANSAC correspondence distance (1x voxel size)
    'rte_success': 0.3,   # meters - RTE threshold for A/B/C test success
}

BASE_OUTDOOR_THRESHOLDS = {
    'type': 'outdoor',
    'rte': 2.0,           # meters - same as outdoor_config.py
    'rre': 5.0,           # degrees
    # Oracle thresholds (for diagnostic analysis)
    'oracle': 0.6,        # meters - larger for outdoor LiDAR
    # Solver thresholds
    # RANSAC threshold = 1x voxel size (30cm for outdoor KITTI)
    # Note: oracle (0.6m) > max_corr_dist (0.3m) means some oracle inliers
    # may be rejected by RANSAC. This is intentional to maintain benchmark precision.
    'max_corr_dist': 0.3, # meters - RANSAC correspondence distance (1x voxel size)
    'rte_success': 2.0,   # meters - relaxed for outdoor
}

# =============================================================================
# DATASET-SPECIFIC THRESHOLDS
# =============================================================================
# Each dataset has its own set of thresholds based on its characteristics.
# These are the canonical values that should be used consistently across
# test.py, analyze_diagnostics.py, and utils/diagnostic.py.

DATASET_THRESHOLDS = {
    # =========================================================================
    # INDOOR DATASETS
    # =========================================================================
    '3DMatch': BASE_INDOOR_THRESHOLDS.copy(),
    '3DLoMatch': BASE_INDOOR_THRESHOLDS.copy(),
    'ScanNet': BASE_INDOOR_THRESHOLDS.copy(),
    'Scannetpp_iphone': BASE_INDOOR_THRESHOLDS.copy(),
    'Scannetpp_faro': BASE_INDOOR_THRESHOLDS.copy(),

    # =========================================================================
    # OUTDOOR DATASETS
    # =========================================================================
    'KITTI': BASE_OUTDOOR_THRESHOLDS.copy(),
    'MIT': BASE_OUTDOOR_THRESHOLDS.copy(),
    'Oxford': BASE_OUTDOOR_THRESHOLDS.copy(),
    'TIERS': BASE_OUTDOOR_THRESHOLDS.copy(),
    'WOD': BASE_OUTDOOR_THRESHOLDS.copy(),
    'KAIST': BASE_OUTDOOR_THRESHOLDS.copy(),
    'ETH': BASE_OUTDOOR_THRESHOLDS.copy(),
}

# Default thresholds (fallback for unknown datasets)
DEFAULT_THRESHOLDS = BASE_INDOOR_THRESHOLDS.copy()


# =============================================================================
# DIAGNOSTIC THRESHOLDS
# =============================================================================
# Thresholds used in utils/diagnostic.py and analyze_diagnostics.py

DIAGNOSTIC_THRESHOLDS = edict({
    # -------------------------------------------------------------------------
    # Degeneracy Detection (compute_degeneracy_score, check_degeneracy)
    # -------------------------------------------------------------------------
    'degeneracy': edict({
        # Basic degeneracy detection (compute_degeneracy_score)
        # These use ratio-based metrics: planarity = λ3/λ2, linearity = λ2/λ1
        # Lower values indicate MORE degeneracy (e.g., λ3/λ2 → 0 means planar)
        # Previous threshold of 0.05 was too strict for outdoor scenes where
        # point clouds naturally have some planar structure (ground plane)
        # Reduced to 0.01 to only flag severe degeneracy cases
        'planarity_basic': 0.01,      # λ3/λ2 threshold for planar degeneracy (was 0.05)
        'linearity_basic': 0.01,      # λ2/λ1 threshold for linear degeneracy (was 0.05)

        # Enhanced degeneracy detection (check_degeneracy)
        # These use normalized metrics: linearity = (λ1-λ2)/λ1, planarity = (λ2-λ3)/λ1
        # Higher values indicate MORE degeneracy (opposite of basic!)
        # Only used for failure case attribution analysis
        'linearity_indoor': 0.9,      # (λ1-λ2)/λ1 threshold for indoor (was 0.8)
        'linearity_outdoor': 0.95,    # (λ1-λ2)/λ1 threshold for outdoor (was 0.85)
        'planarity_indoor': 0.9,      # (λ2-λ3)/λ1 threshold for indoor (was 0.8)
        'planarity_outdoor': 0.95,    # (λ2-λ3)/λ1 threshold for outdoor (was 0.85)
    }),

    # -------------------------------------------------------------------------
    # Solver Proxy (run_solver_proxy)
    # -------------------------------------------------------------------------
    'solver': edict({
        'ransac_n': 3,                # minimum points for RANSAC
        'max_iteration': 4000000,     # RANSAC max iterations
        'confidence': 0.999,          # RANSAC confidence level
        'fitness_success': 0.1,       # minimum fitness ratio for success
    }),

    # -------------------------------------------------------------------------
    # Attribution Analysis (analyze_abc_test, generate_report)
    # -------------------------------------------------------------------------
    'attribution': edict({
        'oracle_retention_low': 0.5,  # threshold for "HIGH LOSS" warning
        'oracle_count_low': 20,       # threshold for "frontend problem" (failure)
                                      # Increased from 5 - with only 5 true inliers,
                                      # RANSAC success is nearly impossible in practice
        'oracle_count_warning': 50,   # threshold for "LOW RAW" warning
                                      # Increased from 10 - if oracle inliers < 50,
                                      # it indicates feature extraction or overlap issues
        'filtered_recall_low': 0.2,   # threshold for "Dropped Inliers" diagnosis
    }),
})


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_dataset_thresholds(dataset_name: str) -> dict:
    """
    Get thresholds for a specific dataset.

    Args:
        dataset_name: Name of the dataset (e.g., '3DMatch', 'KITTI', 'MIT')

    Returns:
        dict with threshold configuration
    """
    # Direct match
    if dataset_name in DATASET_THRESHOLDS:
        return DATASET_THRESHOLDS[dataset_name].copy()

    # Case-insensitive match
    for name, thresholds in DATASET_THRESHOLDS.items():
        if name.lower() == dataset_name.lower():
            return thresholds.copy()

    # Return default
    return DEFAULT_THRESHOLDS.copy()


def detect_dataset_from_path(path: str) -> dict:
    """
    Auto-detect dataset type from directory/file path.

    Args:
        path: Path string that may contain dataset name

    Returns:
        dict with threshold configuration
    """
    # Fix: Check the full path, not just the basename
    # This ensures nested paths like "/data/3DMatch/kitchen" are correctly detected
    path_lower = path.replace('\\', '/').lower()

    # Priority check: longer names first to avoid partial matches
    # (e.g., distinguish "Scannetpp" from "ScanNet", "3DLoMatch" from "3DMatch")
    sorted_keys = sorted(DATASET_THRESHOLDS.keys(), key=len, reverse=True)

    for dataset_name in sorted_keys:
        if dataset_name.lower() in path_lower:
            return get_dataset_thresholds(dataset_name)

    return DEFAULT_THRESHOLDS.copy()


def get_thresholds_for_type(dataset_type: str) -> dict:
    """
    Get default thresholds for a dataset type (indoor/outdoor).

    Args:
        dataset_type: 'indoor' or 'outdoor'

    Returns:
        dict with threshold configuration
    """
    if dataset_type == 'outdoor':
        return BASE_OUTDOOR_THRESHOLDS.copy()
    else:
        return BASE_INDOOR_THRESHOLDS.copy()


def print_threshold_info(thresholds: dict, dataset_name: str = None):
    """
    Print threshold configuration in a formatted way.

    Args:
        thresholds: dict with threshold values
        dataset_name: optional dataset name for display
    """
    dataset_type = thresholds.get('type', 'unknown').upper()

    if dataset_name:
        print(f"Dataset: {dataset_name} ({dataset_type})")
    else:
        print(f"Dataset type: {dataset_type}")

    print(f"  Evaluation thresholds:")
    print(f"    RTE threshold: {thresholds['rte']}m")
    print(f"    RRE threshold: {thresholds['rre']}deg")
    print(f"  Oracle threshold: {thresholds['oracle']}m")
    print(f"  Solver thresholds:")
    print(f"    Max correspondence dist: {thresholds['max_corr_dist']}m")
    print(f"    RTE success threshold: {thresholds['rte_success']}m")
