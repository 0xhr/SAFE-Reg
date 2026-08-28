"""
Diagnostic utilities for analyzing BUFFER-X matching and pose estimation quality.
KISS principle: Simple, focused functions with clear inputs/outputs.

Thresholds are imported from config/thresholds.py for consistency.
"""
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d

# Import unified thresholds
from config.thresholds import DIAGNOSTIC_THRESHOLDS, DEFAULT_THRESHOLDS, get_thresholds_for_type


def compute_inlier_ratio(matches, src_pts, tgt_pts, T_gt, threshold=None):
    """
    Compute inlier ratio for a set of matches given ground truth transformation.

    Args:
        matches: (N, 2) array of match indices [src_idx, tgt_idx]
        src_pts: (M, 3) source point cloud
        tgt_pts: (K, 3) target point cloud
        T_gt: (4, 4) ground truth transformation matrix
        threshold: distance threshold for inlier (default: from config)

    Returns:
        inlier_ratio: float, ratio of inliers
        num_inliers: int, number of inliers
        inlier_mask: (N,) boolean array
    """
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS['oracle']
    if len(matches) == 0:
        return 0.0, 0, np.array([], dtype=bool)
    
    # Get matched points
    src_matched = src_pts[matches[:, 0]]
    tgt_matched = tgt_pts[matches[:, 1]]
    
    # Transform source points with GT
    src_matched_homo = np.hstack([src_matched, np.ones((len(src_matched), 1))])
    src_transformed = (T_gt @ src_matched_homo.T).T[:, :3]
    
    # Compute distances
    distances = np.linalg.norm(src_transformed - tgt_matched, axis=1)
    inlier_mask = distances < threshold
    
    num_inliers = inlier_mask.sum()
    inlier_ratio = num_inliers / len(matches) if len(matches) > 0 else 0.0
    
    return inlier_ratio, num_inliers, inlier_mask


def extract_oracle_inliers(matches, src_pts, tgt_pts, T_gt, threshold=None):
    """
    Extract oracle inliers from matches using ground truth.

    Args:
        matches: (N, 2) array of match indices
        src_pts: (M, 3) source points
        tgt_pts: (K, 3) target points
        T_gt: (4, 4) ground truth transformation
        threshold: inlier distance threshold (default: from config)

    Returns:
        oracle_matches: (K, 2) oracle inlier matches
        oracle_inlier_mask: (N,) boolean mask
    """
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS['oracle']
    _, _, inlier_mask = compute_inlier_ratio(matches, src_pts, tgt_pts, T_gt, threshold)
    oracle_matches = matches[inlier_mask]
    return oracle_matches, inlier_mask


def compute_degeneracy_score(points):
    """
    Compute geometric degeneracy score from point distribution.

    Args:
        points: (N, 3) point coordinates

    Returns:
        dict with:
            - eigenvalues: (3,) sorted eigenvalues [lambda1 >= lambda2 >= lambda3]
            - planarity: lambda3/lambda2 (small = planar degeneracy)
            - linearity: lambda2/lambda1 (small = linear degeneracy)
            - is_degenerate: bool (True if highly degenerate)
    """
    if len(points) < 3:
        return {
            'eigenvalues': np.array([0., 0., 0.]),
            'planarity': 0.0,
            'linearity': 0.0,
            'is_degenerate': True
        }

    # Compute covariance
    centered = points - points.mean(axis=0)
    cov = centered.T @ centered / len(points)

    # Eigenvalue decomposition
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order

    # Avoid division by zero
    eps = 1e-10
    planarity = eigenvalues[2] / (eigenvalues[1] + eps)
    linearity = eigenvalues[1] / (eigenvalues[0] + eps)

    # Degeneracy thresholds from unified config
    planarity_thresh = DIAGNOSTIC_THRESHOLDS.degeneracy.planarity_basic
    linearity_thresh = DIAGNOSTIC_THRESHOLDS.degeneracy.linearity_basic
    is_degenerate = (planarity < planarity_thresh) or (linearity < linearity_thresh)

    return {
        'eigenvalues': eigenvalues,
        'planarity': planarity,
        'linearity': linearity,
        'is_degenerate': is_degenerate
    }


def compute_match_coverage(matches, src_pts, spatial_bins=10):
    """
    Compute spatial coverage of matches in source point cloud.
    
    Args:
        matches: (N, 2) match indices
        src_pts: (M, 3) source points
        spatial_bins: number of bins per dimension for voxelization
    
    Returns:
        coverage_ratio: float, ratio of occupied voxels
        occupied_voxels: int, number of occupied voxels
        total_voxels: int, total number of voxels
    """
    if len(matches) == 0:
        return 0.0, 0, spatial_bins**3
    
    matched_src = src_pts[matches[:, 0]]
    
    # Normalize to [0, spatial_bins)
    mins = matched_src.min(axis=0)
    maxs = matched_src.max(axis=0)
    ranges = maxs - mins + 1e-6
    
    normalized = (matched_src - mins) / ranges * (spatial_bins - 1)
    voxel_indices = normalized.astype(int)
    
    # Count unique voxels
    unique_voxels = np.unique(voxel_indices, axis=0)
    occupied_voxels = len(unique_voxels)
    total_voxels = spatial_bins ** 3
    coverage_ratio = occupied_voxels / total_voxels
    
    return coverage_ratio, occupied_voxels, total_voxels


def test_pose_solver_with_oracle(src_pts, tgt_pts, oracle_matches, pose_solver_func):
    """
    Test pose solver with oracle inliers.
    
    Args:
        src_pts: (N, 3) source points
        tgt_pts: (M, 3) target points
        oracle_matches: (K, 2) oracle inlier matches
        pose_solver_func: function that takes (src_matched, tgt_matched) and returns (4, 4) T
    
    Returns:
        T_estimated: (4, 4) estimated transformation
        success: bool, whether solver succeeded
    """
    try:
        if len(oracle_matches) < 3:
            return np.eye(4), False
        
        src_matched = src_pts[oracle_matches[:, 0]]
        tgt_matched = tgt_pts[oracle_matches[:, 1]]
        
        T_estimated = pose_solver_func(src_matched, tgt_matched)
        success = True
    except Exception as e:
        T_estimated = np.eye(4)
        success = False
    
    return T_estimated, success


def compute_match_statistics(raw_matches, filt_matches, src_pts, tgt_pts, T_gt, threshold=None):
    """
    Compute comprehensive matching statistics.

    Args:
        raw_matches: (N, 2) raw matches before filtering
        filt_matches: (M, 2) filtered matches
        src_pts: (P, 3) source points
        tgt_pts: (Q, 3) target points
        T_gt: (4, 4) ground truth transformation
        threshold: inlier threshold (default: from config)

    Returns:
        dict with comprehensive statistics
    """
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS['oracle']

    stats = {}
    
    # Raw match statistics
    stats['num_raw'] = len(raw_matches)
    stats['inlier_ratio_raw'], stats['num_inliers_raw'], _ = compute_inlier_ratio(
        raw_matches, src_pts, tgt_pts, T_gt, threshold
    )
    
    # Filtered match statistics
    stats['num_filt'] = len(filt_matches)
    stats['inlier_ratio_filt'], stats['num_inliers_filt'], _ = compute_inlier_ratio(
        filt_matches, src_pts, tgt_pts, T_gt, threshold
    )
    
    # Filtering effect
    stats['filter_rate'] = 1.0 - (stats['num_filt'] / max(stats['num_raw'], 1))
    stats['precision_gain'] = stats['inlier_ratio_filt'] - stats['inlier_ratio_raw']
    
    # Oracle inliers
    oracle_matches, _ = extract_oracle_inliers(raw_matches, src_pts, tgt_pts, T_gt, threshold)
    stats['num_oracle'] = len(oracle_matches)
    stats['oracle_recall'] = stats['num_inliers_filt'] / max(stats['num_oracle'], 1)
    
    # Degeneracy check (using filtered matches)
    if len(filt_matches) > 0:
        filt_src_pts = src_pts[filt_matches[:, 0]]
        degeneracy = compute_degeneracy_score(filt_src_pts)
        stats['degeneracy'] = degeneracy
    else:
        stats['degeneracy'] = compute_degeneracy_score(np.array([]))
    
    # Coverage
    stats['coverage_raw'], _, _ = compute_match_coverage(raw_matches, src_pts)
    stats['coverage_filt'], _, _ = compute_match_coverage(filt_matches, src_pts)
    
    return stats


def save_diagnostic_data(filename, sample_id, src_pts, tgt_pts, T_gt, T_est,
                         raw_matches=None, filt_matches=None, 
                         src_desc=None, tgt_desc=None, **kwargs):
    """
    Save diagnostic data to .npz file.
    
    Args:
        filename: output .npz filepath
        sample_id: sample identifier
        src_pts: (N, 3) source points
        tgt_pts: (M, 3) target points
        T_gt: (4, 4) ground truth transform
        T_est: (4, 4) estimated transform
        raw_matches: (K, 2) raw matches (optional)
        filt_matches: (L, 2) filtered matches (optional)
        src_desc: (N, D) source descriptors (optional)
        tgt_desc: (M, D) target descriptors (optional)
        **kwargs: additional data to save
    """
    data = {
        'sample_id': sample_id,
        'src_pts': src_pts,
        'tgt_pts': tgt_pts,
        'T_gt': T_gt,
        'T_est': T_est
    }
    
    if raw_matches is not None:
        data['raw_matches'] = raw_matches
    if filt_matches is not None:
        data['filt_matches'] = filt_matches
    if src_desc is not None:
        data['src_desc'] = src_desc
    if tgt_desc is not None:
        data['tgt_desc'] = tgt_desc
    
    # Add any additional data
    data.update(kwargs)
    
    np.savez_compressed(filename, **data)


def load_diagnostic_data(filename):
    """
    Load diagnostic data from .npz file.
    
    Args:
        filename: .npz filepath
    
    Returns:
        dict with all saved data
    """
    data = np.load(filename, allow_pickle=True)
    return dict(data)


# ==================== A/B/C Control Testing Framework ====================

def run_solver_proxy(src_kpts, tgt_kpts, matches, max_correspondence_distance=None,
                     ransac_n=None, max_iteration=None, confidence=None):
    """
    Generic solver proxy: given a set of matches, try to solve for Pose.
    Used for fair comparison between Raw/Filtered/Oracle data.

    Uses standard Open3D RANSAC as baseline solver (Proxy Solver),
    separating from BUFFER-X's own complex selection strategy to purely test data quality.

    Args:
        src_kpts: (N, 3) source keypoints
        tgt_kpts: (M, 3) target keypoints
        matches: (K, 2) match indices [src_idx, tgt_idx]
        max_correspondence_distance: RANSAC distance threshold (default: from config)
        ransac_n: minimum number of points (default: from config)
        max_iteration: RANSAC max iterations (default: from config)
        confidence: RANSAC confidence level (default: from config)

    Returns:
        T_estimated: (4, 4) transformation matrix
        success: bool, whether solver converged successfully
        fitness: float, inlier ratio from RANSAC
    """
    # Use unified thresholds from config
    if max_correspondence_distance is None:
        max_correspondence_distance = DEFAULT_THRESHOLDS['max_corr_dist']
    if ransac_n is None:
        ransac_n = DIAGNOSTIC_THRESHOLDS.solver.ransac_n
    if max_iteration is None:
        max_iteration = DIAGNOSTIC_THRESHOLDS.solver.max_iteration
    if confidence is None:
        confidence = DIAGNOSTIC_THRESHOLDS.solver.confidence

    if len(matches) < 3:
        return np.eye(4), False, 0.0

    # Extract matched points
    src_pts = src_kpts[matches[:, 0]]
    tgt_pts = tgt_kpts[matches[:, 1]]

    # Convert to Open3D point clouds
    pcd_src = o3d.geometry.PointCloud()
    pcd_src.points = o3d.utility.Vector3dVector(src_pts)
    pcd_tgt = o3d.geometry.PointCloud()
    pcd_tgt.points = o3d.utility.Vector3dVector(tgt_pts)

    # Create correspondence indices (identity mapping since we already matched)
    corr = o3d.utility.Vector2iVector(
        np.column_stack([np.arange(len(matches)), np.arange(len(matches))]).astype(np.int32)
    )

    # Run RANSAC
    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        pcd_src, pcd_tgt, corr,
        max_correspondence_distance=max_correspondence_distance,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=ransac_n,
        checkers=[],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(max_iteration, confidence)
    )
    
    success = result.fitness > DIAGNOSTIC_THRESHOLDS.solver.fitness_success
    return result.transformation, success, result.fitness


def check_degeneracy(points, indoor_mode=True):
    """
    Compute point cloud covariance eigenvalues to detect linear or planar degeneracy.
    Enhanced version with eigenvalue-based geometry analysis.

    Args:
        points: (N, 3) point coordinates
        indoor_mode: bool, use stricter thresholds for indoor scenes

    Returns:
        dict with:
            - is_degenerate: bool
            - type: str, degeneracy type description
            - eigenvalues: [l1, l2, l3] in descending order
            - linearity: (l1 - l2) / l1, close to 1 means linear
            - planarity: (l2 - l3) / l1, close to 1 means planar
            - sphericity: l3 / l1, close to 1 means spherical (good distribution)
    """
    if len(points) < 3:
        return {
            'is_degenerate': True,
            'type': 'Not enough points',
            'eigenvalues': [0.0, 0.0, 0.0],
            'linearity': 0.0,
            'planarity': 0.0,
            'sphericity': 0.0
        }

    # De-mean
    centered = points - np.mean(points, axis=0)

    # Covariance matrix
    cov = np.dot(centered.T, centered) / (len(points) - 1)

    # Eigenvalue decomposition
    eigenvalues, _ = np.linalg.eigh(cov)

    # Sort descending: l1 >= l2 >= l3
    l3, l2, l1 = sorted(eigenvalues, reverse=False)

    # Prevent division by zero
    l1 = max(l1, 1e-9)
    l2 = max(l2, 1e-9)

    # Geometry descriptors
    linearity = (l1 - l2) / l1   # ~1: line-like
    planarity = (l2 - l3) / l1   # ~1: plane-like
    sphericity = l3 / l1         # ~1: sphere-like (good)

    # Adaptive thresholds from unified config
    if indoor_mode:
        linear_thresh = DIAGNOSTIC_THRESHOLDS.degeneracy.linearity_indoor
        planar_thresh = DIAGNOSTIC_THRESHOLDS.degeneracy.planarity_indoor
    else:
        linear_thresh = DIAGNOSTIC_THRESHOLDS.degeneracy.linearity_outdoor
        planar_thresh = DIAGNOSTIC_THRESHOLDS.degeneracy.planarity_outdoor
    
    # Degeneracy classification
    is_degenerate = False
    deg_type = "None (Well-conditioned)"
    
    if linearity > linear_thresh:
        is_degenerate = True
        deg_type = "Linear (Corridor/Tunnel/Street)"
    elif planarity > planar_thresh:
        is_degenerate = True
        deg_type = "Planar (Wall/Floor/Ground)"
    
    return {
        'is_degenerate': is_degenerate,
        'type': deg_type,
        'eigenvalues': [l1, l2, l3],
        'linearity': linearity,
        'planarity': planarity,
        'sphericity': sphericity
    }
