"""
Test script with diagnostic data export capability.
This is a MINIMAL modification to test.py for diagnostic purposes.
"""
import torch
import numpy as np
import os
from utils.diagnostic import save_diagnostic_data


def extract_buffer_x_intermediate_results(model, data_source, cfg, use_diagnostics=False):
    """
    Extract intermediate results from BUFFER-X model for diagnostic analysis.
    
    This function hooks into the model's forward pass to capture:
    - Raw matches (before filtering)
    - Filtered matches (after hierarchical inlier search) [NEW in v3.0]
    - Hypotheses from multi-scale consensus [NEW in v3.0]
    - Keypoints at each scale
    - Descriptors
    
    Args:
        model: BUFFER-X model
        data_source: input data batch
        cfg: config object
        use_diagnostics: if True, calls model with return_diagnostics=True
    
    Returns:
        dict with intermediate results
    """
    src_fds_pcd = data_source["src_fds_pcd"]
    tgt_fds_pcd = data_source["tgt_fds_pcd"]
    
    # Ensure data is on GPU (pointnet2_ops requires CUDA)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not src_fds_pcd.is_cuda:
        src_fds_pcd = src_fds_pcd.to(device)
    if not tgt_fds_pcd.is_cuda:
        tgt_fds_pcd = tgt_fds_pcd.to(device)
    
    # Storage for intermediate results
    intermediate = {
        'src_pts': src_fds_pcd.squeeze(0).cpu().numpy() if src_fds_pcd.dim() == 3 else src_fds_pcd.cpu().numpy(),
        'tgt_pts': tgt_fds_pcd.squeeze(0).cpu().numpy() if tgt_fds_pcd.dim() == 3 else tgt_fds_pcd.cpu().numpy(),
        'scales': []
    }
    
    # We need to re-run parts of the model's forward pass
    # This is a simplified extraction - in practice you'd modify BUFFERX.forward()
    # to return intermediate results
    
    with torch.no_grad():
        import pointnet2_ops.pointnet2_utils as pnt2
        from models.BUFFERX import density_aware_radius_estimation
        
        num_radius_estimation_points = cfg.patch.num_points_radius_estimate
        search_radius_thresholds = cfg.patch.search_radius_thresholds
        num_fps = cfg.patch.num_fps
        num_scales = cfg.patch.num_scales
        
        # Radius estimation
        s_pts_flipped = src_fds_pcd[None].transpose(1, 2).contiguous()
        t_pts_flipped = tgt_fds_pcd[None].transpose(1, 2).contiguous()
        s_fps_idx = pnt2.furthest_point_sample(src_fds_pcd[None], num_radius_estimation_points)
        t_fps_idx = pnt2.furthest_point_sample(tgt_fds_pcd[None], num_radius_estimation_points)
        
        kpts1 = pnt2.gather_operation(s_pts_flipped, s_fps_idx).transpose(1, 2).contiguous()
        kpts2 = pnt2.gather_operation(t_pts_flipped, t_fps_idx).transpose(1, 2).contiguous()
        
        des_r_list = density_aware_radius_estimation(
            src_fds_pcd, kpts1, tgt_fds_pcd, kpts2, thresholds=search_radius_thresholds
        )
        
        # For each scale
        for scale_idx, des_r in enumerate(des_r_list):
            # FPS sampling
            s_fps_idx = pnt2.furthest_point_sample(src_fds_pcd[None], num_fps)
            t_fps_idx = pnt2.furthest_point_sample(tgt_fds_pcd[None], num_fps)
            
            src_kpts = pnt2.gather_operation(s_pts_flipped, s_fps_idx).transpose(1, 2).contiguous()
            tgt_kpts = pnt2.gather_operation(t_pts_flipped, t_fps_idx).transpose(1, 2).contiguous()
            
            # Extract features
            is_aligned = data_source["is_aligned_to_global_z"]
            src_feat = model.module.Desc(src_fds_pcd[None], src_kpts, des_r, is_aligned) if hasattr(model, 'module') else model.Desc(src_fds_pcd[None], src_kpts, des_r, is_aligned)
            tgt_feat = model.module.Desc(tgt_fds_pcd[None], tgt_kpts, des_r, is_aligned) if hasattr(model, 'module') else model.Desc(tgt_fds_pcd[None], tgt_kpts, des_r, is_aligned)
            
            # Mutual matching (raw matches)
            s_mids, t_mids = model.module.mutual_matching(src_feat["desc"], tgt_feat["desc"]) if hasattr(model, 'module') else model.mutual_matching(src_feat["desc"], tgt_feat["desc"])
            
            raw_matches = np.column_stack([s_mids, t_mids])
            
            scale_data = {
                'scale_idx': scale_idx,
                'radius': des_r,
                'src_kpts': src_kpts[0].cpu().numpy(),
                'tgt_kpts': tgt_kpts[0].cpu().numpy(),
                'src_desc': src_feat["desc"].cpu().numpy(),
                'tgt_desc': tgt_feat["desc"].cpu().numpy(),
                'raw_matches': raw_matches
            }
            
            intermediate['scales'].append(scale_data)
    
    return intermediate


def export_diagnostic_sample(sample_idx, data_source, trans_est, intermediate_results, 
                             output_dir, dataset_name, diagnostic_pack=None):
    """
    Export diagnostic data for a single sample.
    
    Args:
        sample_idx: sample index
        data_source: input data
        trans_est: estimated transformation (or diagnostic_pack dict)
        intermediate_results: dict from extract_buffer_x_intermediate_results (deprecated if diagnostic_pack used)
        output_dir: output directory
        dataset_name: dataset name
        diagnostic_pack: dict returned by model.forward(return_diagnostics=True) [NEW v3.0]
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Ground truth
    T_gt = data_source["relt_pose"].numpy()
    
    # Sample ID
    src_id = data_source.get("src_id", f"sample_{sample_idx}_src")
    tgt_id = data_source.get("tgt_id", f"sample_{sample_idx}_tgt")
    sample_id = f"{dataset_name}_{sample_idx}"
    
    # Save data
    filename = os.path.join(output_dir, f"{sample_id}.npz")
    
    # === NEW: Use diagnostic_pack if available (v3.0) ===
    if diagnostic_pack is not None:
        # Extract from diagnostic pack
        src_fds_pcd = data_source["src_fds_pcd"]
        tgt_fds_pcd = data_source["tgt_fds_pcd"]
        
        src_pts = src_fds_pcd.squeeze(0).cpu().numpy() if src_fds_pcd.dim() == 3 else src_fds_pcd.cpu().numpy()
        tgt_pts = tgt_fds_pcd.squeeze(0).cpu().numpy() if tgt_fds_pcd.dim() == 3 else tgt_fds_pcd.cpu().numpy()
        
        save_data = {
            'sample_id': sample_id,
            'sample_idx': sample_idx,
            'src_id': src_id,
            'tgt_id': tgt_id,
            'src_pts': src_pts,
            'tgt_pts': tgt_pts,
            'T_gt': T_gt,
            'T_est': diagnostic_pack['trans_est'],
            'num_scales': 1,  # Single scale export from final consensus
            
            # NEW: Filtered matches and keypoints from consensus
            'src_kpts': diagnostic_pack['ss_kpts'],
            'tgt_kpts': diagnostic_pack['tt_kpts'],
            'raw_matches': np.column_stack([
                np.arange(len(diagnostic_pack['ss_kpts'])),
                np.arange(len(diagnostic_pack['tt_kpts']))
            ]),  # Assume all keypoints are matched before filtering
            'filtered_matches': diagnostic_pack['filtered_matches'],
            
            # NEW: Hypotheses data
            'hypotheses_R': diagnostic_pack['hypotheses']['R'],
            'hypotheses_t': diagnostic_pack['hypotheses']['t'],
            'hypotheses_inliers': diagnostic_pack['hypotheses']['inlier_counts'],
            'best_hypothesis_idx': diagnostic_pack['hypotheses']['best_hypothesis_idx']
        }
        
        # Prefix for scale 0 compatibility with analyzer
        save_data['scale0_src_kpts'] = diagnostic_pack['ss_kpts']
        save_data['scale0_tgt_kpts'] = diagnostic_pack['tt_kpts']
        save_data['scale0_raw_matches'] = save_data['raw_matches']
        save_data['scale0_filtered_matches'] = diagnostic_pack['filtered_matches']
        save_data['scale0_radius'] = 0.0  # Not available in consensus output
        
        np.savez_compressed(filename, **save_data)
        return
    
    # === LEGACY: Use intermediate_results (v1.0/v2.0) ===
    save_data = {
        'sample_id': sample_id,
        'sample_idx': sample_idx,
        'src_id': src_id,
        'tgt_id': tgt_id,
        'src_pts': intermediate_results['src_pts'],
        'tgt_pts': intermediate_results['tgt_pts'],
        'T_gt': T_gt,
        'T_est': trans_est,
        'num_scales': len(intermediate_results['scales'])
    }
    
    # Add per-scale data
    for scale_data in intermediate_results['scales']:
        scale_idx = scale_data['scale_idx']
        prefix = f'scale{scale_idx}_'
        save_data[prefix + 'radius'] = scale_data['radius']
        save_data[prefix + 'src_kpts'] = scale_data['src_kpts']
        save_data[prefix + 'tgt_kpts'] = scale_data['tgt_kpts']
        save_data[prefix + 'src_desc'] = scale_data['src_desc']
        save_data[prefix + 'tgt_desc'] = scale_data['tgt_desc']
        save_data[prefix + 'raw_matches'] = scale_data['raw_matches']
    
    np.savez_compressed(filename, **save_data)
    return filename
