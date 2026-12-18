"""Use the original CUDA kernels on GPU and bounded-memory PyTorch ops on CPU."""

import torch


def furthest_point_sample(xyz, count):
    if xyz.is_cuda:
        from pointnet2_ops.pointnet2_utils import furthest_point_sample as fps

        return fps(xyz, count)
    batch, n, _ = xyz.shape
    indices = torch.zeros(batch, count, dtype=torch.long)
    nearest = xyz.new_full((batch, n), float("inf"))
    rows = torch.arange(batch)
    for i in range(count - 1):
        center = xyz[rows, indices[:, i]]
        nearest = torch.minimum(nearest, (xyz - center[:, None]).square().sum(-1))
        indices[:, i + 1] = nearest.argmax(-1)
    return indices


def gather_operation(features, indices):
    if features.is_cuda:
        from pointnet2_ops.pointnet2_utils import gather_operation as gather

        return gather(features, indices)
    return features.gather(2, indices[:, None].expand(-1, features.size(1), -1))


def grouping_operation(features, indices):
    if features.is_cuda:
        from pointnet2_ops.pointnet2_utils import grouping_operation as group

        return group(features, indices)
    grouped = gather_operation(features, indices.flatten(1))
    return grouped.reshape(*features.shape[:2], *indices.shape[1:])


def ball_query(radius, count, xyz, centers):
    if xyz.is_cuda:
        from pointnet2_ops.pointnet2_utils import ball_query as query

        return query(radius, count, xyz, centers)
    # PointNet++ takes the first hits in input order and pads with the first hit.
    batch, n, _ = xyz.shape
    result = torch.zeros(batch, centers.size(1), count, dtype=torch.long)
    step = max(1, 2_000_000 // (batch * n))
    for start in range(0, centers.size(1), step):
        out = result[:, start : start + step]
        dist = torch.cdist(
            centers[:, start : start + step], xyz, compute_mode="donot_use_mm_for_euclid_dist"
        )
        b, q, point = torch.where(dist < radius)
        rows = b * out.size(1) + q
        _, sizes = torch.unique_consecutive(rows, return_counts=True)
        offsets = torch.arange(len(point)) - (sizes.cumsum(0) - sizes).repeat_interleave(sizes)
        keep = offsets < count
        first = offsets == 0
        out[b[first], q[first]] = point[first, None]
        out[b[keep], q[keep], offsets[keep]] = point[keep]
    return result


def nearest_neighbor(ref, query):
    """Exact Euclidean 1-NN without a separate KNN-CUDA build."""
    step = max(1, 4_000_000 // (ref.shape[0] * ref.shape[1]))
    values, indices = [], []
    for chunk in query.split(step, dim=1):
        distance = torch.cdist(chunk, ref, compute_mode="donot_use_mm_for_euclid_dist")
        value, index = distance.min(dim=-1, keepdim=True)
        values.append(value)
        indices.append(index)
    return torch.cat(values, dim=1), torch.cat(indices, dim=1)
