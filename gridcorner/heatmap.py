"""Shared corner heatmap -> unlabelled peaks -> specification-constrained grid.

The discrete lattice search runs on detached CPU arrays. Direct heatmap/bin
supervision trains the CNN even when reconstruction fails; no GT or OpenCV
chessboard detector participates in reconstruction.
"""
from __future__ import annotations

from itertools import combinations
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def fit_projective(source, destination, weights=None):
    """Normalized float64 least squares, without normal-equation squaring."""
    source, destination = np.asarray(source, np.float64), np.asarray(destination, np.float64)
    if len(source) < 4 or not np.isfinite(destination).all():
        return None
    transforms, normalized = [], []
    for points in (source, destination):
        center = points.mean(0)
        scale = np.sqrt(2) / max(np.linalg.norm(points - center, axis=1).mean(), 1e-8)
        transform = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1.]])
        transforms.append(transform)
        normalized.append((points - center) * scale)
    u, v = normalized[0].T
    x, y = normalized[1].T
    one, zero = np.ones_like(u), np.zeros_like(u)
    a = np.stack((np.stack((u, v, one, zero, zero, zero, -x*u, -x*v), -1),
                  np.stack((zero, zero, zero, u, v, one, -y*u, -y*v), -1)), 1).reshape(-1, 8)
    b = normalized[1].reshape(-1)
    if weights is not None:
        weight = np.sqrt(np.maximum(weights, 1e-8)).repeat(2)
        a, b = a * weight[:, None], b * weight
    solution, _, rank, singular = np.linalg.lstsq(a, b, rcond=1e-9)
    if rank < 8 or singular[-1] < singular[0] * 1e-8:
        return None
    h = np.linalg.inv(transforms[1]) @ np.append(solution, 1).reshape(3, 3) @ transforms[0]
    if abs(h[2, 2]) < 1e-8:
        return None
    return h / h[2, 2]


def project(h, points):
    mapped = np.concatenate((points, np.ones((*points.shape[:-1], 1))), -1) @ np.swapaxes(h, -1, -2)
    z = mapped[..., 2:]
    return mapped[..., :2] / np.where(np.abs(z) > 1e-9, z, np.copysign(1e-9, z + 1e-20))


def valid_homographies(h, shape):
    h = np.asarray(h).reshape(-1, 3, 3)
    corners = np.array([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
    mapped = corners[None] @ h.transpose(0, 2, 1)
    z = mapped[..., 2]
    valid = np.isfinite(h).all((1, 2)) & (z.min(1) > .002 * np.maximum(np.abs(z).max(1), 1))
    quad = mapped[..., :2] / np.maximum(z[..., None], 1e-8)
    edges = np.roll(quad, -1, axis=1) - quad
    following = np.roll(edges, -1, axis=1)
    cross = edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]
    valid &= (cross.min(1) > .05) | (cross.max(1) < -.05)
    valid &= (quad >= np.array([-.2 * shape[1], -.2 * shape[0]])).all((1, 2))
    valid &= (quad <= np.array([1.2 * shape[1], 1.2 * shape[0]])).all((1, 2))
    return valid


def grid_coordinates(rows, cols):
    yy, xx = np.mgrid[:rows, :cols]
    return np.stack((xx.ravel() / (cols - 1), yy.ravel() / (rows - 1)), -1)


def local_spacing(h, uv, rows, cols):
    xy = project(h, uv)
    dx = project(h, uv + [1 / (cols - 1), 0]) - xy
    dy = project(h, uv + [0, 1 / (rows - 1)]) - xy
    return np.minimum(np.linalg.norm(dx, axis=-1), np.linalg.norm(dy, axis=-1)).clip(.75, 100)


def seed_cells(points, confidence, limit):
    if len(points) < 4:
        return []
    distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
    neighbors = distances.argsort(1)[:, 1:min(9, len(points))]
    seeds, seen = [], set()
    for i in range(min(80, len(points))):
        for j, k in combinations(neighbors[i], 2):
            a, b = points[j] - points[i], points[k] - points[i]
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            if min(la, lb) < .8 or max(la, lb) > 5 * min(la, lb):
                continue
            if abs(a @ b) > .94 * la * lb:
                continue
            prediction = points[j] + points[k] - points[i]
            error = np.linalg.norm(points - prediction, axis=-1)
            error[[i, j, k]] = np.inf
            fourth = int(error.argmin())
            deviation = error[fourth] / min(la, lb)
            key = tuple(sorted((i, int(j), int(k), fourth)))
            if deviation > .55 or key in seen:
                continue
            seen.add(key)
            cell = points[[i, j, k, fourth]]
            sine = math.sqrt(max(0, 1-float(a@b/(la*lb))**2))
            # Prefer primitive short edges over a diagonal/sheared lattice
            # basis that also closes a parallelogram but skips board nodes.
            score = confidence[list(key)].mean() * math.exp(-2 * deviation**2) * math.sqrt(sine)/(la+lb)
            seeds.append((score, cell))
    seeds.sort(key=lambda item: item[0], reverse=True)
    # Distribute proposal origins across the board, rather than using many
    # cells from the strongest small patch.
    chosen = []
    for _, cell in seeds:
        center = cell.mean(0)
        spacing = min(np.linalg.norm(cell[1]-cell[0]), np.linalg.norm(cell[2]-cell[0]))
        if all(np.linalg.norm(center-old.mean(0)) > .7 * spacing for old in chosen):
            chosen.append(cell)
        if len(chosen) == limit:
            break
    return chosen


def roi_agreement(h, rows, cols, boxes, scores):
    h = np.asarray(h).reshape(-1, 3, 3)
    border = np.array([[-1/(cols-1), -1/(rows-1)], [cols/(cols-1), -1/(rows-1)],
                       [-1/(cols-1), rows/(rows-1)], [cols/(cols-1), rows/(rows-1)]])
    outer = project(h, border[None])
    lo, hi = outer.min(1), outer.max(1)
    overlap = np.maximum(0, np.minimum(hi[:, None], boxes[None, :, 2:]) - np.maximum(lo[:, None], boxes[None, :, :2])).prod(-1)
    area = np.maximum(hi-lo, 0).prod(-1)
    box_area = np.maximum(boxes[:, 2:]-boxes[:, :2], 0).prod(-1)
    iou = overlap / np.maximum(area[:, None] + box_area[None] - overlap, 1e-8)
    return (iou * np.sqrt(np.maximum(scores, 0))[None]).max(1)


def assign_unique(h, uv, peaks, rows, cols):
    xy = project(h, uv)
    distance = np.linalg.norm(xy[:, None] - peaks[None], axis=-1)
    peak = distance.argmin(1)
    error = distance[np.arange(len(uv)), peak]
    tolerance = (.4 * local_spacing(h, uv, rows, cols)).clip(.8, 6)
    assignment = np.full(len(uv), -1, np.int64)
    used = set()
    for node in np.argsort(error / tolerance):
        j = int(peak[node])
        if error[node] <= tolerance[node] and j not in used:
            assignment[node] = j
            used.add(j)
    return assignment, error / tolerance


def reconstruct_grid(peaks, confidence, rows, cols, shape, boxes, box_scores,
                     seed_limit=24, iterations=3, minimum_support=.25, max_cell_stride=1):
    """Unlabelled peaks in feature pixels -> complete ordered projective grid.

    Local four-peak cells propose lattice bases. Enumerating their legal integer
    positions binds the known R x C extent. Distance-field scoring shortlists
    hypotheses, then exclusive peak assignment and multi-point fitting reject
    collapsed/duplicate-point explanations. Missing points do not need peaks.
    """
    uv = grid_coordinates(rows, cols)
    fallback_index = int(np.argmax(box_scores))
    box = boxes[fallback_index]
    extent = np.maximum(box[2:]-box[:2], 2)
    fallback = np.array([[extent[0]*(cols-1)/(cols+1), 0., box[0]+extent[0]/(cols+1)],
                         [0., extent[1]*(rows-1)/(rows+1), box[1]+extent[1]/(rows+1)], [0., 0., 1.]])
    failure = {'homography': fallback, 'fit_valid': False, 'support': 0., 'residual_cells': 0.,
               'assignment': np.full(rows*cols, -1, np.int64), 'num_peaks': len(peaks), 'score': -1.}
    if len(peaks) < 4:
        return failure
    candidates = []
    canonical_cell = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    for cell in seed_cells(peaks, confidence, seed_limit):
        for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
            local = fit_projective(canonical_cell, cell[order])
            if local is None:
                continue
            for sc in range(1, min(max_cell_stride, cols-1)+1):
                for sr in range(1, min(max_cell_stride, rows-1)+1):
                    offsets = np.array([(c/sc, r/sr) for r in range(rows-sr) for c in range(cols-sc)])
                    transform = np.broadcast_to(np.diag([(cols-1.)/sc, (rows-1.)/sr, 1.]), (len(offsets), 3, 3)).copy()
                    transform[:, :2, 2] = -offsets
                    proposed = local[None] @ transform
                    z = proposed[:, 2:3, 2:3]
                    proposed /= np.where(np.abs(z) > 1e-8, z, 1)
                    candidates.extend(proposed[valid_homographies(proposed, shape)])
    if not candidates:
        if max_cell_stride == 1:
            return reconstruct_grid(peaks, confidence, rows, cols, shape, boxes, box_scores,
                                    seed_limit, iterations, minimum_support, max_cell_stride=2)
        return failure
    candidates = np.asarray(candidates)
    # Distance field is O(HW); it avoids allocating hypotheses x nodes x peaks.
    mask = np.ones(shape, np.uint8)
    integer = np.rint(peaks).astype(int)
    mask[integer[:, 1].clip(0, shape[0]-1), integer[:, 0].clip(0, shape[1]-1)] = 0
    field = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    xy = project(candidates, uv[None])
    distance = cv2.remap(field, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1000)
    tolerance = (.3 * local_spacing(candidates, uv[None], rows, cols)).clip(.8, 6)
    score = np.exp(-.5 * (distance / tolerance)**2).mean(1)
    score += .08 * roi_agreement(candidates, rows, cols, boxes, box_scores)
    order = np.argsort(-score)[:min(16, len(score))]
    best, best_score = failure, -np.inf
    for index in order:
        h = candidates[index]
        for _ in range(iterations):
            assignment, residual = assign_unique(h, uv, peaks, rows, cols)
            valid = assignment >= 0
            if valid.sum() < 4:
                break
            weight = confidence[assignment[valid]] / (1 + residual[valid]**2)
            fitted = fit_projective(uv[valid], peaks[assignment[valid]], weight)
            if fitted is None or not valid_homographies(fitted, shape)[0]:
                break
            h = fitted
        assignment, residual = assign_unique(h, uv, peaks, rows, cols)
        valid = assignment >= 0
        if valid.sum() < max(4, math.ceil(rows*cols*minimum_support)):
            continue
        # Require observations spanning both lattice axes, not a single line.
        if min(np.ptp(uv[valid], axis=0)) < .2:
            continue
        coverage = valid.mean()
        explained = confidence[assignment[valid]].sum() / max(confidence.sum(), 1e-8)
        value = coverage + .2 * explained - .03 * residual[valid].mean()
        value += .08 * roi_agreement(h, rows, cols, boxes, box_scores)[0]
        if value > best_score:
            best_score = value
            best = {'homography': h, 'fit_valid': True, 'support': float(coverage),
                    'residual_cells': float(residual[valid].mean()*.4),
                    'assignment': assignment, 'num_peaks': len(peaks), 'score': float(value)}
    if max_cell_stride == 1 and best['support'] < .65:
        alternative = reconstruct_grid(peaks, confidence, rows, cols, shape, boxes, box_scores,
                                       seed_limit, iterations, minimum_support, max_cell_stride=2)
        if alternative['score'] > best['score']:
            return alternative
    if best['fit_valid']:
        grid = project(best['homography'], uv).reshape(rows, cols, 2)
        flip_row = grid[-1, :, 1].mean() < grid[0, :, 1].mean()
        flip_col = grid[:, -1, 0].mean() < grid[:, 0, 0].mean()
        flip = np.array([[-1. if flip_col else 1., 0., float(flip_col)],
                         [0., -1. if flip_row else 1., float(flip_row)], [0., 0., 1.]])
        best['homography'] = best['homography'] @ flip
        best['homography'] /= best['homography'][2, 2]
        assignment = best['assignment'].reshape(rows, cols)
        if flip_row:
            assignment = assignment[::-1]
        if flip_col:
            assignment = assignment[:, ::-1]
        best['assignment'] = assignment.flatten().copy()
    return best


@torch.no_grad()
def decode_heatmaps(logits, raw_offsets, specs, image_sizes, scale, boxes, box_scores,
                    threshold=.05, max_peaks=256, seeds=24, iterations=3, minimum_support=.25):
    probability = logits.float().sigmoid()
    maxima = F.max_pool2d(probability, 3, 1, 1)
    peak_map = probability * (probability == maxima)
    batch, _, height, width = logits.shape
    # True image extents: padded background is never a peak candidate.
    yy, xx = torch.meshgrid(torch.arange(height, device=logits.device), torch.arange(width, device=logits.device), indexing='ij')
    feature_xy = torch.stack((xx, yy), -1)
    native = (feature_xy * 4 + .5) / scale - .5
    inside = (native[None] < image_sizes[:, None, None, [1, 0]]).all(-1)
    peak_map *= inside[:, None]
    output = []
    offsets = .5 * raw_offsets.float().tanh()
    for i, (rows, cols) in enumerate(specs.tolist()):
        count = min(max_peaks, rows*cols*3, height*width)
        score, index = peak_map[i, 0].flatten().topk(count)
        keep = score >= max(threshold, float(score[0])*.2)
        score, index = score[keep], index[keep]
        points = torch.stack((index % width, index // width), -1).float()
        points += offsets[i].flatten(1).T[index]
        feature_boxes = ((boxes[i].reshape(-1, 2, 2) + .5)*scale - .5).reshape(-1, 4) / 4
        decoded = reconstruct_grid(points.cpu().numpy(), score.cpu().numpy(), rows, cols, (height, width),
                                   feature_boxes.cpu().numpy(), box_scores[i].cpu().numpy(), seeds, iterations, minimum_support)
        transform = np.array([[4/float(scale[0]), 0., .5/float(scale[0])-.5],
                              [0., 4/float(scale[1]), .5/float(scale[1])-.5], [0., 0., 1.]])
        decoded['homography'] = transform @ decoded['homography']
        output.append(decoded)
    device = logits.device
    return {
        'homography': torch.as_tensor(np.stack([r['homography'] for r in output]), device=device, dtype=torch.float32),
        'fit_valid': torch.tensor([r['fit_valid'] for r in output], device=device),
        'support': torch.tensor([r['support'] for r in output], device=device),
        'fit_residual_cells': torch.tensor([r['residual_cells'] for r in output], device=device),
        'num_peaks': torch.tensor([r['num_peaks'] for r in output], device=device),
    }


def heatmap_losses(outputs, batch):
    logits, raw_offset = outputs['corner_heatmap_logits'].float(), outputs['corner_heatmap_offsets'].float()
    scale = outputs['global_scale']
    height, width = logits.shape[-2:]
    points = ((batch['points'].float()+.5)*scale-.5)/4
    nearest = points.detach().round().long()
    support = batch.get('photometric_support', batch.get('visibility', batch['point_mask']))
    node_valid = batch['point_mask'] & (nearest >= 0).all(-1)
    node_valid &= (nearest[..., 0] < width) & (nearest[..., 1] < height)
    observed = node_valid & support.bool()
    radius = math.ceil(3 * outputs['heatmap_sigma'])
    yy, xx = torch.meshgrid(torch.arange(-radius, radius+1, device=logits.device),
                            torch.arange(-radius, radius+1, device=logits.device), indexing='ij')
    delta = torch.stack((xx.flatten(), yy.flatten()), -1)
    positions = nearest[:, :, None] + delta
    x, y = positions.unbind(-1)
    valid_patch = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    image_index = torch.arange(len(logits), device=logits.device)[:, None, None]
    index = ((image_index*height + y.clamp(0, height-1))*width + x.clamp(0, width-1)).flatten()
    kernel = torch.exp(-delta.square().sum(-1)/(2*outputs['heatmap_sigma']**2))
    values = kernel[None, None] * (observed[..., None] & valid_patch)
    target_flat = torch.zeros(len(logits)*height*width, device=logits.device)
    target_flat.scatter_reduce_(0, index, values.flatten(), reduce='amax', include_self=True)
    target = target_flat.reshape(len(logits), height, width)
    missing = node_valid & ~support.bool()
    ignored_flat = torch.zeros_like(target_flat)
    ignored_flat.scatter_reduce_(0, index, (missing[..., None] & valid_patch).float().flatten(), reduce='amax', include_self=True)
    ignore = ignored_flat.reshape_as(target).bool()
    center = nearest[..., 1].clamp(0, height-1)*width + nearest[..., 0].clamp(0, width-1)
    raw = raw_offset.flatten(2).transpose(1, 2)
    predicted = .5*raw.gather(1, center[..., None].expand(-1, -1, 2)).tanh()
    error = F.smooth_l1_loss(predicted, points-nearest, beta=.1, reduction='none').sum(-1)
    offset = (error*observed).sum()/observed.sum().clamp_min(1)
    yy, xx = torch.meshgrid(torch.arange(height, device=logits.device), torch.arange(width, device=logits.device), indexing='ij')
    native_x = (xx*4+.5)/scale[0]-.5
    native_y = (yy*4+.5)/scale[1]-.5
    valid = (native_x[None] < batch['image_sizes'][:, 1, None, None]) & (native_y[None] < batch['image_sizes'][:, 0, None, None])
    valid &= ~ignore | (target == 1)
    p = logits[:, 0].sigmoid().clamp(1e-5, 1-1e-5)
    positive = target == 1
    loss = -(p.log()*(1-p).square()*positive + (1-p).log()*p.square()*(1-target).pow(4)*~positive)
    classification = (loss*valid).sum()/observed.sum().clamp_min(1)
    return classification, offset


def peak_recall_loss(outputs, batch):
    """Additional balanced center/hard-negative supervision for weak responses."""
    if outputs.get('line_raw') is None:
        reference=outputs.get('corner_heatmap_logits')
        return (outputs['points'] if reference is None else reference).sum()*0
    logits=outputs['corner_heatmap_logits'][:,0].float()
    height,width=logits.shape[-2:]
    points=(((batch['points'].float()+.5)*outputs['global_scale']-.5)/4).round().long()
    valid=batch['point_mask']&(points>=0).all(-1)&(points[...,0]<width)&(points[...,1]<height)
    observed=valid&batch.get('photometric_support',batch['point_mask']).bool()
    image_index=torch.arange(len(logits),device=logits.device)[:,None].expand_as(valid)
    x,y=points[...,0].clamp(0,width-1),points[...,1].clamp(0,height-1)
    centers=logits[image_index,y,x]
    positive=(F.softplus(-centers)*observed).sum()/observed.sum().clamp_min(1)
    near=torch.zeros_like(logits)
    near[image_index[valid],y[valid],x[valid]]=1
    near=F.max_pool2d(near[:,None],7,1,3)[:,0].bool()
    yy,xx=torch.meshgrid(torch.arange(height,device=logits.device),torch.arange(width,device=logits.device),indexing='ij')
    native=(torch.stack((xx,yy),-1)*4+.5)/outputs['global_scale']-.5
    inside=((native[None]>=0)&(native[None]<batch['image_sizes'][:,None,None,[1,0]])).all(-1)
    negative=[]
    for i in range(len(logits)):
        values=logits[i][inside[i]&~near[i]]
        count=min(len(values),max(1,int(valid[i].sum())*2))
        if count:negative.append(F.softplus(values.topk(count).values).mean())
    return positive+.25*(torch.stack(negative).mean() if negative else positive*0)
