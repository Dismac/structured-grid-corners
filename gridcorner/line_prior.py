"""Dense line supervision and detached image/learned line geometry.

Coordinates in this module are P4 feature pixels unless explicitly native.
The doubled tangent angle makes direction sign invariant (theta == theta+pi).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .heatmap import fit_projective, grid_coordinates, local_spacing, project


def sample(field, xy):
    xy = np.asarray(xy, np.float32)
    shape = xy.shape[:-1]
    maps = xy if xy.ndim >= 3 else xy[None]
    return cv2.remap(field.astype(np.float32), maps[..., 0], maps[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(shape)


def image_context(gray, raw=None):
    """Image edges provide a usable prior while the new head is still untrained."""
    gray = cv2.GaussianBlur(np.asarray(gray, np.float32), (0, 0), .65)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    scale = max(float(np.percentile(magnitude, 92)), float(magnitude.max())*.1, 1e-6)
    strength = np.clip(magnitude/scale, 0, 1)
    squared = gx*gx+gy*gy+1e-10
    tangent = np.stack(((gy*gy-gx*gx)/squared, -2*gx*gy/squared))
    junction = cv2.cornerMinEigenVal(gray, 5, ksize=3)
    junction = np.clip(junction/max(float(np.percentile(junction, 99)), 1e-8), 0, 1)
    result = {'strength': strength, 'tangent': tangent, 'junction': junction}
    if raw is not None:
        probability = 1/(1+np.exp(-np.clip(raw[:2], -40, 40)))
        vectors = np.tanh(raw[2:]).reshape(2, 2, *gray.shape)
        norms = np.linalg.norm(vectors, axis=1)
        result['probability'] = probability
        result['directions'] = vectors/np.maximum(norms[:, None], 1e-6)
        # Zero-initialized directions never become spurious .5-probability lines.
        result['reliability'] = probability*np.minimum(norms, 1)
        angle_dot = (result['directions'][0]*result['directions'][1]).sum(0)
        result['intersection'] = np.sqrt(probability.prod(0))*np.minimum(norms.min(0), 1)*(angle_dot < .5)
    else:
        result['intersection'] = np.zeros_like(gray)
    return result


def directional_evidence(context, xy, direction):
    norm = np.linalg.norm(direction, axis=-1).clip(1e-8)
    dx, dy = direction[..., 0]/norm, direction[..., 1]/norm
    doubled = np.stack((dx*dx-dy*dy, 2*dx*dy), -1)
    alignment = sum(sample(context['tangent'][k], xy)*doubled[..., k] for k in range(2))
    evidence = sample(context['strength'], xy)*np.maximum(alignment, 0)**2
    if 'reliability' in context:
        learned = []
        for family in range(2):
            alignment = sum(sample(context['directions'][family, k], xy)*doubled[..., k] for k in range(2))
            learned.append(sample(context['reliability'][family], xy)*np.maximum(alignment, 0)**2)
        evidence = np.maximum(evidence, .75*np.maximum(*learned))
    return evidence


def cell_line_score(cell, context):
    start = np.asarray(cell)[[0, 2, 0, 1]]
    end = np.asarray(cell)[[1, 3, 2, 3]]
    xy = start[:, None]+(end-start)[:, None]*np.linspace(.18, .82, 7)[None, :, None]
    values = directional_evidence(context, xy, np.broadcast_to((end-start)[:, None], xy.shape)).mean(1)
    return np.array([values[:2].mean(), values[2:].mean()])


def grid_line_score(h, rows, cols, context):
    h = np.asarray(h).reshape(-1, 3, 3)
    scores = []
    for family, count, length in [(0, rows, cols), (1, cols, rows)]:
        axis = (np.arange(length-1)[:, None]+np.array([.25, .5, .75])).ravel()/(length-1)
        fixed = np.repeat(np.arange(count)/(count-1), len(axis))
        varying = np.tile(axis, count)
        uv = np.stack((varying, fixed) if family == 0 else (fixed, varying), -1)
        offset = np.array([.01, 0] if family == 0 else [0, .01])
        xy = project(h, uv[None])
        direction = project(h, (uv+offset)[None])-xy
        scores.append(directional_evidence(context, xy, direction).mean(-1))
    return np.stack(scores, -1)


def robust_projective(uv, xy, weights, initial, step, iterations=5):
    """Tukey IRLS initialized by the current hypothesis; cap score dominance."""
    h = initial.copy()
    base = np.minimum(np.asarray(weights), np.percentile(weights, 75)*2+1e-8)
    for _ in range(iterations):
        residual = np.linalg.norm(project(h, uv)-xy, axis=-1)
        median = np.median(residual)
        sigma = max(1.4826*np.median(np.abs(residual-median)), .035*step, .08)
        cutoff = min(max(4.685*sigma, .12*step), .3*step)
        robust = np.maximum(1-(residual/max(cutoff, .1))**2, 0)**2
        good = robust > .01
        if good.sum() < 4:
            break
        proposal = fit_projective(uv[good], xy[good], (base*robust)[good])
        if proposal is None:
            break
        h = proposal
    return h


def line_intersections(h, rows, cols, context):
    """Fit each whole row/column from oriented edge samples in a narrow band."""
    lines, reliability = [], []
    step = float(np.median(local_spacing(h, grid_coordinates(rows, cols), rows, cols)))
    for family, count, length in [(0, rows, cols), (1, cols, rows)]:
        fitted, confidence = [], []
        for index in range(count):
            t = np.linspace(0, 1, max(12, 3*(length-1)))
            fixed = np.full_like(t, index/(count-1))
            uv = np.stack((t, fixed) if family == 0 else (fixed, t), -1)
            center = project(h, uv)
            direction = center[-1]-center[0]
            normal = np.array([-direction[1], direction[0]])/max(np.linalg.norm(direction), 1e-8)
            offsets = np.linspace(-.22, .22, 9)*step
            xy = center[:, None]+normal[None, None]*offsets[None, :, None]
            weights = directional_evidence(context, xy, np.broadcast_to(direction, xy.shape))
            weights *= np.exp(-.5*(offsets/(.16*step))**2)[None]
            score = float(weights.max(1).mean())
            weights = weights.ravel()**2
            if score < .06 or weights.sum() < 1e-6:
                a, b = center[[0, -1]]
                line = np.cross(np.r_[a, 1], np.r_[b, 1])
                score = 0.
            else:
                points = xy.reshape(-1, 2)
                mean = np.average(points, axis=0, weights=weights)
                delta = points-mean
                covariance = (delta*weights[:, None]).T@delta/weights.sum()
                _, vectors = np.linalg.eigh(covariance)
                n = vectors[:, 0]
                line = np.r_[n, -mean@n]
            fitted.append(line); confidence.append(score)
        lines.append(np.asarray(fitted)); reliability.append(np.asarray(confidence))
    intersection = np.cross(lines[0][:, None], lines[1][None])
    z = intersection[..., 2]
    valid = np.abs(z) > 1e-8
    points = intersection[..., :2]/np.where(valid, z, 1)[..., None]
    weight = np.minimum(reliability[0][:, None], reliability[1][None])*valid
    reference = project(h, grid_coordinates(rows, cols)).reshape(rows, cols, 2)
    weight *= np.linalg.norm(points-reference, axis=-1) < .3*step
    return points.reshape(-1, 2), weight.ravel()


@torch.no_grad()
def line_targets(batch, shape, scale, sigma=1.):
    """Rasterize GT row/column polylines, with one-cell endpoint extensions."""
    height, width = shape
    target = np.zeros((len(batch['specs']), 2, height, width), np.float32)
    tangent = np.zeros((len(batch['specs']), 2, 2, height, width), np.float32)
    points = batch['points'].float().cpu().numpy()
    scale = scale.float().cpu().numpy()
    for b, (rows, cols) in enumerate(batch['specs'].tolist()):
        grid = ((points[b, :rows*cols].reshape(rows, cols, 2)+.5)*scale-.5)/4
        for family, sequences in enumerate([grid, grid.transpose(1, 0, 2)]):
            distance = np.full((height, width), np.inf, np.float32)
            for sequence in sequences:
                sequence = np.r_[sequence[:1]*2-sequence[1:2], sequence, sequence[-1:]*2-sequence[-2:-1]]
                for a, z in zip(sequence[:-1], sequence[1:]):
                    if not np.isfinite([a, z]).all(): continue
                    d = z-a; norm = float(d@d)
                    if norm < 1e-8: continue
                    lo = np.maximum(np.floor(np.minimum(a, z)-3*sigma).astype(int), 0)
                    hi = np.minimum(np.ceil(np.maximum(a, z)+3*sigma).astype(int)+1, [width, height])
                    if (hi <= lo).any(): continue
                    yy, xx = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
                    xy = np.stack((xx, yy), -1)
                    t = np.clip(((xy-a)*d).sum(-1)/norm, 0, 1)
                    squared = ((xy-a-t[..., None]*d)**2).sum(-1)
                    section = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
                    better = squared < distance[section]
                    distance[section][better] = squared[better]
                    v = np.array([d[0]**2-d[1]**2, 2*d[0]*d[1]])/norm
                    for k in range(2): tangent[b, family, k][section][better] = v[k]
            target[b, family] = np.exp(-distance/(2*sigma*sigma))
    device = batch['points'].device
    return torch.from_numpy(target).to(device), torch.from_numpy(tangent).to(device)


def line_losses(outputs, batch):
    raw = outputs.get('line_raw')
    reference=outputs.get('corner_heatmap_logits')
    if reference is None:reference=outputs['points']
    zero = reference.sum()*0
    if raw is None: return {'line_map': zero, 'line_direction': zero}
    raw = raw.float()
    target, direction = line_targets(batch, raw.shape[-2:], outputs['global_scale'])
    height, width = raw.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(height, device=raw.device), torch.arange(width, device=raw.device), indexing='ij')
    native = (torch.stack((xx, yy), -1)*4+.5)/outputs['global_scale']-.5
    valid = ((native[None] >= 0)&(native[None] < batch['image_sizes'][:, None, None, [1, 0]])).all(-1)[:, None]
    positive = (target*valid).sum((2, 3), keepdim=True)
    negative = ((1-target)*valid).sum((2, 3), keepdim=True)
    weight = (1+target*(negative/positive.clamp_min(1)).clamp(1, 15))*valid
    bce = (F.binary_cross_entropy_with_logits(raw[:, :2], target, reduction='none')*weight).sum()/weight.sum().clamp_min(1)
    p = raw[:, :2].sigmoid()*valid
    dice = (1-(2*(p*target).sum((2, 3))+1)/(p.sum((2, 3))+(target*valid).sum((2, 3))+1)).mean()
    # Regression of a bounded double-angle vector avoids the zero-vector
    # gradient singularity caused by normalizing an untrained orientation.
    vector = raw[:, 2:].tanh().reshape_as(direction)
    orientation = ((vector-direction).square().sum(2)*target*valid).sum()/(target*valid).sum().clamp_min(1)
    return {'line_map': bce+dice, 'line_direction': orientation}
