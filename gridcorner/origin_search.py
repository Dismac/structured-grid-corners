"""Complete integer origins AFTER H refinement, before learned ranking.

There is no new parameter or GT input. Candidate H is held fixed while every
shift is rematched and rescored. The complete pool participates in ambiguity
checks; only the displayed/returned pool is reduced to board_hypotheses.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from .board_grid import (assign_grid, canonicalize, grid_coordinates, mask_iou,
                         pattern_domain_valid, project, roi_agreement, valid_homographies,suppress_in_grid)


def evaluate_origin(h, peaks, confidence, rows, cols, shape, boxes, box_scores,
                    board_probability, valid_pixels, config, line_context,retained=None):
    """Exactly the existing final geometric score, with newly computed matches."""
    if not valid_homographies(h, shape)[0] or not pattern_domain_valid(h, rows, cols):
        return None
    h, _ = canonicalize(h, None, rows, cols)
    uv = grid_coordinates(rows, cols)
    assignment, residual, kept = assign_grid(h, uv, peaks, confidence, rows, cols, config.board_dedup_radius,retained)
    valid = assignment >= 0
    if valid.sum() < max(4, math.ceil(rows*cols*config.heatmap_min_support)):
        return None
    span = np.ptp(uv[valid], axis=0)
    if span.min() < .2:
        return None
    support = float(valid.mean())
    explained = float(confidence[assignment[valid]].sum()/max(confidence.sum(), 1e-8))
    error = float(residual[valid].mean())
    agreement = float(roi_agreement(h, rows, cols, boxes, box_scores)[0])
    overlap = mask_iou(h, rows, cols, board_probability, valid_pixels)
    axes = np.zeros(2)
    if line_context is not None:
        from .line_prior import grid_line_score
        axes = grid_line_score(h, rows, cols, line_context)[0]
        if axes.min() < config.line_min_axis_score:
            return None
    score = support+.2*explained-.03*error+.08*agreement+config.board_mask_score_weight*overlap
    if line_context is not None:
        score += config.line_score_weight*float(axes.mean())
    return {'homography': h, 'assignment': assignment,
            'statistics': [support, explained, error, agreement, overlap, float(span[0]),
                           float(span[1]), 1-float(kept.mean())],
            'score': score, 'support': support, 'fit_residual_cells': error*.4,
            'suppressed_peaks': int((~kept).sum()), 'line_axis_scores': axes}


def complete_origins(fitted, peaks, confidence, rows, cols, shape, boxes,
                     box_scores, board_probability, valid_pixels, config, line_context):
    radius = config.board_origin_radius
    shifts = [(0, 0)] + [(dc, dr) for dr in range(-radius, radius+1)
                        for dc in range(-radius, radius+1) if (dc, dr) != (0, 0)]
    expanded = []
    for parent_index, parent in enumerate(fitted):
        # (H T)^-1 maps rectified points by translation only, so all pairwise
        # grid distances, and thus this weighted NMS mask, are invariant.
        retained=suppress_in_grid(parent['homography'],peaks,confidence,rows,cols,config.board_dedup_radius)
        for dc, dr in shifts:
            if dc == dr == 0:
                # The parent already has its final matches and score. Retain
                # it exactly so search cannot drop the baseline explanation.
                candidate = dict(parent)
            else:
                translation = np.array([[1., 0., dc/(cols-1)], [0., 1., dr/(rows-1)], [0., 0., 1.]])
                candidate = evaluate_origin(parent['homography']@translation, peaks, confidence,
                    rows, cols, shape, boxes, box_scores, board_probability, valid_pixels, config, line_context,retained)
                if candidate is None:
                    continue
            candidate['origin_parent_index'] = parent_index
            candidate['origin_shift_cells'] = [dc, dr]
            expanded.append(candidate)
    # No score-based truncation here: the learned scorer must see every valid
    # completed origin, including alternatives with a lower geometric score.
    return expanded


def candidate_capacity(config):
    return (config.board_refit_limit*(2*config.board_origin_radius+1)**2
            if config.board_origin_search else config.board_hypotheses)


def _spacing(h, rows, cols):
    center = np.array([[.5, .5]])
    xy = project(h, center)
    return max(.8, min(float(np.linalg.norm(project(h, center+[1/(cols-1), 0])-xy)),
                       float(np.linalg.norm(project(h, center+[0, 1/(rows-1)])-xy))))


def reduce_ranked_origins(proposals, result, specs, config):
    """Keep top distinct K only AFTER full scoring and origin-gap calculation."""
    scores = result['scores']
    batch_size, _ = scores.shape
    keep = config.board_hypotheses
    index = torch.zeros(batch_size, keep, device=scores.device, dtype=torch.long)
    occupied = torch.zeros_like(index, dtype=torch.bool)
    probe = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], float)
    homographies = proposals['homographies'].detach().cpu().numpy()
    raw_scores = scores.detach().cpu().numpy()
    validity = proposals['valid'].detach().cpu().numpy()
    full_selected = result['selected_index'].clone()
    batch = torch.arange(batch_size, device=scores.device)
    result['origin_winning_shift'] = proposals['origin_shift_cells'][batch, full_selected]
    result['origin_parent_index'] = proposals['origin_parent_index'][batch, full_selected]
    result['origin_candidate_count'] = proposals['valid'].sum(1)
    result['origin_full_selected_index'] = full_selected
    tensor_fields = ('homographies', 'valid', 'statistics', 'geometric_scores', 'assignments',
                     'suppressed_peaks', 'line_axis_scores', 'origin_parent_index', 'origin_shift_cells')
    if 'topology_bonus' in proposals:
        tensor_fields+=('topology_bonus',)
        result['graph_selected']=(result['origin_parent_index']==-2)&result['fit_valid']
        result['topology_bonus']=proposals['topology_bonus'][batch,full_selected]
        result['graph_candidate_count']=proposals['graph_candidate_count']
    # Small detached audit tensors; no CNN feature or autograd graph retained.
    proposals['origin_search_pool'] = {key: proposals[key].detach() for key in tensor_fields if key != 'assignments'}
    proposals['origin_search_pool']['scores'] = scores.detach()
    proposals['origin_search_pool']['rank_logits'] = result['rank_logits'].detach()
    for b, (rows, cols) in enumerate(specs.tolist()):
        summaries, steps = [], []
        for k in np.argsort(-raw_scores[b], kind='stable'):
            if not validity[b, k]:
                continue
            h = homographies[b, k]
            xy, step = project(h, probe), _spacing(h, rows, cols)
            if summaries and any(np.linalg.norm(xy-old, axis=-1).mean()/min(step, old_step)
                                 <= config.board_origin_diversity for old, old_step in zip(summaries, steps)):
                continue
            destination = len(summaries)
            index[b, destination] = int(k)
            occupied[b, destination] = True
            summaries.append(xy); steps.append(step)
            if len(summaries) == keep:
                break
    for key in tensor_fields:
        value = proposals[key]
        shape = [batch_size, keep]+list(value.shape[2:])
        gather = index.reshape(batch_size, keep, *([1]*(value.ndim-2))).expand(shape)
        proposals[key] = value.gather(1, gather)
    proposals['valid'] &= occupied
    result['scores'] = scores.gather(1, index).masked_fill(~occupied, -1e4)
    result['rank_logits'] = result['rank_logits'].gather(1, index).masked_fill(~occupied, 0)
    result['selected_index'] = torch.zeros_like(full_selected)
    # All selected geometry/assignments/ambiguity already refer to the global
    # winning hypothesis. Reduction changes only indices and the display pool.
    return result
