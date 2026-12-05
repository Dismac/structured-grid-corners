from __future__ import annotations

import torch
import torch.nn.functional as functional

from .coarse import offsets_at
from .heatmap import heatmap_losses,peak_recall_loss
from .line_prior import line_losses
from .board_head import board_losses
from .geometry import align_targets, box_iou, grid_permutations, homography_from_quad, make_grid, project_points


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def roi_loss(outputs, batch):
    center_losses, box_losses = [], []
    sizes = batch["image_sizes"][:, [1, 0]].float()
    boxes = batch["boxes"]
    target_center = (boxes[:, :2] + boxes[:, 2:]) / 2
    target_size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(8)
    global_scale = outputs["global_scale"]
    for roi_map, stride in zip(outputs["roi_maps"], (4, 8, 16)):
        raw = roi_map.float()
        height, width = raw.shape[-2:]
        vertical, horizontal = torch.meshgrid(
            torch.arange(height, device=raw.device), torch.arange(width, device=raw.device), indexing="ij"
        )
        feature_center = ((target_center + 0.5) * global_scale - 0.5) / stride
        center_index = feature_center.round().long()
        center_index[:, 0].clamp_(0, width - 1)
        center_index[:, 1].clamp_(0, height - 1)
        sigma = (target_size.min(-1).values * global_scale.min() / stride * 0.06).clamp(1, 4)
        distance = (horizontal[None] - center_index[:, 0, None, None]).square()
        distance = distance + (vertical[None] - center_index[:, 1, None, None]).square()
        target = torch.exp(-distance / (2 * sigma[:, None, None].square()))
        probability = raw[:, 0].sigmoid().clamp(1e-5, 1 - 1e-5)
        native_x = (horizontal * stride + 0.5) / global_scale[0] - 0.5
        native_y = (vertical * stride + 0.5) / global_scale[1] - 0.5
        valid = (native_x[None] < sizes[:, 0, None, None]) & (native_y[None] < sizes[:, 1, None, None])
        positives = target == 1
        positive_loss = -(probability.log() * (1 - probability).square() * positives)
        negative_loss = -((1 - probability).log() * probability.square() * (1 - target).pow(4) * ~positives)
        center_losses.append(((positive_loss + negative_loss) * valid).sum() / len(raw))
        sample_indices = torch.arange(len(raw), device=raw.device)
        selected = raw[sample_indices, :, center_index[:, 1], center_index[:, 0]]
        true_offset = feature_center - center_index.float()
        predicted_offset = torch.tanh(selected[:, 1:3]) * 0.5
        true_size = ((target_size - 8) / (sizes * 1.4)).clamp(0.001, 0.999)
        box_losses.append(
            functional.smooth_l1_loss(predicted_offset, true_offset, beta=0.1)
            + functional.smooth_l1_loss(selected[:, 3:5].sigmoid(), true_size, beta=0.1)
        )
    quality_target = box_iou(outputs["candidate_boxes"].detach(), boxes[:, None])
    if outputs.get('heatmap_grid') is not None:
        # ROI is a weak proposal/prior; a failed grid must not turn every good
        # detection into a negative quality target during heatmap warm-up.
        with torch.no_grad():
            for i in range(len(boxes)):
                points = batch['points'][i, batch['point_mask'][i]]
                candidate = outputs['candidate_sampling_boxes'][i]
                coverage = ((points[None] >= candidate[:, None, :2]) & (points[None] <= candidate[:, None, 2:])).all(-1).float().mean(-1)
                quality_target[i] *= coverage
    if outputs.get("candidate_fit_valid") is not None:
        # Score the ability to initialize a grid, not merely box overlap.
        with torch.no_grad():
            batch_size, candidates = quality_target.shape
            sizes_repeated = batch["image_sizes"][:, None].expand(-1, candidates, -1).reshape(-1, 2)
            homography = homography_from_quad(outputs["candidate_quads"].detach().reshape(-1, 4, 2), sizes_repeated)
            coordinates, _, _ = make_grid(batch["specs"])
            canonical = coordinates[:, None].expand(-1, candidates, -1, -1).reshape(batch_size * candidates, -1, 2)
            predicted = project_points(homography, canonical).reshape(batch_size, candidates, -1, 2)
            for index, (rows, cols) in enumerate(batch["specs"].tolist()):
                count = rows * cols
                choices = grid_permutations(rows, cols, boxes.device)
                target = batch["points"][index, :count][choices]
                error = (predicted[index, :, None, :count] - target[None]).norm(dim=-1).mean(-1).amin(-1)
                sampling_box = outputs["candidate_sampling_boxes"][index]
                points = batch["points"][index, :count]
                covered = ((points[None] >= sampling_box[:, None, :2]) & (points[None] <= sampling_box[:, None, 2:])).all(-1).float().mean(-1)
                quality_target[index] *= torch.exp(-error / (batch["image_sizes"][index].max() * .05)) * covered
            quality_target *= outputs["candidate_fit_valid"]
    quality = functional.binary_cross_entropy_with_logits(outputs["candidate_quality_logits"].float(), quality_target)
    return torch.stack(center_losses).mean() + torch.stack(box_losses).mean() * 5 + quality


def coarse_matching_losses(outputs, batch, target, valid, permutations):
    match = outputs.get("coarse_match")
    zero = outputs["points"].sum() * 0
    if match is None:
        return zero, zero, zero
    height, width = match["spatial_size"]
    extent = (match["boxes"][:, 2:] - match["boxes"][:, :2]).clamp_min(1)
    relative = (target - match["boxes"][:, None, :2]) / extent[:, None]
    inside = (relative >= 0).all(-1) & (relative <= 1).all(-1) & valid
    bins = relative * relative.new_tensor([width, height]) - .5
    nearest = bins.detach().round().long()
    nearest_x, nearest_y = nearest[..., 0].clamp(0, width - 1), nearest[..., 1].clamp(0, height - 1)
    indices = nearest_y * width + nearest_x
    classification = functional.cross_entropy(match["logits"].float().flatten(0, 1), indices.flatten(), reduction="none").reshape_as(valid)
    classification = masked_mean(classification, inside)
    predicted_offset = offsets_at(match["query_offsets"], match["pixel_offsets"], indices[..., None]).squeeze(2)
    offset_target = bins - torch.stack((nearest_x, nearest_y), -1)
    offset_error = functional.smooth_l1_loss(predicted_offset, offset_target.clamp(-.5, .5), beta=.1, reduction="none").sum(-1)
    offset_loss = masked_mean(offset_error, inside)
    # Matching correctness is distinct from the final subpixel quality head.
    support = batch.get("photometric_support", batch.get("visibility", batch["point_mask"])).float()
    aligned_support = support.clone()
    for index, permutation in enumerate(permutations):
        aligned_support[index, :len(permutation)] = support[index, :len(permutation)][permutation]
    error_bins = ((match["match_points"].detach() - target) / extent[:, None] * relative.new_tensor([width, height])).norm(dim=-1)
    reliability_target = torch.exp(-.5 * (error_bins / 1.5).square()) * aligned_support * inside
    reliability_loss = masked_mean(functional.binary_cross_entropy_with_logits(
        match["reliability_logits"].float(), reliability_target, reduction="none"), valid)
    return classification, offset_loss, reliability_loss


def geometric_losses(outputs, specs, valid_mask):
    collinear, spacing_losses, convexity = [], [], []
    points = outputs["points"].float()
    for sample_index, (rows, cols) in enumerate(specs.tolist()):
        count = rows * cols
        grid = points[sample_index, :count].reshape(rows, cols, 2)
        valid = valid_mask[sample_index, :count].reshape(rows, cols)
        for axis in (0, 1):
            sequence = grid if axis == 1 else grid.transpose(0, 1)
            visibility = valid if axis == 1 else valid.transpose(0, 1)
            if sequence.shape[1] >= 3:
                first = sequence[:, 1:-1] - sequence[:, :-2]
                second = sequence[:, 2:] - sequence[:, 1:-1]
                cross = (first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]).abs()
                normalized = cross / (first.norm(dim=-1) * second.norm(dim=-1)).clamp_min(1)
                mask = visibility[:, :-2] & visibility[:, 1:-1] & visibility[:, 2:]
                collinear.append(masked_mean(normalized, mask))
        homography = outputs["homography"][sample_index : sample_index + 1].float()
        determinant = torch.linalg.det(homography)
        if bool((determinant.detach().abs() > 1e-8).all()):
            inverse = torch.linalg.inv(homography)
            rectified = project_points(inverse, points[sample_index : sample_index + 1, :count])[0].reshape(rows, cols, 2)
            step_col = (rectified[:, 1:] - rectified[:, :-1]) * (cols - 1)
            step_row = (rectified[1:] - rectified[:-1]) * (rows - 1)
            error_col = functional.smooth_l1_loss(
                step_col, step_col.new_tensor([1, 0]).expand_as(step_col), reduction="none", beta=0.1
            ).sum(-1)
            error_row = functional.smooth_l1_loss(
                step_row, step_row.new_tensor([0, 1]).expand_as(step_row), reduction="none", beta=0.1
            ).sum(-1)
            spacing_losses.extend((masked_mean(error_col, valid[:, 1:] & valid[:, :-1]), masked_mean(error_row, valid[1:] & valid[:-1])))
        quad = outputs["quad"][sample_index, [0, 1, 3, 2]].float()
        edges = quad.roll(-1, 0) - quad
        next_edges = edges.roll(-1, 0)
        cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
        sign = torch.where(cross[:1].detach() >= 0, 1.0, -1.0)
        area_scale = edges.norm(dim=-1).mean().square().clamp_min(16)
        convexity.append(functional.relu(0.01 - cross * sign / area_scale).mean())
    zero = points.sum() * 0
    return (
        torch.stack(collinear).mean() if collinear else zero,
        torch.stack(spacing_losses).mean() if spacing_losses else zero,
        torch.stack(convexity).mean() if convexity else zero,
    )


def refinement_losses(outputs, batch, target, valid, permutations):
    refinement = outputs.get("refinement")
    zero = outputs["points"].sum() * 0
    if refinement is None:
        return zero, zero
    support = batch.get("photometric_support", batch.get("visibility"))
    aligned_support = torch.ones_like(valid) if support is None else support.bool().clone()
    if support is not None:
        for index, permutation in enumerate(permutations):
            aligned_support[index, :len(permutation)] = support[index, :len(permutation)][permutation]
    # Label which measured gradient constraints agree with the GT corner.
    # Labels/coordinates/gradients are detached; they never enter inference.
    with torch.no_grad():
        gradient = refinement["gradients"].detach()
        position = refinement["observation_positions"].detach()
        magnitude = gradient.norm(dim=-1)
        normal_distance = ((target[..., None, :] - position) * gradient).sum(-1).abs() / magnitude.clamp_min(1e-6)
        desired = magnitude.square() * torch.exp(-.5 * (normal_distance / refinement["weight_sigma"]).square())
        desired *= refinement["valid_observations"]
        total = desired.sum(-1, keepdim=True)
        label_valid = valid & aligned_support & (total.squeeze(-1) > 1e-8)
        distribution = desired / total.clamp_min(1e-8)
    kl = (distribution * (distribution.clamp_min(1e-8).log() - refinement["evidence_weights"].clamp_min(1e-8).log())).sum(-1)
    evidence_loss = masked_mean(kl, label_valid)
    # A support=1 flag is not proof of clear real-image texture. Only known
    # missing/saturated observations supervise an increased prior strength.
    missing = valid & ~aligned_support
    prior_loss = masked_mean(functional.binary_cross_entropy_with_logits(
        refinement["prior_logits"], torch.ones_like(refinement["prior_logits"]), reduction="none"), missing)
    return evidence_loss, prior_loss


def compute_loss(outputs, batch, geometry_weight=0.2, coarse_only=False):
    target, valid, final_permutations = align_targets(outputs["grid_points"], batch["points"], batch["point_mask"], batch["specs"])
    normalized_scale = batch["image_sizes"].float().amax(-1).clamp_min(32)[:, None, None]
    coordinate = functional.smooth_l1_loss(outputs["points"].float(), target, reduction="none", beta=0.5).sum(-1) / 8
    grid = functional.smooth_l1_loss(
        outputs["grid_points"].float() / normalized_scale * 100,
        target / normalized_scale * 100,
        reduction="none",
        beta=0.1,
    ).sum(-1)
    coarse_target, coarse_valid, coarse_permutations = align_targets(outputs["coarse_points"], batch["points"], batch["point_mask"], batch["specs"])
    coarse = functional.smooth_l1_loss(
        outputs["coarse_points"].float() / normalized_scale * 100,
        coarse_target / normalized_scale * 100,
        reduction="none",
        beta=0.1,
    ).sum(-1)
    coordinate_loss = masked_mean(coordinate, valid)
    grid_loss = masked_mean(grid, valid)
    coarse_loss = masked_mean(coarse, coarse_valid)
    error = (outputs["points"].float().detach() - target).norm(dim=-1)
    quality_target = torch.exp(-error / 2)
    quality = functional.binary_cross_entropy_with_logits(outputs["quality_logits"].float(), quality_target, reduction="none")
    quality_loss = masked_mean(quality, valid)
    detection_loss = roi_loss(outputs, batch)
    match_classification, match_offset, match_reliability = coarse_matching_losses(outputs, batch, coarse_target, coarse_valid, coarse_permutations)
    evidence_loss, prior_loss = refinement_losses(outputs, batch, target, valid, final_permutations)
    collinearity, spacing, convexity = geometric_losses(outputs, batch["specs"], valid)
    coarse_weight = 0 if outputs.get('heatmap_grid') is not None else 2
    total = coordinate_loss + 2 * grid_loss + coarse_weight * coarse_loss + outputs.get('roi_loss_weight', 1.)*detection_loss + 0.1 * quality_loss
    total = total + geometry_weight * (collinearity + spacing) + 0.2 * convexity
    total = total + match_classification + match_offset + .1 * match_reliability
    if outputs.get("refinement") is not None:
        total = total + outputs["refinement"]["weight_loss_scale"] * evidence_loss + outputs["refinement"]["prior_loss_scale"] * prior_loss
    heatmap_classification = heatmap_offset = outputs['points'].sum()*0
    if outputs.get('heatmap_grid') is not None:
        heatmap_classification, heatmap_offset = heatmap_losses(outputs, batch)
        heatmap_total = heatmap_classification + heatmap_offset + outputs['roi_loss_weight']*detection_loss
        # Reconstruction is discrete/detached. Direct image-wide labels remain
        # trainable even with no peaks or an invalid fit.
        total = heatmap_total if coarse_only else total + heatmap_classification + heatmap_offset
    board=board_losses(outputs,batch)
    mask_weight,candidate_weight=outputs.get('board_loss_weights',(0.,0.))
    total=total+mask_weight*board['board_mask']+candidate_weight*board['board_candidate']
    lines=line_losses(outputs,batch)
    recall=peak_recall_loss(outputs,batch)
    line_map_weight,line_direction_weight,recall_weight=outputs.get('line_loss_weights',(0.,0.,0.))
    total=total+line_map_weight*lines['line_map']+line_direction_weight*lines['line_direction']+recall_weight*recall
    extra={}
    proposals=outputs.get('board_hypotheses')
    if proposals is not None and 'graphs' in proposals:
        from .topology import relation_losses
        relation,axis=[],[]
        for i,(rows,cols) in enumerate(batch['specs'].tolist()):
            gt=((batch['points'][i,:rows*cols]+.5)*outputs['global_scale']-.5)/4
            graphs=[proposals['graphs'][i]]
            if outputs['auxiliary_graphs']:
                graphs.append(outputs['auxiliary_graphs'][i])
            for graph in graphs:
                edge,identity=relation_losses(graph,gt,rows,cols)
                relation.append(edge)
                axis.append(identity)
        extra['topology_relation']=torch.stack(relation).mean()
        extra['topology_identity']=torch.stack(axis).mean()
        total=total+outputs['topology_loss_weight']*(extra['topology_relation']+extra['topology_identity'])
    if outputs.get('evidence') is not None and not coarse_only:
        from .evidence import evidence_losses
        local,grid_trust=evidence_losses(outputs,batch,target,valid,final_permutations)
        extra.update(local_observability=local,grid_reliability=grid_trust)
        total=total+outputs['evidence_loss_weight']*(local+grid_trust)
    return {
        **extra,
        "loss": total,
        "coordinate": coordinate_loss,
        "grid": grid_loss,
        "coarse": coarse_loss,
        "roi": detection_loss,
        "quality": quality_loss,
        "collinearity": collinearity,
        "projective_spacing": spacing,
        "convexity": convexity,
        "coarse_classification": match_classification,
        "coarse_bin_offset": match_offset,
        "coarse_reliability": match_reliability,
        "refinement_evidence": evidence_loss,
        "refinement_prior": prior_loss,
        "heatmap": heatmap_classification,
        "heatmap_offset": heatmap_offset,
        **board,
        **lines,
        'peak_recall':recall,
    }
