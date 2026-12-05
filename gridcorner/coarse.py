"""Spatial grid matching and differentiable multi-point projective fitting.

All coordinates in this module are ROI-relative, with pixel-bin centers at
((column + .5) / width, (row + .5) / height). Discrete peak selection is
supervised by classification; gradients through a fit reach continuous offsets
and weights, not the selected integer indices.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import make_grid, project_points


def roi_prior(count, device):
    return torch.tensor([[0.76, 0., 0.12], [0., 0.76, 0.12], [0., 0., 1.]], device=device).expand(count, -1, -1)


def fit_homography_weighted(source, destination, weights, fallback=None):
    """Fit unit-coordinate correspondences; reject rank loss, folds and horizons.

    The small 8x8 system uses float64 with a fixed coordinate normalization.
    Rank/validity decisions are detached. Invalid systems are replaced BEFORE
    solving, so degenerate inputs cannot inject NaN gradients through a solve.
    """
    with torch.autocast(device_type=source.device.type, enabled=False):
        count = len(source)
        fallback = roi_prior(count, source.device) if fallback is None else fallback.float()
        finite = torch.isfinite(source).all(-1) & torch.isfinite(destination).all(-1) & torch.isfinite(weights)
        clean_source = torch.nan_to_num(source.double(), nan=0., posinf=0., neginf=0.) * 2 - 1
        clean_target = torch.nan_to_num(destination.double(), nan=0., posinf=0., neginf=0.) * 2 - 1
        weight = torch.where(finite, weights.double().clamp_min(0), 0.)
        enough = (weight > 1e-8).sum(-1) >= 4
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        u, v = clean_source.unbind(-1)
        x, y = clean_target.unbind(-1)
        one, zero = torch.ones_like(u), torch.zeros_like(u)
        first = torch.stack((u, v, one, zero, zero, zero, -x * u, -x * v), -1)
        second = torch.stack((zero, zero, zero, u, v, one, -y * u, -y * v), -1)
        matrix = torch.stack((first, second), -2).flatten(1, 2)
        rhs = clean_target.flatten(1).unsqueeze(-1)
        row_weight = weight.repeat_interleave(2, dim=1).unsqueeze(-1)
        normal = matrix.transpose(1, 2) @ (matrix * row_weight)
        vector = matrix.transpose(1, 2) @ (rhs * row_weight)
        eigenvalues = torch.linalg.eigvalsh(normal.detach())
        rank_ok = enough & (eigenvalues[:, 0] > eigenvalues[:, -1].clamp_min(1e-12) * 1e-9)
        identity = torch.eye(8, dtype=torch.float64, device=source.device).expand(count, -1, -1)
        safe_normal = torch.where(rank_ok[:, None, None], normal + 1e-10 * identity, identity)
        safe_vector = torch.where(rank_ok[:, None, None], vector, torch.zeros_like(vector))
        solution = torch.linalg.solve(safe_normal, safe_vector).squeeze(-1)
        normalized = torch.cat((solution, torch.ones_like(solution[:, :1])), -1).reshape(-1, 3, 3)
        transform = source.new_tensor([[2., 0., -1.], [0., 2., -1.], [0., 0., 1.]], dtype=torch.float64)
        inverse = source.new_tensor([[.5, 0., .5], [0., .5, .5], [0., 0., 1.]], dtype=torch.float64)
        homography = (inverse @ normalized @ transform).float()
        scale = homography[:, 2:3, 2:3]
        homography = homography / torch.where(scale.abs() > 1e-6, scale, torch.ones_like(scale))
        with torch.no_grad():
            corners = source.new_tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]).expand(count, -1, -1)
            denominator = (F.pad(corners, (0, 1), value=1) @ homography.detach().transpose(1, 2))[..., 2]
            same_side = (denominator > 1e-3).all(-1) | (denominator < -1e-3).all(-1)
            quad = project_points(homography.detach(), corners)
            edges = quad.roll(-1, 1) - quad
            following = edges.roll(-1, 1)
            cross = edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]
            convex = (cross > 1e-5).all(-1) | (cross < -1e-5).all(-1)
            valid = rank_ok & same_side & convex & torch.isfinite(homography).all((1, 2)) & (quad.abs() < 4).all((1, 2))
        return torch.where(valid[:, None, None], homography, fallback), valid


def offsets_at(query_factors, pixel_factors, indices):
    """Query-conditioned bin offsets without allocating an N x H x W x 2 map."""
    sample = torch.arange(len(indices), device=indices.device)[:, None, None]
    keys = pixel_factors[sample, indices]
    raw = (query_factors[:, :, None].float() * keys.float()).sum(-1) / math.sqrt(query_factors.shape[-1])
    return .5 * torch.tanh(raw)


def robust_projective_match(coordinates, hypotheses, scores, reliability, valid_mask, spatial_size, iterations=2):
    """Keep top-k modes and choose geometrically consistent modes, never their mean."""
    with torch.autocast(device_type=coordinates.device.type, enabled=False):
        hypotheses, scores = hypotheses.float(), scores.float()
        batch, nodes, peaks, _ = hypotheses.shape
        size = coordinates.new_tensor([spatial_size[1], spatial_size[0]])
        source = coordinates[:, None].expand(-1, peaks, -1, -1).reshape(batch * peaks, nodes, 2)
        probability = scores.softmax(-1)
        base_weight = reliability.float().sigmoid() * valid_mask
        seed_points = hypotheses.permute(0, 2, 1, 3)
        seed_weight = (base_weight[..., None] * probability).permute(0, 2, 1)
        fallback = roi_prior(batch * peaks, coordinates.device)
        homography, _ = fit_homography_weighted(source, seed_points.reshape(-1, nodes, 2), seed_weight.reshape(-1, nodes), fallback)
        choices = torch.zeros(batch, peaks, nodes, dtype=torch.long, device=coordinates.device)
        for _ in range(iterations):
            projected = project_points(homography, source).reshape(batch, peaks, nodes, 2)
            distance = ((projected[..., None, :] - hypotheses[:, None]) * size).square().sum(-1)
            preference = 2 * (scores.amax(-1, keepdim=True) - scores)
            choices = (distance + preference[:, None]).detach().argmin(-1)
            points = hypotheses[:, None].expand(-1, peaks, -1, -1, -1).gather(
                3, choices[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
            selected_probability = probability[:, None].expand(-1, peaks, -1, -1).gather(3, choices[..., None]).squeeze(3)
            residual = distance.gather(3, choices[..., None]).squeeze(3)
            robust_weight = (1 / (1 + residual / 9)).detach()
            weights = base_weight[:, None] * selected_probability * robust_weight
            homography, geometric_valid = fit_homography_weighted(source, points.reshape(-1, nodes, 2), weights.reshape(-1, nodes), fallback)
        projected = project_points(homography, source).reshape(batch, peaks, nodes, 2)
        error = ((projected - points) * size).norm(dim=-1)
        residual = (error * weights).sum(-1) / weights.sum(-1).clamp_min(1e-8)
        accepted = geometric_valid.reshape(batch, peaks) & (residual.detach() < 3)
        support = ((-error.square() / 18).exp() * weights).sum(-1) / weights.sum(-1).clamp_min(1e-8)
        support = support * accepted
        best = support.detach().argmax(-1)
        sample = torch.arange(batch, device=coordinates.device)
        valid = accepted[sample, best]
        fitted = homography.reshape(batch, peaks, 3, 3)[sample, best]
        fitted = torch.where(valid[:, None, None], fitted, roi_prior(batch, coordinates.device))
        return {
            'homography': fitted, 'fit_valid': valid, 'fit_residual_bins': residual[sample, best],
            'support': support[sample, best], 'match_points_relative': points[sample, best],
            'match_weights': weights[sample, best], 'chosen_peak': choices[sample, best],
        }


class QueryLayer(nn.Module):
    def __init__(self, dimension, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(dimension)
        self.image_norm = nn.LayerNorm(dimension)
        self.cross = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(dimension)
        self.self_attention = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(dimension)
        self.ff = nn.Sequential(nn.Linear(dimension, 2 * dimension), nn.GELU(), nn.Linear(2 * dimension, dimension))

    def forward(self, query, image, valid):
        image = self.image_norm(image)
        query = query + self.cross(self.query_norm(query), image, image, need_weights=False)[0]
        normalized = self.self_norm(query)
        query = query + self.self_attention(normalized, normalized, normalized, key_padding_mask=~valid, need_weights=False)[0]
        return (query + self.ff(self.ff_norm(query))) * valid[..., None]


class GridQueryMatcher(nn.Module):
    def __init__(self, channels, dimension, heads, layers=2, topk=3, iterations=2):
        super().__init__()
        self.topk, self.iterations, self.offset_rank = topk, iterations, 8
        self.image_encoder = nn.Sequential(nn.Conv2d(channels, dimension, 1), nn.GroupNorm(4, dimension), nn.SiLU(),
                                           nn.Conv2d(dimension, dimension, 3, padding=1, groups=dimension), nn.SiLU())
        self.image_position = nn.Sequential(nn.Linear(4, dimension), nn.SiLU(), nn.Linear(dimension, dimension))
        self.grid_query = nn.Sequential(nn.Linear(8, dimension), nn.SiLU(), nn.Linear(dimension, dimension))
        self.layers = nn.ModuleList(QueryLayer(dimension, heads) for _ in range(layers))
        self.query_match = nn.Linear(dimension, dimension)
        self.pixel_match = nn.Linear(dimension, dimension)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.)))
        self.query_offset = nn.Linear(dimension, 2 * self.offset_rank)
        self.pixel_offset = nn.Linear(dimension, 2 * self.offset_rank)
        nn.init.zeros_(self.query_offset.weight)
        nn.init.zeros_(self.query_offset.bias)
        self.reliability = nn.Sequential(nn.Linear(dimension + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        self.candidate_quality = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.SiLU(), nn.Linear(dimension, 1))

    def forward(self, roi_features, boxes, specs, image_sizes):
        batch, candidates, channels, height, width = roi_features.shape
        coordinates, _, valid = make_grid(specs)
        nodes = coordinates.shape[1]
        count = batch * candidates
        feature = self.image_encoder(roi_features.reshape(count, channels, height, width)).flatten(2).transpose(1, 2)
        yy, xx = torch.meshgrid((torch.arange(height, device=boxes.device) + .5) / height,
                                (torch.arange(width, device=boxes.device) + .5) / width, indexing='ij')
        unit = torch.stack((xx, yy), -1).reshape(1, height * width, 2).expand(count, -1, -1)
        extent = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1).reshape(count, 2)
        flat_boxes = boxes.reshape(count, 4)
        image_xy = flat_boxes[:, None, :2] + unit * extent[:, None]
        image_scale = image_sizes[:, [1, 0]].float()[:, None].expand(-1, candidates, -1).reshape(count, 2)
        image = feature + self.image_position(torch.cat((unit, image_xy / image_scale[:, None]), -1))
        specification = torch.log1p(specs.float())[:, None].expand(-1, nodes, -1) / 3
        grid_code = torch.cat((coordinates, (coordinates * math.pi).sin(), (coordinates * math.pi).cos(), specification), -1)
        query = self.grid_query(grid_code)[:, None].expand(-1, candidates, -1, -1).reshape(count, nodes, -1)
        mask = valid[:, None].expand(-1, candidates, -1).reshape(count, nodes)
        for layer in self.layers:
            query = layer(query, image, mask)
        with torch.autocast(device_type=boxes.device.type, enabled=False):
            q = F.normalize(self.query_match(query.float()), dim=-1)
            k = F.normalize(self.pixel_match(image.float()), dim=-1)
            logits = (q @ k.transpose(1, 2)) * self.logit_scale.float().clamp(max=math.log(100)).exp()
            query_offsets = self.query_offset(query.float()).reshape(count, nodes, 2, self.offset_rank)
            pixel_offsets = self.pixel_offset(image.float()).reshape(count, height * width, 2, self.offset_rank)
            peak_scores, indices = logits.topk(min(self.topk, height * width), dim=-1)
            offsets = offsets_at(query_offsets, pixel_offsets, indices)
            bin_xy = torch.stack((indices % width, indices // width), -1).float()
            hypotheses = (bin_xy + .5 + offsets) / boxes.new_tensor([width, height])
            distribution = logits.softmax(-1)
            entropy = -(distribution * distribution.clamp_min(1e-8).log()).sum(-1) / math.log(height * width)
            gap = peak_scores[..., 0] - peak_scores[..., min(1, peak_scores.shape[-1] - 1)]
            reliability = self.reliability(torch.cat((query.float(), entropy[..., None], gap[..., None]), -1)).squeeze(-1)
            canonical = coordinates[:, None].expand(-1, candidates, -1, -1).reshape(count, nodes, 2)
            fit = robust_projective_match(canonical, hypotheses, peak_scores, reliability, mask, (height, width), self.iterations)
            transform = torch.eye(3, device=boxes.device).expand(count, -1, -1).clone()
            transform[:, 0, 0], transform[:, 1, 1] = extent[:, 0], extent[:, 1]
            transform[:, :2, 2] = flat_boxes[:, :2]
            pixel_homography = transform @ fit['homography']
            quad_uv = boxes.new_tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]).expand(count, -1, -1)
            pooled_query = (query.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            quality = self.candidate_quality(torch.cat((pooled_query, feature.float().mean(1)), -1)).squeeze(-1)
            result = {
                **fit, 'homography': pixel_homography, 'quads': project_points(pixel_homography, quad_uv),
                'quality_logits': quality, 'logits': logits, 'query_offsets': query_offsets, 'pixel_offsets': pixel_offsets,
                'reliability_logits': reliability, 'spatial_size': (height, width),
                'match_points': flat_boxes[:, None, :2] + fit['match_points_relative'] * extent[:, None],
                'match_confidence': reliability.sigmoid() * distribution.amax(-1) * mask,
                'boxes': flat_boxes,
            }
        return {name: value.reshape(batch, candidates, *value.shape[1:]) if torch.is_tensor(value) else value
                for name, value in result.items()}
