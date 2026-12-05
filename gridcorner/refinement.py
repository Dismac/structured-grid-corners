"""Attention-conditioned image evidence and a coupled subpixel readout.

The network supplies positive observation weights and bounded prior strengths.
Coefficients of the coordinate solve come from measured image gradients and
the current projected grid, never a learned free coordinate/vector output.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _graph(specs, device):
    edges, triples = [], []
    for rows, cols in specs.tolist():
        e, t = [], []
        for row in range(rows):
            e.extend((row * cols + col, row * cols + col + 1) for col in range(cols - 1))
            t.extend((row * cols + col, row * cols + col + 1, row * cols + col + 2) for col in range(cols - 2))
        for col in range(cols):
            e.extend((row * cols + col, (row + 1) * cols + col) for row in range(rows - 1))
            t.extend((row * cols + col, (row + 1) * cols + col, (row + 2) * cols + col) for row in range(rows - 2))
        edges.append(e)
        triples.append(t)

    def padded(values, size):
        maximum = max(map(len, values))
        indices = torch.tensor([row + [(0,) * size] * (maximum - len(row)) for row in values], device=device, dtype=torch.long)
        if maximum == 0:
            indices = torch.empty(len(values), 0, size, dtype=torch.long, device=device)
        mask = torch.arange(maximum, device=device)[None] < torch.tensor(list(map(len, values)), device=device)[:, None]
        return indices, mask

    return (*padded(edges, 2), *padded(triples, 3))


def grid_constraint_matrices(points, homography, specs, point_mask):
    """Linearize collinearity and rectified steps about the current grid.

    Both residuals are homogeneous in the pixel corrections: zero correction
    always preserves the grid. Constraints are soft and do not force the final
    positions back onto a single homography.
    """
    batch, nodes, _ = points.shape
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.float()
        h = homography.double()
        finite_h = torch.isfinite(h).all((1, 2))
        clean_h = torch.nan_to_num(h, nan=0., posinf=0., neginf=0.)
        geometry_valid = finite_h & (torch.linalg.det(clean_h.detach()).abs() > 1e-10)
        identity = torch.eye(3, dtype=torch.float64, device=points.device).expand(batch, -1, -1)
        inverse = torch.linalg.inv(torch.where(geometry_valid[:, None, None], clean_h, identity))
        mapped = F.pad(points.double(), (0, 1), value=1) @ inverse.transpose(1, 2)
        z = mapped[..., 2]
        good_z = z.detach().abs() > 1e-8
        safe_z = torch.where(good_z, z, torch.ones_like(z))
        # Jacobian of H^-1, followed by conversion to grid-cell coordinates.
        numerator = inverse[:, None, :2, :2] * safe_z[..., None, None]
        numerator = numerator - mapped[..., :2, None] * inverse[:, None, 2:3, :2]
        jacobian = numerator / safe_z[..., None, None].square()
        cell_scale = (specs[:, [1, 0]].float() - 1)[:, None, :, None]
        jacobian = (jacobian * cell_scale).float()
        good_j = torch.isfinite(jacobian).all((-1, -2)) & (jacobian.detach().abs().amax((-1, -2)) < 1e4)
        node_valid = point_mask & good_z & good_j & geometry_valid[:, None] & torch.isfinite(points).all(-1)
        jacobian = torch.where(node_valid[..., None, None], jacobian, torch.zeros_like(jacobian))
        safe_points = torch.nan_to_num(points, nan=0., posinf=0., neginf=0.)
        edge, edge_mask, triple, triple_mask = _graph(specs, points.device)
        sample = torch.arange(batch, device=points.device)[:, None]
        coordinate_axis = torch.arange(2, device=points.device)

        left, right = edge.unbind(-1)
        pair_valid = edge_mask & node_valid[sample, left] & node_valid[sample, right]
        distance = (safe_points[sample, right] - safe_points[sample, left]).norm(dim=-1).clamp(1, 1000)
        first = jacobian[sample, left] * distance[..., None, None] * pair_valid[..., None, None]
        second = -jacobian[sample, right] * distance[..., None, None] * pair_valid[..., None, None]
        steps = points.new_zeros(batch, edge.shape[1], 2, nodes * 2)
        left_index = (left[..., None] * 2 + coordinate_axis)[:, :, None].expand(-1, -1, 2, -1)
        right_index = (right[..., None] * 2 + coordinate_axis)[:, :, None].expand(-1, -1, 2, -1)
        steps = steps.scatter_add(3, left_index, first).scatter_add(3, right_index, second).flatten(1, 2)

        a, b, c = triple.unbind(-1)
        triple_valid = triple_mask & node_valid[sample, a] & node_valid[sample, b] & node_valid[sample, c]
        first_vector = safe_points[sample, b] - safe_points[sample, a]
        second_vector = safe_points[sample, c] - safe_points[sample, b]
        first_length = first_vector.norm(dim=-1).clamp_min(1e-3)
        second_length = second_vector.norm(dim=-1).clamp_min(1e-3)
        tangent = F.normalize(first_vector + second_vector, dim=-1)
        normal = torch.stack((-tangent[..., 1], tangent[..., 0]), -1)
        mean_length = (first_length + second_length) / 2
        coeff_a = (mean_length / first_length).clamp_max(100) * triple_valid
        coeff_c = (mean_length / second_length).clamp_max(100) * triple_valid
        collinear = points.new_zeros(batch, triple.shape[1], nodes * 2)
        for index, coefficient in ((a, coeff_a), (b, -coeff_a - coeff_c), (c, coeff_c)):
            location = index[..., None] * 2 + coordinate_axis
            collinear = collinear.scatter_add(2, location, coefficient[..., None] * normal)
        return collinear, steps, geometry_valid


def solve_grid_refinement(points, positions, gradients, evidence_logits, prior_strength,
                          specs, point_mask, homography, radius, image_sizes,
                          gradient_scale=.05, collinear_weight=.1, step_weight=.05, evidence=None):
    """Solve a positive-definite 2N system, then apply ONE image-wide damping.

    E(d) = sum w [g^T(d - (x-p))]^2 + sum lambda |d|^2
           + mu_col |C d|^2 + mu_step |S d|^2.
    Damping along the joint solution preserves descent of this frozen quadratic;
    it is not an exact box-constrained QP or an independent coordinate clamp.
    """
    with torch.autocast(device_type=points.device.type, enabled=False):
        points, positions, gradients = points.float(), positions.float(), gradients.float()
        batch, nodes, _ = points.shape
        limit = image_sizes[:, [1, 0]].float()[:, None, None] - 1
        valid_observations = (positions >= 0).all(-1) & (positions <= limit).all(-1)
        valid_observations &= torch.isfinite(positions).all(-1) & torch.isfinite(gradients).all(-1)
        valid_observations &= point_mask[..., None]
        logits = torch.nan_to_num(evidence_logits.float(), nan=0., posinf=30., neginf=-30.)
        weights = logits.masked_fill(~valid_observations, -1e4).softmax(-1) * valid_observations
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        g = torch.where(valid_observations[..., None], gradients / gradient_scale, torch.zeros_like(gradients))
        displacement = torch.nan_to_num(positions - points[..., None, :], nan=0., posinf=0., neginf=0.)
        displacement = torch.where(valid_observations[..., None], displacement, torch.zeros_like(displacement))
        information = torch.einsum('bnk,bnki,bnkj->bnij', weights, g, g)
        residual_position = (g * displacement).sum(-1)
        vector = torch.einsum('bnk,bnki,bnk->bni', weights, g, residual_position)
        prior = prior_strength.float() * point_mask + (~point_mask).float()
        if evidence is not None:
            # Scale both terms of the same observation quadratic. Neutral probability .5 gives one.
            precision=.03+1.94*evidence['local_probability']
            information=information*precision[...,None,None]
            vector=vector*precision[...,None]
            prior=torch.where(point_mask,prior*(.03+1.94*evidence['grid_probability'][:,None]),prior)
        local = information + prior[..., None, None] * torch.eye(2, device=points.device)
        node_identity = torch.eye(nodes, device=points.device)
        system = torch.einsum('bnij,nm->bnimj', local, node_identity).reshape(batch, nodes * 2, nodes * 2)
        collinear, steps, geometry_valid = grid_constraint_matrices(points, homography, specs, point_mask)
        system = system + collinear_weight * (collinear.transpose(1, 2) @ collinear)
        system = system + step_weight * (steps.transpose(1, 2) @ steps)
        system = ((system.double() + system.double().transpose(1, 2)) * .5)
        rhs = vector.flatten(1).double()
        finite = torch.isfinite(system).all((1, 2)) & torch.isfinite(rhs).all(1)
        identity = torch.eye(nodes * 2, dtype=torch.float64, device=points.device).expand(batch, -1, -1)
        safe_system = torch.where(finite[:, None, None], system, identity)
        # Inspect a detached factorization, then replace invalid systems before
        # the differentiable one. A failed Cholesky must never enter backward.
        _, info = torch.linalg.cholesky_ex(safe_system.detach())
        solver_valid = finite & (info == 0)
        safe_system = torch.where(solver_valid[:, None, None], safe_system, identity)
        safe_rhs = torch.where(solver_valid[:, None], rhs, torch.zeros_like(rhs))
        factor = torch.linalg.cholesky(safe_system)
        solution = torch.cholesky_solve(safe_rhs[..., None], factor).squeeze(-1).float().reshape(batch, nodes, 2)
        solution = solution * point_mask[..., None]
        ratio = (solution.abs() / radius.float().clamp_min(1e-3)[..., None]).amax((1, 2))
        damping = torch.minimum(torch.ones_like(ratio), 1 / ratio.clamp_min(1))
        offsets = solution * damping[:, None, None]
        flat = offsets.flatten(1).double()
        energy_change = ((flat[:, None] @ safe_system @ flat[..., None]).flatten() - 2 * (flat * safe_rhs).sum(-1)).float()
        trace = information.diagonal(dim1=-2, dim2=-1).sum(-1)
        support = trace / (trace + 2 * prior).clamp_min(1e-8)
        return {
            'offsets': offsets, 'evidence_weights': weights, 'evidence_logits': logits,
            'valid_observations': valid_observations, 'observation_positions': positions,
            'gradients': gradients, 'prior_strength': prior, 'image_information': information,
            'image_support': support * point_mask, 'solver_valid': solver_valid,
            'geometry_valid': geometry_valid, 'step_scale': damping, 'energy_change': energy_change,
        }


class GeometryRefiner(nn.Module):
    def __init__(self, dimension, prior_min=.001, prior_max=.25, prior_init=.02,
                 gradient_scale=.05, collinear_weight=.1, step_weight=.05):
        super().__init__()
        self.prior_min, self.prior_max = prior_min, prior_max
        self.gradient_scale = gradient_scale
        self.collinear_weight, self.step_weight = collinear_weight, step_weight
        self.pixel_key = nn.Sequential(nn.Linear(16, 16), nn.SiLU())
        self.position_key = nn.Linear(2, 16, bias=False)
        self.modality = nn.Embedding(3, 16)
        nn.init.normal_(self.modality.weight, std=.02)
        self.attention_query = nn.Linear(dimension, 16)
        self.pixel_bias = nn.Linear(16, 1)
        nn.init.zeros_(self.attention_query.weight)
        nn.init.zeros_(self.attention_query.bias)
        nn.init.zeros_(self.pixel_bias.weight)
        nn.init.zeros_(self.pixel_bias.bias)
        self.prior_head = nn.Linear(dimension, 1)
        nn.init.zeros_(self.prior_head.weight)
        fraction = (prior_init - prior_min) / (prior_max - prior_min)
        nn.init.constant_(self.prior_head.bias, math.log(fraction / (1 - fraction)))

    def forward(self, points, positions, patch_maps, patch_values, tokens,
                specs, point_mask, homography, radius, image_sizes,evidence=None):
        with torch.autocast(device_type=points.device.type, enabled=False):
            batch, nodes, _ = points.shape
            query = self.attention_query(tokens.float())
            all_logits, all_positions, all_gradients = [], [], []
            for modality, (location, feature, value) in enumerate(zip(positions, patch_maps, patch_values)):
                location = location.float().reshape(batch, nodes, -1, 2)
                feature = feature.float().flatten(3).transpose(2, 3)
                relative = ((location - points[..., None, :]) / radius[..., None, None].clamp_min(1)).clamp(-8, 8)
                key = self.pixel_key(feature) + self.position_key(relative) + self.modality.weight[modality]
                score = (key * query[..., None, :]).sum(-1) / 4 + self.pixel_bias(key).squeeze(-1)
                all_logits.append(score)
                all_positions.append(location)
                all_gradients.append(value[:, :, 1:].float().flatten(3).transpose(2, 3))
            prior_logits = self.prior_head(tokens.float()).squeeze(-1)
            prior = self.prior_min + (self.prior_max - self.prior_min) * prior_logits.sigmoid()
            result = solve_grid_refinement(points, torch.cat(all_positions, 2), torch.cat(all_gradients, 2),
                                           torch.cat(all_logits, 2), prior, specs, point_mask, homography, radius,
                                           image_sizes, self.gradient_scale, self.collinear_weight, self.step_weight,evidence)
            result['prior_logits'] = prior_logits
            return result
