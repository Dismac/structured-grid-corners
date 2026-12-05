from __future__ import annotations

import math

import torch
import torch.nn.functional as functional


def validate_specs(specs: torch.Tensor) -> None:
    if specs.ndim != 2 or specs.shape[1] != 2:
        raise ValueError("specs must have shape [batch, 2], in inner-corner [rows, cols] order")
    if bool((specs < 2).any()):
        raise ValueError("At least two inner-corner rows and columns are required")


def make_grid(specs: torch.Tensor, dtype=torch.float32):
    validate_specs(specs)
    counts = specs.prod(dim=1)
    max_points = int(counts.max())
    coordinates = torch.zeros((len(specs), max_points, 2), device=specs.device, dtype=dtype)
    indices = torch.zeros_like(coordinates)
    valid = torch.zeros((len(specs), max_points), device=specs.device, dtype=torch.bool)
    for sample_index, (rows, cols) in enumerate(specs.tolist()):
        row_index, col_index = torch.meshgrid(
            torch.arange(rows, device=specs.device),
            torch.arange(cols, device=specs.device),
            indexing="ij",
        )
        count = rows * cols
        coordinates[sample_index, :count, 0] = col_index.flatten() / (cols - 1)
        coordinates[sample_index, :count, 1] = row_index.flatten() / (rows - 1)
        indices[sample_index, :count] = torch.stack((row_index, col_index), dim=-1).reshape(-1, 2)
        valid[sample_index, :count] = True
    return coordinates, indices, valid


def quad_from_points(points: torch.Tensor, specs: torch.Tensor) -> torch.Tensor:
    quads = []
    for sample_index, (rows, cols) in enumerate(specs.tolist()):
        indices = [0, cols - 1, (rows - 1) * cols, rows * cols - 1]
        quads.append(points[sample_index, indices])
    return torch.stack(quads)


def homography_from_quad(quad: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=quad.device.type, enabled=False):
        quad = quad.float()
        height_width = image_sizes.float()
        scale = torch.stack((height_width[:, 1], height_width[:, 0]), dim=-1).clamp_min(1)
        destination = quad / scale[:, None, :]
        source = quad.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
        source = source.unsqueeze(0).expand(len(quad), -1, -1)
        source_x, source_y = source.unbind(-1)
        target_x, target_y = destination.unbind(-1)
        zeros, ones = torch.zeros_like(source_x), torch.ones_like(source_x)
        first = torch.stack(
            (source_x, source_y, ones, zeros, zeros, zeros, -target_x * source_x, -target_x * source_y), -1
        )
        second = torch.stack(
            (zeros, zeros, zeros, source_x, source_y, ones, -target_y * source_x, -target_y * source_y), -1
        )
        matrix = torch.stack((first, second), dim=2).reshape(-1, 8, 8)
        target = destination.reshape(-1, 8, 1)
        identity = torch.eye(8, device=quad.device).expand(len(quad), -1, -1)
        normal = matrix.transpose(1, 2) @ matrix + 1e-6 * identity
        solution = torch.linalg.solve(normal, matrix.transpose(1, 2) @ target).squeeze(-1)
        homography = torch.cat((solution, ones[:, :1]), dim=-1).reshape(-1, 3, 3)
        image_scale = torch.diag_embed(torch.cat((scale, ones[:, :1]), dim=-1))
        return image_scale @ homography


def project_points(homography: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=points.device.type, enabled=False):
        original_shape = points.shape
        flat = points.float().reshape(len(points), -1, 2)
        homogeneous = functional.pad(flat, (0, 1), value=1)
        mapped = homogeneous @ homography.float().transpose(1, 2)
        denominator = mapped[..., 2:3]
        sign = torch.where(denominator >= 0, 1.0, -1.0)
        denominator = sign * denominator.abs().clamp_min(1e-4)
        return (mapped[..., :2] / denominator).reshape(original_shape)


def projective_domain_valid(homography, image_sizes=None):
    """Validate the whole unit board, rather than just an invertible matrix."""
    with torch.no_grad(), torch.autocast(device_type=homography.device.type, enabled=False):
        h = homography.float()
        uv = h.new_tensor([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
        mapped = uv[None] @ h.transpose(1, 2)
        z = mapped[..., 2]
        scale = z.abs().amax(1).clamp_min(1e-8)
        same_side = (z.amin(1) > .002*scale) | (z.amax(1) < -.002*scale)
        quad = project_points(h, uv[None, :, :2].expand(len(h), -1, -1))
        edge = quad.roll(-1, 1)-quad
        next_edge = edge.roll(-1, 1)
        cross = edge[..., 0]*next_edge[..., 1]-edge[..., 1]*next_edge[..., 0]
        convex = (cross > .01).all(1) | (cross < -.01).all(1)
        valid = same_side & convex & torch.isfinite(h).all((1, 2)) & torch.isfinite(quad).all((1, 2))
        if image_sizes is not None:
            size = image_sizes[:, [1, 0]].float()[:, None]
            valid &= ((quad >= -.25*size) & (quad <= 1.25*size)).all((1, 2))
        return valid


def stable_quad_homography(quad, fallback):
    """Exact four-point solve in float64; invalid proposals retain the input H."""
    with torch.autocast(device_type=quad.device.type, enabled=False):
        quad = quad.double()
        uv = quad.new_tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]).expand(len(quad), -1, -1)
        u, v = uv.unbind(-1)
        x, y = quad.unbind(-1)
        one, zero = torch.ones_like(u), torch.zeros_like(u)
        first = torch.stack((u, v, one, zero, zero, zero, -x*u, -x*v), -1)
        second = torch.stack((zero, zero, zero, u, v, one, -y*u, -y*v), -1)
        matrix = torch.stack((first, second), 2).reshape(-1, 8, 8)
        rhs = quad.reshape(-1, 8, 1)
        identity = torch.eye(8, dtype=torch.float64, device=quad.device)[None]
        finite = torch.isfinite(matrix).all((1, 2)) & torch.isfinite(rhs).all((1, 2))
        clean = torch.where(finite[:, None, None], matrix.detach(), identity)
        singular = torch.linalg.svdvals(clean)
        good = finite & (singular[:, -1] > singular[:, 0]*1e-12)
        matrix = torch.where(good[:, None, None], matrix, identity)
        rhs = torch.where(good[:, None, None], rhs, torch.zeros_like(rhs))
        solution = torch.linalg.solve(matrix, rhs).squeeze(-1)
        h = torch.cat((solution, torch.ones_like(solution[:, :1])), -1).reshape(-1, 3, 3).float()
        valid = good & projective_domain_valid(h)
        return torch.where(valid[:, None, None], h, fallback.float()), valid


def compose_grid_update(homography, delta, specs, image_sizes, cell_limit=.25):
    """Compose a bounded grid-cell correction; never refit the coarse pixel H.

    At zero correction the residual is identity, avoiding the old lossy
    coarse-H -> four-points -> ridge-H round trip.
    """
    with torch.autocast(device_type=homography.device.type, enabled=False):
        identity = torch.eye(3, device=homography.device).expand(len(homography), -1, -1)
        uv = homography.new_tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        step = (specs[:, [1, 0]].float()-1)[:, None]
        destination = uv[None] + cell_limit*delta.float()/step
        residual, solved = stable_quad_homography(destination, identity)
        proposal = homography.float() @ residual
        valid = solved & projective_domain_valid(proposal, image_sizes)
        return torch.where(valid[:, None, None], proposal, homography.float()), valid


def grid_axes(homography: torch.Tensor, coordinates: torch.Tensor, specs: torch.Tensor):
    points = project_points(homography, coordinates)
    col_shift = torch.zeros_like(coordinates)
    row_shift = torch.zeros_like(coordinates)
    col_shift[..., 0] = 1 / (specs[:, 1:2].float() - 1)
    row_shift[..., 1] = 1 / (specs[:, 0:1].float() - 1)
    col_axis = project_points(homography, coordinates + col_shift) - points
    row_axis = project_points(homography, coordinates + row_shift) - points
    col_length = col_axis.norm(dim=-1).clamp_min(1)
    row_length = row_axis.norm(dim=-1).clamp_min(1)
    return points, col_axis, row_axis, col_length, row_length


def geometry_encoding(points, coordinates, col_axis, row_axis, image_sizes):
    scale = torch.stack((image_sizes[:, 1], image_sizes[:, 0]), dim=-1).float()
    col_length = col_axis.norm(dim=-1, keepdim=True).clamp_min(1)
    row_length = row_axis.norm(dim=-1, keepdim=True).clamp_min(1)
    return torch.cat(
        (
            points / scale[:, None, :],
            coordinates,
            col_axis / col_length,
            row_axis / row_length,
            torch.log(col_length) / 5,
            torch.log(row_length) / 5,
        ),
        dim=-1,
    )


def sample_native(images: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    batch_size, channels, height, width = images.shape
    if positions.ndim != 5 or positions.shape[-1] != 2:
        raise ValueError("positions must be [batch, regions, patch_height, patch_width, 2]")
    region_count, patch_height, patch_width = positions.shape[1:4]
    normalized = positions.float().clone()
    normalized[..., 0] = 2 * (normalized[..., 0] + 0.5) / width - 1
    normalized[..., 1] = 2 * (normalized[..., 1] + 0.5) / height - 1
    normalized = normalized.reshape(batch_size, region_count * patch_height, patch_width, 2)
    sampled = functional.grid_sample(images.float(), normalized, align_corners=False, padding_mode="zeros")
    return sampled.reshape(batch_size, channels, region_count, patch_height, patch_width).permute(0, 2, 1, 3, 4)


def box_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    left_top = torch.maximum(first[..., :2], second[..., :2])
    right_bottom = torch.minimum(first[..., 2:], second[..., 2:])
    intersection = (right_bottom - left_top).clamp_min(0).prod(-1)
    first_area = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(-1)
    second_area = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(-1)
    return intersection / (first_area + second_area - intersection).clamp_min(1)


def jitter_boxes(boxes: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
    sizes = (boxes[:, 2:] - boxes[:, :2]).clamp_min(8)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    centers = centers + (torch.rand_like(centers) - 0.5) * sizes * 0.1
    sizes = sizes * (1.05 + torch.rand_like(sizes) * 0.25)
    result = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)
    limits = torch.stack((image_sizes[:, 1] - 1, image_sizes[:, 0] - 1), dim=-1)
    result[:, :2] = result[:, :2].clamp_min(0)
    result[:, 2:] = torch.minimum(result[:, 2:], limits)
    return result


def grid_permutations(rows: int, cols: int, device=None):
    indices = torch.arange(rows * cols, device=device).reshape(rows, cols)
    return torch.stack((indices.flatten(), indices.flip(0).flatten(), indices.flip(1).flatten(), indices.flip((0, 1)).flatten()))


def align_targets(prediction, target, valid_mask, specs):
    aligned, aligned_mask, permutations = [], [], []
    for sample_index, (rows, cols) in enumerate(specs.tolist()):
        count = rows * cols
        choices = grid_permutations(rows, cols, target.device)
        candidates = target[sample_index, :count][choices]
        masks = valid_mask[sample_index, :count][choices]
        distance = (candidates - prediction[sample_index, :count].detach()).square().sum(-1)
        scores = (distance * masks).sum(-1) / masks.sum(-1).clamp_min(1)
        best = scores.argmin()
        points = target[sample_index].clone()
        mask = valid_mask[sample_index].clone()
        points[:count] = candidates[best]
        mask[:count] = masks[best]
        aligned.append(points)
        aligned_mask.append(mask)
        permutations.append(choices[best])
    return torch.stack(aligned), torch.stack(aligned_mask), permutations


def pad_image_list(images: list[torch.Tensor], multiple: int = 16):
    height = math.ceil(max(image.shape[-2] for image in images) / multiple) * multiple
    width = math.ceil(max(image.shape[-1] for image in images) / multiple) * multiple
    padded = [functional.pad(image, (0, width - image.shape[-1], 0, height - image.shape[-2])) for image in images]
    return torch.stack(padded)
