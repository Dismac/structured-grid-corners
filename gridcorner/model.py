from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional

from .coarse import GridQueryMatcher
from .heatmap import decode_heatmaps
from .board_grid import decode_board_proposals
from .line_grid import decode_line_grid
from .board_head import (BoardCandidateScorer, select_hypothesis, ground_truth_boards,
                         hard_negative_candidates, final_extent_consistency)
from .refinement import GeometryRefiner
from .geometry import (
    geometry_encoding,
    grid_axes,
    homography_from_quad,
    jitter_boxes,
    make_grid,
    project_points,
    quad_from_points,
    sample_native,
    compose_grid_update,
    stable_quad_homography,
    box_iou,
)


@dataclass
class ModelConfig:
    feature_channels: int = 32
    token_dim: int = 64
    attention_heads: int = 2
    backbone_max_side: int = 1280
    point_patch_size: int = 21
    line_patch_width: int = 5
    line_patch_length: int = 41
    max_offset_px: float = 10.0
    roi_candidates_per_level: int = 2
    coarse_head: str = "heatmap_grid"
    heatmap_sigma: float = 1.0
    heatmap_peak_threshold: float = .05
    heatmap_max_peaks: int = 256
    heatmap_seed_cells: int = 24
    heatmap_fit_iterations: int = 3
    heatmap_min_support: float = .25
    heatmap_roi_loss_weight: float = .1
    grid_update_cell_limit: float = .25
    board_aware: bool = True
    board_gate_floor: float = .15
    board_mask_reject_threshold: float = .05
    board_hypotheses: int = 8
    board_preselection_limit: int = 64
    board_refit_limit: int = 16
    board_allow_stride_two: bool = True
    board_dedup_radius: float = .38
    board_mask_score_weight: float = 1.0
    board_rank_score_weight: float = .25
    board_ambiguity_margin: float = .02
    board_origin_separation: float = .5
    board_min_extent_iou: float = .2
    board_final_iou_drop: float = .15
    board_mask_loss_weight: float = .5
    board_candidate_loss_weight: float = .25
    board_origin_search: bool = False
    board_origin_radius: int = 1
    board_origin_diversity: float = .3
    board_origin_rank_chunk: int = 32
    line_aware: bool = False
    line_score_weight: float = .8
    line_intersection_weight: float = .5
    line_min_axis_score: float = .025
    line_recovery_target: float = .65
    line_weak_peak_floor: float = .005
    line_weak_support: float = .08
    line_intersection_threshold: float = .65
    line_map_loss_weight: float = .35
    line_direction_loss_weight: float = .1
    line_peak_recall_weight: float = .2
    coarse_roi_size: int = 32
    coarse_roi_max_size: int = 64
    coarse_samples_per_cell: int = 4
    coarse_roi_samples_per_bin: int = 2
    coarse_roi_margin: float = 0.1
    coarse_match_layers: int = 2
    coarse_match_topk: int = 3
    coarse_fit_iterations: int = 2
    refinement_head: str = "geometry"
    refinement_prior_min: float = .001
    refinement_prior_max: float = .25
    refinement_prior_init: float = .02
    refinement_gradient_scale: float = .05
    refinement_collinear_weight: float = .1
    refinement_step_weight: float = .05
    refinement_weight_sigma: float = 1.5
    refinement_weight_loss: float = .05
    refinement_prior_loss: float = .01

    topology_aware: bool = False
    evidence_aware: bool = False
    topology_neighbors: int = 8
    topology_edge_threshold: float = .55
    topology_score_weight: float = .60
    topology_quota: int = 8
    topology_loss_weight: float = .35
    evidence_loss_weight: float = .15

    def __post_init__(self):
        if self.topology_aware and not self.board_origin_search:
            raise ValueError('topology_aware requires board_origin_search')
        if self.evidence_aware and not (self.board_aware and self.refinement_head == 'geometry'):
            raise ValueError('evidence_aware requires board-aware geometry refinement')
        if min(self.topology_neighbors,self.topology_quota)<1 or not 0 < self.topology_edge_threshold <= 1:
            raise ValueError('Invalid topology graph settings')
        if min(self.topology_score_weight,self.topology_loss_weight,self.evidence_loss_weight)<0:
            raise ValueError('Topology and evidence weights must be nonnegative')
        if self.board_origin_search and not self.line_aware:
            raise ValueError('board_origin_search requires line_aware')
        if not 1 <= self.board_origin_radius <= 2 or not 0 < self.board_origin_diversity < .5 or self.board_origin_rank_chunk < 1:
            raise ValueError('Invalid post-refinement origin search configuration')
        if self.line_aware and not self.board_aware:
            raise ValueError('line_aware requires board_aware')
        if not 0 < self.line_weak_peak_floor <= self.heatmap_peak_threshold or not 0 < self.line_recovery_target <= 1:
            raise ValueError('Invalid weak peak recovery configuration')
        if not 0 <= self.line_min_axis_score < 1 or not 0 <= self.line_weak_support <= 1 or not 0 < self.line_intersection_threshold <= 1:
            raise ValueError('Invalid line evidence thresholds')
        if min(self.line_score_weight,self.line_intersection_weight,self.line_map_loss_weight,
               self.line_direction_loss_weight,self.line_peak_recall_weight)<0:
            raise ValueError('Line weights must be nonnegative')
        if self.board_aware and self.coarse_head != 'heatmap_grid':
            raise ValueError('board_aware requires heatmap_grid')
        if not 0 < self.board_gate_floor <= 1 or not 0 <= self.board_mask_reject_threshold < 1:
            raise ValueError('Invalid board gating configuration')
        if not 0 < self.board_dedup_radius < .5 or min(self.board_hypotheses,self.board_preselection_limit,self.board_refit_limit)<1:
            raise ValueError('Invalid board hypothesis configuration')
        if self.board_hypotheses>self.board_refit_limit or self.board_refit_limit>self.board_preselection_limit:
            raise ValueError('Require board_hypotheses <= board_refit_limit <= board_preselection_limit')
        if not 0 <= self.board_min_extent_iou <= 1 or not 0 <= self.board_final_iou_drop <= 1:
            raise ValueError('Invalid board extent checks')
        if min(self.board_mask_score_weight,self.board_rank_score_weight,self.board_ambiguity_margin,
               self.board_origin_separation,self.board_mask_loss_weight,self.board_candidate_loss_weight)<0:
            raise ValueError('Invalid board score/loss weights')
        if self.feature_channels % 4 or self.token_dim % self.attention_heads:
            raise ValueError("Feature channels must be divisible by 4 and token dim by attention heads")
        if self.point_patch_size < 9 or self.point_patch_size % 2 != 1:
            raise ValueError("point_patch_size must be odd and >= 9")
        if self.roi_candidates_per_level < 1 or self.max_offset_px <= 0:
            raise ValueError("Invalid ROI count or max offset")
        if self.coarse_head not in ("legacy", "grid_match", "heatmap_grid"):
            raise ValueError("coarse_head must be legacy, grid_match or heatmap_grid")
        if self.heatmap_sigma <= 0 or not 0 < self.heatmap_peak_threshold < 1 or self.heatmap_max_peaks < 4:
            raise ValueError("Invalid heatmap shape/peak configuration")
        if min(self.heatmap_seed_cells, self.heatmap_fit_iterations) < 1 or not 0 < self.heatmap_min_support <= 1:
            raise ValueError("Invalid heatmap grid reconstruction configuration")
        if self.heatmap_roi_loss_weight <= 0 or not 0 < self.grid_update_cell_limit <= .4:
            raise ValueError("Invalid heatmap ROI weight or grid update bound")
        if self.coarse_head == "grid_match" and self.token_dim % 4:
            raise ValueError("Grid matching token_dim must be divisible by 4")
        if not 8 <= self.coarse_roi_size <= self.coarse_roi_max_size or self.coarse_roi_max_size > 128:
            raise ValueError("Require 8 <= coarse_roi_size <= coarse_roi_max_size <= 128")
        if min(self.coarse_samples_per_cell, self.coarse_roi_samples_per_bin, self.coarse_match_layers,
               self.coarse_match_topk, self.coarse_fit_iterations) < 1 or not 0 <= self.coarse_roi_margin <= .5:
            raise ValueError("Invalid coarse matching configuration")
        if self.refinement_head not in ("mlp", "geometry"):
            raise ValueError("refinement_head must be mlp or geometry")
        if not 0 < self.refinement_prior_min < self.refinement_prior_init < self.refinement_prior_max:
            raise ValueError("Require 0 < refinement_prior_min < refinement_prior_init < refinement_prior_max")
        if min(self.refinement_gradient_scale, self.refinement_weight_sigma) <= 0 or min(
                self.refinement_collinear_weight, self.refinement_step_weight,
                self.refinement_weight_loss, self.refinement_prior_loss) < 0:
            raise ValueError("Invalid geometric refinement parameters")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        # Checkpoints predating this field contain the original 8x8 MLP head.
        value = dict(value)
        value.setdefault("coarse_head", "legacy")
        value.setdefault("refinement_head", "mlp")
        # Old checkpoints keep their exact old architecture. Migration to v0.4
        # is explicit through --init-checkpoint, never silent random heads.
        value.setdefault('board_aware', False)
        value.setdefault('line_aware', False)
        value.setdefault('board_origin_search', False)
        return cls(**value)


class ConvNorm(nn.Sequential):
    def __init__(self, input_channels, output_channels, stride=1):
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(4, output_channels),
            nn.SiLU(),
        )


class SeparableBlock(nn.Sequential):
    def __init__(self, input_channels, output_channels, stride=1):
        super().__init__(
            nn.Conv2d(input_channels, input_channels, 3, stride=stride, padding=1, groups=input_channels, bias=False),
            nn.Conv2d(input_channels, output_channels, 1, bias=False),
            nn.GroupNorm(4, output_channels),
            nn.SiLU(),
        )


class FeaturePyramid(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = ConvNorm(3, 16, stride=2)
        self.stage4 = nn.Sequential(SeparableBlock(16, 32, 2), SeparableBlock(32, 32))
        self.stage8 = nn.Sequential(SeparableBlock(32, 64, 2), SeparableBlock(64, 64))
        self.stage16 = nn.Sequential(SeparableBlock(64, 96, 2), SeparableBlock(96, 96))
        self.laterals = nn.ModuleList(nn.Conv2d(count, channels, 1) for count in (32, 64, 96))
        self.outputs = nn.ModuleList(SeparableBlock(channels, channels) for _ in range(3))

    def forward(self, images):
        level4 = self.stage4(self.stem(images))
        level8 = self.stage8(level4)
        level16 = self.stage16(level8)
        pyramid = [layer(feature) for layer, feature in zip(self.laterals, (level4, level8, level16))]
        pyramid[1] = pyramid[1] + functional.interpolate(pyramid[2], size=pyramid[1].shape[-2:], mode="nearest")
        pyramid[0] = pyramid[0] + functional.interpolate(pyramid[1], size=pyramid[0].shape[-2:], mode="nearest")
        return [layer(feature) for layer, feature in zip(self.outputs, pyramid)]


class AttentionBlock(nn.Module):
    def __init__(self, dimension, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dimension)
        self.feed_forward = nn.Sequential(nn.Linear(dimension, dimension * 2), nn.GELU(), nn.Linear(dimension * 2, dimension))

    def forward(self, tokens, valid, reliability=None):
        normalized = self.norm1(tokens)
        key_mask=~valid
        if reliability is not None:
            key_mask=reliability.float().clamp_min(.02).log().masked_fill(~valid,float('-inf')).to(normalized.dtype)
        attended = self.attention(normalized, normalized, normalized, key_padding_mask=key_mask, need_weights=False)[0]
        tokens = tokens + attended
        tokens = tokens + self.feed_forward(self.norm2(tokens))
        return tokens * valid[..., None]


class PatchDescriptor(nn.Module):
    def __init__(self, input_channels, output_dim, pooled_shape):
        super().__init__()
        self.network = nn.Sequential(ConvNorm(input_channels, 16), SeparableBlock(16, 16))
        self.pool = nn.AdaptiveAvgPool2d(pooled_shape)
        self.projection = nn.Linear(16 * pooled_shape[0] * pooled_shape[1], output_dim)

    def encode(self, patches):
        batch_size, count, channels, height, width = patches.shape
        features = self.network(patches.reshape(batch_size * count, channels, height, width))
        return features.reshape(batch_size, count, -1, height, width)

    def describe(self, features):
        batch_size, count, channels, height, width = features.shape
        features = features.reshape(batch_size * count, channels, height, width)
        descriptor = self.projection(self.pool(features).flatten(1))
        return descriptor.reshape(batch_size, count, -1)

    def forward(self, patches):
        return self.describe(self.encode(patches))


class GridCornerNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig(line_aware=True,board_origin_search=True,topology_aware=True,evidence_aware=True)
        channels, dimension = self.config.feature_channels, self.config.token_dim
        self.backbone = FeaturePyramid(channels)
        self.roi_head = nn.Sequential(SeparableBlock(channels, channels), nn.Conv2d(channels, 5, 1))
        nn.init.constant_(self.roi_head[-1].bias, 0)
        with torch.no_grad():
            self.roi_head[-1].bias[0] = -4
        if self.config.coarse_head == "legacy":
            self.quad_conv = SeparableBlock(channels, channels)
            self.quad_mlp = nn.Sequential(nn.Linear(channels * 8 * 8 + 2, 128), nn.SiLU(), nn.Linear(128, 9))
            nn.init.zeros_(self.quad_mlp[-1].weight)
            nn.init.zeros_(self.quad_mlp[-1].bias)
        elif self.config.coarse_head == "heatmap_grid":
            self.corner_heatmap_head = nn.Sequential(SeparableBlock(channels, channels), nn.Conv2d(channels, 3, 1))
            self.heatmap_roi_quality = nn.Sequential(nn.Linear(channels, 16), nn.SiLU(), nn.Linear(16, 1))
            with torch.no_grad():
                self.corner_heatmap_head[-1].bias[0] = -4.6
                self.corner_heatmap_head[-1].weight[1:] = 0
                self.corner_heatmap_head[-1].bias[1:] = 0
            if self.config.board_aware:
                self.board_mask_head=nn.Sequential(SeparableBlock(channels,channels),nn.Conv2d(channels,1,1))
                nn.init.zeros_(self.board_mask_head[-1].weight)
                nn.init.zeros_(self.board_mask_head[-1].bias)
                self.board_candidate_scorer=BoardCandidateScorer(channels)
                self.board_observation_embedding=nn.Embedding(2,dimension)
                nn.init.zeros_(self.board_observation_embedding.weight)
                if self.config.line_aware:
                    self.line_prior_head=nn.Sequential(SeparableBlock(channels,channels),nn.Conv2d(channels,6,1))
                    nn.init.zeros_(self.line_prior_head[-1].weight)
                    nn.init.zeros_(self.line_prior_head[-1].bias)
                    with torch.no_grad():self.line_prior_head[-1].bias[:2]=-2.
                    self.line_prior_projection=nn.Linear(6,dimension)
                    nn.init.zeros_(self.line_prior_projection.weight)
                    nn.init.zeros_(self.line_prior_projection.bias)
        else:
            self.roi_scale_gate = nn.Conv2d(channels * 3, 3, 1)
            nn.init.zeros_(self.roi_scale_gate.weight)
            nn.init.zeros_(self.roi_scale_gate.bias)
            self.grid_matcher = GridQueryMatcher(channels, dimension, self.config.attention_heads,
                                                 self.config.coarse_match_layers, self.config.coarse_match_topk,
                                                 self.config.coarse_fit_iterations)
        if self.config.topology_aware:
            from .topology import PeakTopology
            self.topology_head=PeakTopology(channels)
        if self.config.evidence_aware:
            from .evidence import EvidenceHead
            self.evidence_head=EvidenceHead(dimension)
        self.context_descriptor = PatchDescriptor(channels, dimension, (3, 3))
        self.structure_line_descriptor = PatchDescriptor(channels, dimension, (3, 4))
        self.geometry_embedding = nn.Sequential(nn.Linear(10, dimension), nn.SiLU(), nn.Linear(dimension, dimension))
        self.line_type_embedding = nn.Embedding(2, dimension)
        self.line_position_embedding = nn.Linear(2, dimension)
        self.board_projection = nn.Linear(channels, dimension)
        self.structure_attention = AttentionBlock(dimension, self.config.attention_heads)
        self.grid_update = nn.Sequential(nn.Linear(dimension, dimension), nn.SiLU(), nn.Linear(dimension, 8))
        nn.init.zeros_(self.grid_update[-1].weight)
        nn.init.zeros_(self.grid_update[-1].bias)
        self.point_descriptor = PatchDescriptor(3, 32, (5, 5))
        self.local_line_descriptor = PatchDescriptor(3, 16, (3, 5))
        self.local_geometry = nn.Sequential(nn.Linear(10, 16), nn.SiLU())
        self.structure_projection = nn.Linear(dimension, 16)
        self.fusion = nn.Sequential(nn.Linear(96, dimension), nn.LayerNorm(dimension), nn.SiLU())
        self.corner_attention = AttentionBlock(dimension, self.config.attention_heads)
        if self.config.refinement_head == "mlp":
            self.offset_head = nn.Sequential(nn.Linear(dimension, 32), nn.SiLU(), nn.Linear(32, 2))
            nn.init.zeros_(self.offset_head[-1].weight)
            nn.init.zeros_(self.offset_head[-1].bias)
        else:
            self.refiner = GeometryRefiner(dimension, self.config.refinement_prior_min,
                                          self.config.refinement_prior_max, self.config.refinement_prior_init,
                                          self.config.refinement_gradient_scale,
                                          self.config.refinement_collinear_weight, self.config.refinement_step_weight)
        self.quality_head = nn.Sequential(nn.Linear(dimension, 32), nn.SiLU(), nn.Linear(32, 1))
        kernel_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=torch.float32) / 32
        self.register_buffer("gradient_kernels", torch.stack((kernel_x, kernel_x.T))[:, None])

    def _grad3(self, gray):
        derivatives = functional.conv2d(functional.pad(gray, (1, 1, 1, 1), mode="replicate"), self.gradient_kernels)
        return torch.cat((gray, derivatives), dim=1)

    def _global_input(self, images):
        height, width = images.shape[-2:]
        maximum = self.config.backbone_max_side
        ratio = min(1.0, maximum / max(height, width)) if maximum else 1.0
        target_height = max(32, math.ceil(height * ratio / 16) * 16)
        target_width = max(32, math.ceil(width * ratio / 16) * 16)
        resized = functional.interpolate(images, size=(target_height, target_width), mode="bilinear", align_corners=False)
        scale = images.new_tensor([target_width / width, target_height / height])
        return self._grad3(resized), scale

    def _sample_pyramid(self, features, positions, global_scale, spacing=None):
        outputs = []
        for feature, stride in zip(features, (4, 8, 16)):
            feature_positions = ((positions.float() + 0.5) * global_scale - 0.5) / stride
            sampled = sample_native(feature.float(), feature_positions)
            outputs.append(sampled)
        stacked = torch.stack(outputs, dim=2)
        if spacing is None:
            return stacked.mean(dim=2)
        scaled_spacing = spacing.float().clamp_min(1) * global_scale.min()
        strides = scaled_spacing.new_tensor([4, 8, 16])
        log_ratio = torch.log2(scaled_spacing[..., None] / strides / 6)
        weights = functional.softmax(-log_ratio.square(), dim=-1)
        return (stacked * weights[..., None, None, None]).sum(dim=2)

    def _roi_features(self, features, boxes, global_scale, specs=None):
        if self.config.coarse_head == "grid_match":
            # A square sampling grid also covers boards rotated relative to the
            # image axes. Its density grows with board specification, up to a cap.
            side = max(self.config.coarse_roi_size, min(self.config.coarse_roi_max_size,
                       self.config.coarse_samples_per_cell * (int(specs.max()) + 1)))
            samples = self.config.coarse_roi_samples_per_bin
            axis = (torch.arange(side * samples, device=boxes.device) + .5) / (side * samples)
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            unit = torch.stack((xx, yy), -1)
            positions = boxes[..., None, None, :2] + unit * (boxes[..., None, None, 2:] - boxes[..., None, None, :2])
            batch, candidates = boxes.shape[:2]
            levels = []
            for feature, stride in zip(features, (4, 8, 16)):
                locations = ((positions.float() + .5) * global_scale - .5) / stride
                values = sample_native(feature.float(), locations)
                values = values.reshape(batch * candidates, feature.shape[1], side * samples, side * samples)
                levels.append(functional.avg_pool2d(values, samples, samples))
            weights = self.roi_scale_gate(torch.cat(levels, dim=1)).float().softmax(1)
            merged = sum(level.float() * weights[:, index:index + 1] for index, level in enumerate(levels))
            return merged.reshape(batch, candidates, -1, side, side)
        axis = ((torch.arange(16, device=boxes.device)+.5)/16 if self.config.coarse_head == "heatmap_grid"
                else torch.linspace(0, 1, 8, device=boxes.device))
        vertical, horizontal = torch.meshgrid(axis, axis, indexing="ij")
        unit = torch.stack((horizontal, vertical), dim=-1)
        positions = boxes[..., None, None, :2] + unit * (boxes[..., None, None, 2:] - boxes[..., None, None, :2])
        return self._sample_pyramid(features, positions, global_scale)

    def _expand_roi(self, boxes, image_sizes):
        extent = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1)
        lower = (boxes[..., :2] - extent * self.config.coarse_roi_margin).clamp_min(0)
        limit = image_sizes[:, [1, 0]].float()[:, None] - 1
        upper = torch.minimum(boxes[..., 2:] + extent * self.config.coarse_roi_margin, limit)
        return torch.cat((lower, upper), -1)

    @staticmethod
    def _select_match(matches, selected):
        sample = torch.arange(len(selected), device=selected.device)
        return {name: value[sample, selected] if torch.is_tensor(value) else value for name, value in matches.items()}

    def _decode_candidates(self, roi_maps, image_sizes, global_scale):
        candidates, scores = [], []
        batch_size = len(image_sizes)
        width_height = image_sizes[:, [1, 0]].float()
        for roi_map, stride in zip(roi_maps, (4, 8, 16)):
            raw = roi_map.float()
            height, width = raw.shape[-2:]
            probability = raw[:, :1].sigmoid()
            local_maximum = functional.max_pool2d(probability, 3, stride=1, padding=1)
            probability = probability * (probability == local_maximum)
            vertical, horizontal = torch.meshgrid(
                torch.arange(height, device=raw.device), torch.arange(width, device=raw.device), indexing="ij"
            )
            centers = torch.stack((horizontal, vertical), dim=-1).float() * stride
            centers = (centers + 0.5) / global_scale - 0.5
            inside = (centers[None] >= 0).all(-1) & (centers[None] < width_height[:, None, None]).all(-1)
            probability = probability[:, 0] * inside
            count = min(self.config.roi_candidates_per_level, height * width)
            selected_score, indices = probability.flatten(1).topk(count, dim=1)
            gathered = raw.flatten(2).transpose(1, 2).gather(1, indices[..., None].expand(-1, -1, 5))
            selected_center = centers.reshape(1, -1, 2).expand(batch_size, -1, -1).gather(
                1, indices[..., None].expand(-1, -1, 2)
            )
            center = selected_center + 0.5 * torch.tanh(gathered[..., 1:3]) * stride / global_scale
            size = gathered[..., 3:5].sigmoid() * width_height[:, None, :] * 1.4 + 8
            lower = (center - size / 2).clamp_min(0)
            upper = torch.minimum(center + size / 2, width_height[:, None, :] - 1)
            boxes = torch.cat((lower, upper), dim=-1)
            candidates.append(boxes)
            scores.append(selected_score)
        full_box = torch.cat((torch.zeros_like(width_height), width_height - 1), -1)[:, None]
        candidates.append(full_box)
        scores.append(torch.full((batch_size, 1), 0.03, device=full_box.device))
        return torch.cat(candidates, 1), torch.cat(scores, 1)

    def _predict_quads(self, roi_features, boxes, specs):
        batch_size, count, channels, height, width = roi_features.shape
        feature = self.quad_conv(roi_features.reshape(-1, channels, height, width)).flatten(1)
        specification = torch.log1p(specs.float())[:, None].expand(-1, count, -1).reshape(-1, 2) / 3
        with torch.autocast(device_type=feature.device.type, enabled=False):
            raw = self.quad_mlp(torch.cat((feature.float(), specification.float()), dim=-1)).reshape(batch_size, count, 9)
        unit = boxes.new_tensor([[0.12, 0.12], [0.88, 0.12], [0.12, 0.88], [0.88, 0.88]])
        relative_quad = unit + 0.65 * torch.tanh(raw[..., :8].reshape(batch_size, count, 4, 2))
        quad = boxes[..., None, :2] + relative_quad * (boxes[..., None, 2:] - boxes[..., None, :2]).clamp_min(8)
        return quad, raw[..., 8]

    def _context_positions(self, points, col_axis, row_axis):
        axis = torch.linspace(-0.45, 0.45, 5, device=points.device)
        vertical, horizontal = torch.meshgrid(axis, axis, indexing="ij")
        return (
            points[..., None, None, :]
            + horizontal[..., None] * col_axis[..., None, None, :]
            + vertical[..., None] * row_axis[..., None, None, :]
        )

    def _structure_lines(self, homography, specs):
        max_lines = int(specs.sum(-1).max())
        coordinates = torch.zeros(len(specs), max_lines, 3, 16, 2, device=homography.device)
        valid = torch.zeros(len(specs), max_lines, dtype=torch.bool, device=homography.device)
        types = torch.zeros(len(specs), max_lines, dtype=torch.long, device=homography.device)
        position_code = torch.zeros(len(specs), max_lines, 2, device=homography.device)
        long_axis = torch.linspace(0, 1, 16, device=homography.device)
        band = torch.linspace(-0.10, 0.10, 3, device=homography.device)
        for sample_index, (rows, cols) in enumerate(specs.tolist()):
            for row_index in range(rows):
                coordinates[sample_index, row_index, :, :, 0] = long_axis
                coordinates[sample_index, row_index, :, :, 1] = row_index / (rows - 1) + band[:, None] / (rows - 1)
                position_code[sample_index, row_index] = torch.tensor([row_index / (rows - 1), 0], device=homography.device)
            for col_index in range(cols):
                line_index = rows + col_index
                coordinates[sample_index, line_index, :, :, 0] = col_index / (cols - 1) + band[:, None] / (cols - 1)
                coordinates[sample_index, line_index, :, :, 1] = long_axis
                types[sample_index, line_index] = 1
                position_code[sample_index, line_index] = torch.tensor([col_index / (cols - 1), 1], device=homography.device)
            valid[sample_index, : rows + cols] = True
        return project_points(homography, coordinates), valid, types, position_code

    def _local_positions(self, points, col_axis, row_axis, spacing):
        patch_axis = torch.linspace(-1, 1, self.config.point_patch_size, device=points.device)
        vertical, horizontal = torch.meshgrid(patch_axis, patch_axis, indexing="ij")
        radius = torch.minimum(spacing * 0.4, spacing.new_tensor(self.config.max_offset_px)).clamp_min(1)
        offsets = torch.stack((horizontal, vertical), dim=-1)
        point_positions = points[..., None, None, :] + radius[..., None, None, None] * offsets
        line_length = torch.linspace(-0.85, 0.85, self.config.line_patch_length, device=points.device)
        line_width = torch.linspace(-1, 1, self.config.line_patch_width, device=points.device)
        line_width, line_length = torch.meshgrid(line_width, line_length, indexing="ij")
        row_tangent = functional.normalize(col_axis.float(), dim=-1)
        col_tangent = functional.normalize(row_axis.float(), dim=-1)
        row_normal = torch.stack((-row_tangent[..., 1], row_tangent[..., 0]), dim=-1)
        col_normal = torch.stack((-col_tangent[..., 1], col_tangent[..., 0]), dim=-1)
        strip_radius = (spacing * 0.1).clamp(1, 3)
        row_positions = (
            points[..., None, None, :]
            + line_length[..., None] * col_axis[..., None, None, :]
            + line_width[..., None] * row_normal[..., None, None, :] * strip_radius[..., None, None, None]
        )
        col_positions = (
            points[..., None, None, :]
            + line_length[..., None] * row_axis[..., None, None, :]
            + line_width[..., None] * col_normal[..., None, None, :] * strip_radius[..., None, None, None]
        )
        return point_positions, row_positions, col_positions, radius

    def forward(self, images, specs, image_sizes=None, targets=None, teacher_probability=0.0):
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("images must be float grayscale [batch, 1, height, width] in [0, 1]")
        if image_sizes is None:
            image_sizes = torch.tensor(images.shape[-2:], device=images.device)[None].repeat(len(images), 1)
        coordinates, indices, point_mask = make_grid(specs)
        global_input, global_scale = self._global_input(images)
        features = self.backbone(global_input)
        roi_maps = [self.roi_head(feature) for feature in features]
        boxes, candidate_scores = self._decode_candidates(roi_maps, image_sizes, global_scale)
        sampling_boxes = boxes if self.config.coarse_head == "legacy" else self._expand_roi(boxes, image_sizes)
        roi_features = self._roi_features(features, sampling_boxes, global_scale, specs)
        candidate_match = coarse_match = None
        heatmap_grid = heatmap_raw = None
        board_mask_logits = board_hypotheses = board_truth = board_aux_rank_logits = None
        line_raw=None
        auxiliary_graphs=[]
        if self.config.coarse_head == "legacy":
            candidate_quads, candidate_quality_logits = self._predict_quads(roi_features, boxes, specs)
            selected = (candidate_scores * candidate_quality_logits.sigmoid()).argmax(dim=1)
        elif self.config.coarse_head == "heatmap_grid":
            heatmap_raw = self.corner_heatmap_head(features[0])
            candidate_quality_logits = self.heatmap_roi_quality(roi_features.float().mean((-2, -1))).squeeze(-1)
            if self.config.board_aware:
                board_mask_logits=self.board_mask_head(features[0])
                if self.config.line_aware:
                    line_raw=self.line_prior_head(features[0])
                    board_hypotheses=decode_line_grid(heatmap_raw[:,:1],heatmap_raw[:,1:],board_mask_logits,
                        line_raw,global_input[:,:1],specs,image_sizes,global_scale,boxes,
                        candidate_scores*candidate_quality_logits.sigmoid(),self.config,
                        getattr(self,'topology_head',None),features[0])
                else:
                    board_hypotheses=decode_board_proposals(heatmap_raw[:,:1],heatmap_raw[:,1:],board_mask_logits,
                        specs,image_sizes,global_scale,boxes,candidate_scores*candidate_quality_logits.sigmoid(),self.config)
                if self.config.board_origin_search:
                    # Main-candidate scores only make a discrete selection.
                    # Auxiliary scorer supervision below retains gradients.
                    with torch.no_grad():
                        chunk=self.config.board_origin_rank_chunk
                        rank_logits=torch.cat([self.board_candidate_scorer(features[0],board_mask_logits,
                            board_hypotheses['homographies'][:,k:k+chunk],specs,image_sizes,global_scale)
                            for k in range(0,board_hypotheses['homographies'].shape[1],chunk)],dim=1)
                else:
                    rank_logits=self.board_candidate_scorer(features[0],board_mask_logits,board_hypotheses['homographies'],
                                                           specs,image_sizes,global_scale)
                heatmap_grid=select_hypothesis(board_hypotheses,rank_logits,specs,self.config)
                if self.training and targets is not None:
                    if self.config.topology_aware:
                        # Loss-only positive graph supplies relation labels even if NMS returns no peaks.
                        for i,(rows,cols) in enumerate(specs.tolist()):
                            gt=((targets['points'][i,:rows*cols].float()+.5)*global_scale-.5)/4
                            extent=image_sizes[i,[1,0]].float()*global_scale/4
                            support=targets.get('photometric_support',targets.get('visibility',targets['point_mask']))
                            eligible=torch.where(support[i,:len(gt)] & (gt>=0).all(1) & (gt<extent).all(1))[0]
                            perm=torch.randperm(len(eligible),device=images.device)
                            keep=eligible[perm[:max(4,int(.72*len(eligible)))]]
                            xy=(gt[keep]+torch.randn_like(gt[keep])*.15).clamp_min(0).minimum(extent-1e-4)
                            conf=sample_native(heatmap_raw[i:i+1,:1].detach().float().sigmoid(),xy[None,:,None,None]).flatten()
                            auxiliary_graphs.append(self.topology_head(features[0][i:i+1],xy,conf,
                                                                     rows,cols,extent,self.config.topology_neighbors))
                    board_truth=ground_truth_boards(targets,features[0].shape[-2:],global_scale)
                    aux_h=hard_negative_candidates(board_truth,specs)
                    # GT hypotheses are scored solely for auxiliary loss. They
                    # are NEVER appended to image-only inference hypotheses.
                    board_aux_rank_logits=self.board_candidate_scorer(features[0],board_mask_logits,aux_h,
                                                                     specs,image_sizes,global_scale)
            else:
                heatmap_grid = decode_heatmaps(heatmap_raw[:, :1], heatmap_raw[:, 1:], specs, image_sizes, global_scale,
                                          boxes, candidate_scores*candidate_quality_logits.sigmoid(),
                                          self.config.heatmap_peak_threshold, self.config.heatmap_max_peaks,
                                          self.config.heatmap_seed_cells, self.config.heatmap_fit_iterations,
                                          self.config.heatmap_min_support)
            quad_uv = boxes.new_tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]).expand(len(images), -1, -1)
            heatmap_quad = project_points(heatmap_grid['homography'], quad_uv)
            candidate_quads = heatmap_quad[:, None].expand(-1, boxes.shape[1], -1, -1)
            grid_box = torch.cat((heatmap_quad.amin(1), heatmap_quad.amax(1)), -1)
            selection = candidate_scores*candidate_quality_logits.sigmoid()*(.1+box_iou(boxes, grid_box[:, None]))
            selected = selection.argmax(1)
        else:
            candidate_match = self.grid_matcher(roi_features, sampling_boxes, specs, image_sizes)
            candidate_quads = candidate_match["quads"]
            candidate_quality_logits = candidate_match["quality_logits"]
            selection_scores = candidate_scores * candidate_quality_logits.sigmoid() * candidate_match["support"]
            selected = selection_scores.argmax(dim=1)
            selected = torch.where(candidate_match["fit_valid"].any(1), selected, torch.full_like(selected, boxes.shape[1] - 1))
            coarse_match = self._select_match(candidate_match, selected)
        sample_indices = torch.arange(len(images), device=images.device)
        chosen_boxes = sampling_boxes[sample_indices, selected]
        chosen_roi = roi_features[sample_indices, selected]
        coarse_quad = candidate_quads[sample_indices, selected]
        teacher_mask = torch.zeros(len(images), device=images.device, dtype=torch.bool)
        if self.training and targets is not None and teacher_probability > 0:
            teacher_mask = torch.rand(len(images), device=images.device) < teacher_probability
            teacher_boxes = jitter_boxes(targets["boxes"], image_sizes)
            if self.config.coarse_head == "grid_match":
                teacher_boxes = self._expand_roi(teacher_boxes[:, None], image_sizes)[:, 0]
            teacher_roi = self._roi_features(features, teacher_boxes[:, None], global_scale, specs)
            if self.config.coarse_head == "heatmap_grid":
                # The heatmap and reconstructed coarse H never use GT. Only
                # the existing downstream teacher initialization is replaced.
                teacher_quad_prediction = coarse_quad[:, None]
            elif self.config.coarse_head == "legacy":
                teacher_quad_prediction, _ = self._predict_quads(teacher_roi, teacher_boxes[:, None], specs)
            else:
                teacher_match = self._select_match(self.grid_matcher(teacher_roi, teacher_boxes[:, None], specs, image_sizes),
                                                   torch.zeros_like(selected))
                teacher_quad_prediction = teacher_match["quads"][:, None]
                coarse_match = {name: torch.where(teacher_mask.reshape(-1, *([1] * (value.ndim - 1))),
                                                  teacher_match[name], value) if torch.is_tensor(value) else value
                                for name, value in coarse_match.items()}
            chosen_boxes = torch.where(teacher_mask[:, None], teacher_boxes, chosen_boxes)
            chosen_roi = torch.where(teacher_mask[:, None, None, None], teacher_roi[:, 0], chosen_roi)
            coarse_quad = torch.where(teacher_mask[:, None, None], teacher_quad_prediction[:, 0], coarse_quad)
        coarse_homography = (heatmap_grid['homography'] if heatmap_grid is not None else
                             homography_from_quad(coarse_quad, image_sizes) if coarse_match is None else coarse_match["homography"])
        coarse_points = project_points(coarse_homography, coordinates)
        working_quad = coarse_quad
        if self.training and targets is not None and teacher_probability > 0:
            target_quad = quad_from_points(targets["points"], specs)
            quad_scale = (targets["boxes"][:, 2:] - targets["boxes"][:, :2]).clamp_min(8)
            target_quad = target_quad + torch.randn_like(target_quad) * quad_scale[:, None, :] * 0.015
            working_quad = torch.where(teacher_mask[:, None, None], target_quad, coarse_quad)
        working_homography = coarse_homography
        if self.training and targets is not None and teacher_probability > 0:
            teacher_h = (stable_quad_homography(working_quad, coarse_homography)[0] if heatmap_grid is not None
                         else homography_from_quad(working_quad, image_sizes))
            working_homography = torch.where(teacher_mask[:, None, None], teacher_h, coarse_homography)
        points, col_axis, row_axis, col_length, row_length = grid_axes(working_homography, coordinates, specs)
        spacing = torch.minimum(col_length, row_length).clamp(1, 10000)
        context = self._sample_pyramid(features, self._context_positions(points, col_axis, row_axis), global_scale, spacing)
        corner_tokens = self.context_descriptor(context)
        if line_raw is not None:
            positions=(((points.float()+.5)*global_scale-.5)/4)[:,:,None,None]
            line_values=sample_native(line_raw.float(),positions)[...,0,0]
            line_values=torch.cat((line_values[...,:2].sigmoid(),line_values[...,2:].tanh()),-1)
            corner_tokens=corner_tokens+self.line_prior_projection(line_values)
        if self.config.board_aware:
            observed=heatmap_grid['matched_mask'] & ~teacher_mask[:,None]
            corner_tokens=corner_tokens+self.board_observation_embedding(observed.long())
        geometry = geometry_encoding(points, coordinates, col_axis, row_axis, image_sizes)
        corner_tokens = corner_tokens + self.geometry_embedding(geometry)
        line_positions, line_mask, line_types, line_code = self._structure_lines(working_homography, specs)
        line_spacing = (spacing * point_mask).sum(1) / point_mask.sum(1).clamp_min(1)
        line_spacing = line_spacing[:, None].expand(-1, line_positions.shape[1])
        line_patches = self._sample_pyramid(features, line_positions, global_scale, line_spacing)
        line_tokens = self.structure_line_descriptor(line_patches)
        if line_raw is not None:
            positions=((line_positions.float()+.5)*global_scale-.5)/4
            values=sample_native(line_raw.float(),positions).mean((-2,-1))
            values=torch.cat((values[...,:2].sigmoid(),values[...,2:].tanh()),-1)
            line_tokens=line_tokens+self.line_prior_projection(values)
        line_tokens = line_tokens + self.line_type_embedding(line_types) + self.line_position_embedding(line_code)
        board_token = self.board_projection(chosen_roi.float().mean((-2, -1)))[:, None]
        structure_tokens = torch.cat((corner_tokens, line_tokens, board_token), dim=1)
        structure_mask = torch.cat((point_mask, line_mask, torch.ones(len(images), 1, device=images.device, dtype=torch.bool)), 1)
        structure_tokens = self.structure_attention(structure_tokens, structure_mask)
        with torch.autocast(device_type=images.device.type, enabled=False):
            quad_delta = torch.tanh(self.grid_update(structure_tokens[:, -1].float())).reshape(-1, 4, 2)
        box_extent = (chosen_boxes[:, 2:] - chosen_boxes[:, :2]).clamp_min(8)
        grid_update_valid = None
        if heatmap_grid is not None:
            homography, grid_update_valid = compose_grid_update(working_homography, quad_delta, specs, image_sizes,
                                                               self.config.grid_update_cell_limit)
            refined_quad = project_points(homography, quad_uv)
        else:
            refined_quad = working_quad + quad_delta * box_extent[:, None, :] * 0.15
            homography = homography_from_quad(refined_quad, image_sizes)
        points, col_axis, row_axis, col_length, row_length = grid_axes(homography, coordinates, specs)
        spacing = torch.minimum(col_length, row_length).clamp(1, 10000)
        point_positions, row_positions, col_positions, radius = self._local_positions(points, col_axis, row_axis, spacing)
        native = self._grad3(images.float())
        if self.config.refinement_head == "geometry":
            point_values = sample_native(native, point_positions)
            row_values = sample_native(native, row_positions)
            col_values = sample_native(native, col_positions)
            point_maps = self.point_descriptor.encode(point_values)
            row_maps = self.local_line_descriptor.encode(row_values)
            col_maps = self.local_line_descriptor.encode(col_values)
            point_features = self.point_descriptor.describe(point_maps)
            row_features = self.local_line_descriptor.describe(row_maps)
            col_features = self.local_line_descriptor.describe(col_maps)
        else:
            point_features = self.point_descriptor(sample_native(native, point_positions))
            row_features = self.local_line_descriptor(sample_native(native, row_positions))
            col_features = self.local_line_descriptor(sample_native(native, col_positions))
        geometry = self.local_geometry(geometry_encoding(points, coordinates, col_axis, row_axis, image_sizes))
        structure = self.structure_projection(structure_tokens[:, : coordinates.shape[1]])
        fused = self.fusion(torch.cat((point_features, row_features, col_features, geometry, structure), dim=-1))
        evidence=None
        if self.config.evidence_aware:
            evidence=self.evidence_head(point_features,row_features,col_features,structure_tokens[:,-1],heatmap_grid)
        fused = self.corner_attention(fused, point_mask, None if evidence is None else evidence['local_probability'])
        refinement = None
        if self.config.refinement_head == "geometry":
            refinement = self.refiner(points, (point_positions, row_positions, col_positions),
                                      (point_maps, row_maps, col_maps), (point_values, row_values, col_values),
                                      fused, specs, point_mask, homography, radius, image_sizes,evidence)
            refinement["weight_sigma"] = self.config.refinement_weight_sigma
            refinement["weight_loss_scale"] = self.config.refinement_weight_loss
            refinement["prior_loss_scale"] = self.config.refinement_prior_loss
            offsets = refinement["offsets"]
        else:
            with torch.autocast(device_type=images.device.type, enabled=False):
                offsets = torch.tanh(self.offset_head(fused.float())) * radius[..., None]
        final_points = points + offsets
        quality_logits = self.quality_head(fused).squeeze(-1)
        point_quality = quality_logits.sigmoid() * point_mask
        if heatmap_grid is not None:
            usable_grid=heatmap_grid.get('calibration_valid',heatmap_grid['fit_valid'])
            if self.config.board_aware:
                final_iou=final_extent_consistency(homography,board_mask_logits,specs,image_sizes,global_scale)
                extent_consistent=(final_iou>=self.config.board_min_extent_iou)&(final_iou>=heatmap_grid['mask_iou']-self.config.board_final_iou_drop)
                finite=torch.isfinite(final_points).all(-1)
                inside=(final_points>=0).all(-1)&(final_points<image_sizes[:,None,[1,0]]).all(-1)
                complete=((finite&inside)|~point_mask).all(1)
                usable_grid=usable_grid&extent_consistent&complete
                heatmap_grid['final_mask_iou']=final_iou
                heatmap_grid['final_extent_consistent']=extent_consistent
                heatmap_grid['calibration_valid']=usable_grid
            point_quality = point_quality * (usable_grid | teacher_mask)[:, None]
        if evidence is not None and not self.training:
            from .evidence import shared_grid_factor
            factor,valid_factor=shared_grid_factor(homography,coordinates,points,board_hypotheses,heatmap_grid,
                                                   evidence['local_probability'],point_mask)
            evidence.update(shared_grid_factor=factor,shared_factor_valid=valid_factor)
        return {
            "evidence": evidence,
            "grid_spacing":spacing,
            "auxiliary_graphs":auxiliary_graphs,
            "topology_loss_weight":self.config.topology_loss_weight,
            "evidence_loss_weight":self.config.evidence_loss_weight,
            "points": final_points,
            "point_mask": point_mask,
            "quality_logits": quality_logits,
            "point_quality": point_quality,
            "grid_points": points,
            "coarse_points": coarse_points,
            "quad": refined_quad,
            "coarse_quad": coarse_quad,
            "homography": homography,
            "offsets": offsets,
            "roi_boxes": chosen_boxes,
            "candidate_boxes": boxes,
            "candidate_quads": candidate_quads,
            "candidate_quality_logits": candidate_quality_logits,
            "candidate_scores": candidate_scores,
            "candidate_sampling_boxes": sampling_boxes,
            "candidate_fit_valid": None if candidate_match is None else candidate_match["fit_valid"],
            "coarse_match": coarse_match,
            "roi_maps": roi_maps,
            "global_scale": global_scale,
            "teacher_mask": teacher_mask,
            "refinement": refinement,
            "heatmap_grid": heatmap_grid,
            "corner_heatmap_logits": None if heatmap_raw is None else heatmap_raw[:, :1],
            "corner_heatmap_offsets": None if heatmap_raw is None else heatmap_raw[:, 1:],
            "heatmap_sigma": self.config.heatmap_sigma,
            "roi_loss_weight": self.config.heatmap_roi_loss_weight if heatmap_grid is not None else 1.,
            "grid_update_valid": grid_update_valid,
            'board_mask_logits':board_mask_logits,
            'board_hypotheses':board_hypotheses,
            'board_truth':board_truth,
            'board_aux_rank_logits':board_aux_rank_logits,
            'board_loss_weights':(self.config.board_mask_loss_weight,self.config.board_candidate_loss_weight),
            'line_raw':line_raw,
            'line_loss_weights':(self.config.line_map_loss_weight,self.config.line_direction_loss_weight,self.config.line_peak_recall_weight),
        }
