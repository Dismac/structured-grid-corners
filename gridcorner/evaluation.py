from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
import torch

from .data import move_batch
from .geometry import align_targets


@torch.inference_mode()
def evaluate_model(model, loader, device, max_batches=0, include_predictions=False):
    model.eval()
    errors, grid_errors, coarse_errors, rows = [], [], [], []
    category_errors, spec_errors = defaultdict(list), defaultdict(list)
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch = move_batch(batch, device)
        output = model(batch["images"], batch["specs"], batch["image_sizes"])
        target, valid, permutations = align_targets(output["points"], batch["points"], batch["point_mask"], batch["specs"])
        distances = (output["points"].float() - target).norm(dim=-1)
        grid_distances = (output["grid_points"].float() - target).norm(dim=-1)
        coarse_target, _, _ = align_targets(output["coarse_points"], batch["points"], batch["point_mask"], batch["specs"])
        coarse_distances = (output["coarse_points"].float() - coarse_target).norm(dim=-1)
        for sample_index, metadata in enumerate(batch["metadata"]):
            mask = valid[sample_index]
            current = distances[sample_index][mask].cpu().numpy()
            grid_current = grid_distances[sample_index][mask].cpu().numpy()
            errors.extend(current.tolist())
            category = metadata.get("category", "dataset")
            specification = f"{int(batch['specs'][sample_index, 0])}x{int(batch['specs'][sample_index, 1])}"
            category_errors[category].extend(current.tolist())
            spec_errors[specification].extend(current.tolist())
            grid_errors.extend(grid_current.tolist())
            coarse_current = coarse_distances[sample_index][mask].cpu().numpy()
            coarse_errors.extend(coarse_current.tolist())
            points = batch["points"][sample_index]
            size = batch["image_sizes"][sample_index, [1, 0]]
            in_image = (points >= 0).all(-1) & (points < size).all(-1) & mask
            roi = output["roi_boxes"][sample_index]
            covered = (points >= roi[:2]).all(-1) & (points <= roi[2:]).all(-1)
            coverage = float((covered & in_image).sum() / in_image.sum().clamp_min(1))
            record = {
                "record_key": metadata["record_key"],
                "file_name": metadata["file_name"],
                "session_key": metadata["session_key"],
                "category": category,
                'board_aware':model.config.board_aware,
                "specification_rows_cols": specification,
                "inner_pattern_size": [int(batch["specs"][sample_index, 1]), int(batch["specs"][sample_index, 0])],
                "num_points": int(mask.sum()),
                "mean_corner_error_px": float(current.mean()),
                "max_corner_error_px": float(current.max()),
                "grid_mean_corner_error_px": float(grid_current.mean()),
                "coarse_mean_corner_error_px": float(coarse_current.mean()),
                "roi_gt_corner_coverage": coverage,
                "roi_all_corners_covered": bool(in_image.any() and covered[in_image].all()),
                "mean_offset_px": float(output["offsets"][sample_index][mask].norm(dim=-1).mean()),
            }
            if output.get("coarse_match") is not None:
                match = output["coarse_match"]
                record["coarse_fit_valid"] = bool(match["fit_valid"][sample_index])
                record["coarse_fit_residual_bins"] = float(match["fit_residual_bins"][sample_index])
            if output.get('heatmap_grid') is not None:
                fit = output['heatmap_grid']
                record['grid_fit_valid'] = bool(fit['fit_valid'][sample_index])
                record['grid_heatmap_support'] = float(fit['support'][sample_index])
                record['heatmap_num_peaks'] = int(fit['num_peaks'][sample_index])
                record['grid_update_valid'] = bool(output['grid_update_valid'][sample_index])
                if 'origin_valid' in fit:
                    record['board_aware']=True
                    for field in ('origin_valid','origin_ambiguous','extent_valid','final_extent_consistent','calibration_valid'):
                        record[field]=bool(fit[field][sample_index])
                    record['origin_score_gap']=float(fit['origin_score_gap'][sample_index])
                    record['board_mask_iou']=float(fit['mask_iou'][sample_index])
                    record['final_board_mask_iou']=float(fit['final_mask_iou'][sample_index])
                    record['num_suppressed_peaks']=int(fit['suppressed_peaks'][sample_index])
                if 'line_axis_scores' in fit:
                    record['line_axis_score']=float(fit['line_axis_scores'][sample_index].mean())
                    record['line_min_axis_score']=float(fit['line_axis_scores'][sample_index].min())
                    for field in ('strong_num_peaks','weak_num_peaks','line_only_num_peaks','effective_peak_threshold'):
                        record[field]=float(fit[field][sample_index])
                if 'origin_candidate_count' in fit:
                    record['origin_candidate_count']=int(fit['origin_candidate_count'][sample_index])
                    record['origin_winning_shift_col_row']=fit['origin_winning_shift'][sample_index].cpu().tolist()
            if 'graph_selected' in (output.get('heatmap_grid') or {}):
                record['graph_selected']=bool(fit['graph_selected'][sample_index])
                record['graph_candidate_count']=int(fit['graph_candidate_count'][sample_index])
            if output.get('evidence') is not None:
                ev=output['evidence']
                record['grid_reliability']=float(ev['grid_probability'][sample_index])
                record['shared_factor_valid']=bool(ev['shared_factor_valid'][sample_index])
                matched=fit['matched_mask'][sample_index]
                for name,group in [('matched',mask&matched),('unmatched',mask&~matched)]:
                    record[name+'_count']=int(group.sum())
                    record[name+'_sum_error_px']=float(distances[sample_index,group].sum())
                if include_predictions:
                    record['peak_matched']=matched[mask].tolist()
                    record['local_observability']=ev['local_probability'][sample_index,mask].tolist()
            if output.get("refinement") is not None:
                refinement = output["refinement"]
                record["refinement_solver_valid"] = bool(refinement["solver_valid"][sample_index])
                record["refinement_geometry_valid"] = bool(refinement["geometry_valid"][sample_index])
                record["refinement_image_support"] = float(refinement["image_support"][sample_index][mask].mean())
                record["refinement_prior_strength"] = float(refinement["prior_strength"][sample_index][mask].mean())
                record["refinement_step_scale"] = float(refinement["step_scale"][sample_index])
                record["refinement_energy_change"] = float(refinement["energy_change"][sample_index])
            if include_predictions:
                count = len(current)
                record["image_points"] = output["points"][sample_index, :count].float().cpu().tolist()
                record["point_quality"] = output["point_quality"][sample_index, :count].float().cpu().tolist()
                record["target_points"] = target[sample_index, :count].cpu().tolist()
                record["target_permutation"] = permutations[sample_index].cpu().tolist()
                record["metadata"] = metadata
                record["image_size"] = batch["image_sizes"][sample_index].flip(0).cpu().tolist()
            rows.append(record)
    values = np.asarray(errors)
    if not len(values):
        raise ValueError("No validation points were evaluated")
    metrics = {
        "num_images": len(rows),
        "num_points": len(values),
        "mean_corner_error_px": float(values.mean()),
        "median_corner_error_px": float(np.median(values)),
        "p95_corner_error_px": float(np.quantile(values, 0.95)),
        "max_corner_error_px": float(values.max()),
        "grid_mean_corner_error_px": float(np.mean(grid_errors)),
        "coarse_mean_corner_error_px": float(np.mean(coarse_errors)),
        "roi_gt_corner_coverage": float(np.mean([row["roi_gt_corner_coverage"] for row in rows])),
        "roi_all_corners_covered_rate": float(np.mean([row["roi_all_corners_covered"] for row in rows])),
        "partial_validation": bool(max_batches),
    }
    if 'graph_candidate_count' in rows[0]:
        metrics['graph_candidate_rate']=float(np.mean([r['graph_candidate_count']>0 for r in rows]))
        metrics['graph_selected_rate']=float(np.mean([r['graph_selected'] for r in rows]))
    if 'grid_reliability' in rows[0]:
        for name in ('matched','unmatched'):
            n=sum(r[name+'_count'] for r in rows)
            metrics[name+'_count']=n
            metrics[name+'_mean_error_px']=sum(r[name+'_sum_error_px'] for r in rows)/n if n else None
    fitted_rows = [row for row in rows if "coarse_fit_valid" in row]
    heatmap_rows = [row for row in rows if 'grid_fit_valid' in row]
    if heatmap_rows:
        metrics['grid_fit_valid_rate'] = float(np.mean([row['grid_fit_valid'] for row in heatmap_rows]))
        metrics['grid_update_valid_rate'] = float(np.mean([row['grid_update_valid'] for row in heatmap_rows]))
        metrics['grid_heatmap_support'] = float(np.mean([row['grid_heatmap_support'] for row in heatmap_rows]))
        metrics['heatmap_num_peaks'] = float(np.mean([row['heatmap_num_peaks'] for row in heatmap_rows]))
    if fitted_rows:
        metrics["coarse_fit_valid_rate"] = float(np.mean([row["coarse_fit_valid"] for row in fitted_rows]))
    line_rows=[row for row in rows if 'line_axis_score' in row]
    if line_rows:
        for field in ('line_axis_score','line_min_axis_score','strong_num_peaks','weak_num_peaks','line_only_num_peaks','effective_peak_threshold'):
            metrics[field]=float(np.mean([row[field] for row in line_rows]))
    origin_rows=[row for row in rows if 'origin_candidate_count' in row]
    if origin_rows:
        metrics['origin_candidate_count']=float(np.mean([row['origin_candidate_count'] for row in origin_rows]))
    board_rows=[row for row in rows if row.get('board_aware')]
    if board_rows:
        for field in ('origin_valid','origin_ambiguous','extent_valid','calibration_valid'):
            metrics[field+'_rate']=float(np.mean([row[field] for row in board_rows]))
        metrics['board_mask_iou']=float(np.mean([row['board_mask_iou'] for row in board_rows]))
    refined_rows = [row for row in rows if "refinement_solver_valid" in row]
    if refined_rows:
        metrics["refinement_solver_valid_rate"] = float(np.mean([row["refinement_solver_valid"] for row in refined_rows]))
        metrics["refinement_geometry_valid_rate"] = float(np.mean([row["refinement_geometry_valid"] for row in refined_rows]))
        for name in ("image_support", "prior_strength", "step_scale", "energy_change"):
            key = f"refinement_{name}"
            metrics[key] = float(np.mean([row[key] for row in refined_rows]))
    for threshold in (0.1, 0.25, 0.5, 1.0, 2.0):
        metrics[f"pck_{threshold:g}"] = float((values <= threshold).mean())
    def grouped_metrics(groups, field):
        result = {}
        for key, current in sorted(groups.items()):
            current = np.asarray(current)
            result[key] = {"num_images": sum(row[field] == key for row in rows), "num_points": len(current),
                           "mean_corner_error_px": float(current.mean()), "p95_corner_error_px": float(np.quantile(current, .95)),
                           "pck_0.5": float((current <= .5).mean()), "pck_1": float((current <= 1).mean())}
        return result
    metrics["by_category"] = grouped_metrics(category_errors, "category")
    metrics["by_specification_rows_cols"] = grouped_metrics(spec_errors, "specification_rows_cols")
    return metrics, rows


def calibration_report(predictions, quality_threshold=0.0):
    grouped = defaultdict(list)
    for prediction in predictions:
        grouped[prediction["session_key"]].append(prediction)
    results = {}
    for session_key, records in grouped.items():
        if len(records) < 3:
            results[session_key] = {"status": "insufficient_views", "num_views": len(records)}
            continue
        if len({tuple(record["image_size"]) for record in records}) != 1:
            results[session_key] = {"status": "mixed_image_sizes"}
            continue
        profiles = [record["metadata"].get("camera_profile") for record in records]
        if profiles[0] and any(profile != profiles[0] for profile in profiles[1:]):
            results[session_key] = {"status": "inconsistent_camera_profile"}
            continue
        object_points, image_points = [], []
        for record in records:
            if record.get('grid_fit_valid') is False:
                continue
            if record.get('calibration_valid') is False:
                continue
            cols, rows = record["inner_pattern_size"]
            col_index, row_index = np.meshgrid(np.arange(cols), np.arange(rows))
            objects = np.stack((col_index.flatten(), row_index.flatten(), np.zeros(rows * cols)), axis=-1).astype(np.float32)
            objects *= float(record["metadata"]["square_size_m"])
            pixels = np.asarray(record["image_points"], dtype=np.float32)
            quality = np.asarray(record["point_quality"])
            width, height = record["image_size"]
            valid = np.isfinite(pixels).all(-1) & (quality >= quality_threshold)
            valid &= (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
            if record.get('board_aware') and not valid.all():
                continue
            if valid.sum() >= 6:
                object_points.append(objects[valid])
                image_points.append(pixels[valid])
        if len(image_points) < 3:
            results[session_key] = {"status": "insufficient_usable_views", "num_views": len(image_points)}
            continue
        try:
            rms, matrix, distortion, _, _ = cv2.calibrateCamera(
                object_points, image_points, tuple(records[0]["image_size"]), None, None
            )
            if not np.isfinite(matrix).all() or not np.isfinite(rms):
                raise ValueError("non-finite calibration")
            result = {
                "status": "ok",
                "num_views": len(image_points),
                "rms_reprojection_error_px": float(rms),
                "camera_matrix": matrix.tolist(),
                "distortion_coefficients": distortion.flatten().tolist(),
            }
            profile = records[0]["metadata"].get("camera_profile", {})
            if all(key in profile for key in ("fx", "fy", "cx", "cy")):
                result["intrinsic_error"] = {
                    "fx_relative": float(abs(matrix[0, 0] - profile["fx"]) / profile["fx"]),
                    "fy_relative": float(abs(matrix[1, 1] - profile["fy"]) / profile["fy"]),
                    "cx_px": float(abs(matrix[0, 2] - profile["cx"])),
                    "cy_px": float(abs(matrix[1, 2] - profile["cy"])),
                }
            results[session_key] = result
        except (cv2.error, ValueError) as error:
            results[session_key] = {"status": "failed", "reason": str(error)}
    for session_key, result in results.items():
        first = grouped[session_key][0]
        result["category"] = first.get("category", first.get("metadata", {}).get("category", "dataset"))
    return results
