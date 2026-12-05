from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from gridcorner.geometry import pad_image_list
from gridcorner.image_io import read_image
from gridcorner.runtime import load_model, save_json, select_device
from gridcorner.board_grid import grid_coordinates,project,suppress_in_grid


def draw_prediction(image, points, rows, cols, quality):
    overlay = image.copy()
    if not np.isfinite(points).all():
        cv2.putText(overlay,'NONFINITE PREDICTION',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),1)
        return overlay
    integer_points = np.rint(points).astype(np.int32).reshape(rows, cols, 2)
    for row in integer_points:
        cv2.polylines(overlay, [np.ascontiguousarray(row)], False, (70, 170, 70), 1, cv2.LINE_AA)
    for col in integer_points.transpose(1, 0, 2):
        cv2.polylines(overlay, [np.ascontiguousarray(col)], False, (70, 170, 70), 1, cv2.LINE_AA)
    for point_index, (point, score) in enumerate(zip(integer_points.reshape(-1, 2), quality)):
        color = (0, 220, 255) if score >= 0.5 else (0, 100, 255)
        cv2.circle(overlay, tuple(point), 3, color, -1, cv2.LINE_AA)
        cv2.putText(overlay, str(point_index), tuple(point + [3, -3]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    return overlay


def title(image,first,second):
    canvas=np.full((image.shape[0]+55,image.shape[1],3),24,np.uint8)
    canvas[55:]=image
    cv2.putText(canvas,first,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(canvas,second,(10,44),cv2.FONT_HERSHEY_SIMPLEX,.38,(210,210,210),1,cv2.LINE_AA)
    return canvas


def board_diagnostics(image,output,record,rows,cols,stem,out_dir):
    fit=output['heatmap_grid'];proposals=output['board_hypotheses']
    scale=output['global_scale'].float().cpu().numpy()
    heat=output['corner_heatmap_logits'][0,0].float().sigmoid().cpu().numpy()
    board=output['board_mask_logits'][0,0].float().sigmoid().cpu().numpy()
    height,width=image.shape[:2];yy,xx=np.mgrid[:height,:width].astype(np.float32)
    mapx=((xx+.5)*scale[0]-.5)/4;mapy=((yy+.5)*scale[1]-.5)/4
    heat_native=cv2.remap(heat,mapx,mapy,cv2.INTER_LINEAR)
    board_native=cv2.remap(board,mapx,mapy,cv2.INTER_LINEAR)
    intensity=np.clip(heat_native/.25,0,1)
    color=cv2.applyColorMap(np.rint(intensity*255).astype(np.uint8),cv2.COLORMAP_TURBO)
    alpha=.75*np.sqrt(intensity)[...,None]
    overlay=np.rint(image*(1-alpha)+color*alpha).astype(np.uint8)
    points=proposals['peaks'][0].float().cpu().numpy()
    confidence=proposals['peak_confidences'][0].float().cpu().numpy()
    h=fit['homography'][0].float().cpu().numpy()
    retained=suppress_in_grid(h,points,confidence,rows,cols,record['board_dedup_radius']) if record['grid_fit_valid'] else np.zeros(len(points),bool)
    record['grid_retained_peak_mask']=retained.tolist() if record['grid_fit_valid'] else None
    record['num_grid_retained_peaks']=int(retained.sum()) if record['grid_fit_valid'] else None
    raw=overlay.copy();unique=overlay.copy()
    for (x,y),keep in zip(points,retained):
        point=(int(round(float(x))),int(round(float(y))))
        cv2.circle(raw,point,3,(255,255,255),1,cv2.LINE_AA)
        if keep:cv2.circle(unique,point,3,(20,240,20),1,cv2.LINE_AA)
        else:cv2.drawMarker(unique,point,(20,20,240),cv2.MARKER_TILTED_CROSS,6,1,cv2.LINE_AA)
    first=title(raw,'Region-filtered heatmap peaks / white',f'count={len(points)} | display p=0..0.25; higher values saturate')
    second=title(unique,'Grid-aware retained / green; suppressed / red',
                 f'no active hypothesis={not record["grid_fit_valid"]} | origin_valid={record["origin_valid"]}')
    cv2.imwrite(str(out_dir/f'{stem}_heatmap_overlay.png'),np.concatenate((first,second),axis=1))
    green=np.zeros_like(image);green[...,1]=220
    a=.45*board_native[...,None]
    mask_overlay=np.rint(image*(1-a)+green*a).astype(np.uint8)
    cv2.imwrite(str(out_dir/f'{stem}_board_overlay.png'),title(mask_overlay,'Predicted complete pattern region',
        f'coarse IoU={record["board_mask_iou"]:.3f} | final IoU={record["final_board_mask_iou"]:.3f}'))
    uv=grid_coordinates(rows,cols)
    tiles=[]
    for name,key in [('Selected coarse','coarse_points'),('After structure attention','grid_points'),('Final corners','points')]:
        xy=output[key][0,:rows*cols].float().cpu().numpy()
        tiles.append(title(draw_prediction(image,xy,rows,cols,np.ones(rows*cols)),name,
                           f'fit_valid={record["grid_fit_valid"]} | calibration_valid={record["calibration_valid"]}'))
    for candidate in record['hypotheses']:
        xy=project(np.asarray(candidate['homography']),uv)
        tiles.append(title(draw_prediction(image,xy,rows,cols,np.ones(rows*cols)),
                           'Hypothesis'+(' / SELECTED' if candidate['selected'] else ''),
                           f'score={candidate["score"]:.4f} | support={candidate["support"]:.3f} | maskIoU={candidate["mask_iou"]:.3f}'))
    while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
    mosaic=np.concatenate([np.concatenate(tiles[i:i+3],axis=1) for i in range(0,len(tiles),3)],axis=0)
    cv2.imwrite(str(out_dir/f'{stem}_grid_hypotheses.png'),mosaic)


def line_diagnostics(image,output,record,stem,out_dir):
    raw=output['line_raw'][0].float().cpu()
    probability=raw[:2].sigmoid().numpy()
    scale=output['global_scale'].float().cpu().numpy()
    height,width=image.shape[:2];yy,xx=np.mgrid[:height,:width].astype(np.float32)
    mapx=((xx+.5)*scale[0]-.5)/4;mapy=((yy+.5)*scale[1]-.5)/4
    tiles=[]
    for family,color in [(0,(30,230,30)),(1,(230,40,230))]:
        p=cv2.remap(probability[family],mapx,mapy,cv2.INTER_LINEAR)
        alpha=.6*p[...,None]
        overlay=np.rint(image*(1-alpha)+np.array(color)*alpha).astype(np.uint8)
        cv2.imwrite(str(out_dir/f'{stem}_line{family}_probability.png'),np.rint(p*65535).astype(np.uint16))
        tiles.append(title(overlay,f'Learned line family {family}',
                    f'row/column boundary prior | grid line score={record["line_axis_scores"][family]:.3f}'))
    cv2.imwrite(str(out_dir/f'{stem}_line_overlay.png'),np.concatenate(tiles,axis=1))
    overlay=image.copy()
    colors=[(255,255,255),(0,220,255),(255,100,0)]
    for point,source in zip(record['peak_coordinates'],record['peak_sources']):
        cv2.circle(overlay,tuple(np.rint(point).astype(int)),3,colors[source],1,cv2.LINE_AA)
    cv2.imwrite(str(out_dir/f'{stem}_peak_sources.png'),title(overlay,
        'Peak sources: strong white / weak yellow / learned-line-only blue',
        f'strong={record["strong_num_peaks"]} weak={record["weak_num_peaks"]} line={record["line_only_num_peaks"]} threshold={record["effective_peak_threshold"]:.4f}'))


def input_images(directory):
    source = Path(directory).expanduser()
    if not source.is_dir():
        raise ValueError("--input must be a directory containing a group of images")
    paths = sorted(path for path in source.iterdir()
                   if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    if not paths:
        raise ValueError(f"No supported images found in {source}")
    return paths


def main():
    parser = argparse.ArgumentParser(description="Predict corners for a folder of images with a shared chessboard specification")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Directory containing the images to process")
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--cols", required=True, type=int)
    parser.add_argument("--spec-type", choices=("inner", "squares"), default="inner")
    parser.add_argument("--out-dir", default="predictions")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument('--origin-search',action=argparse.BooleanOptionalAction,default=None,
                        help='Defaults to checkpoint setting; topology requires origin search')
    args = parser.parse_args()
    rows, cols = args.rows, args.cols
    if args.spec_type == "squares":
        rows, cols = rows - 1, cols - 1
    if min(rows, cols) < 2:
        parser.error("At least 2x2 inner corners are required")
    try:
        paths = input_images(args.input)
    except ValueError as error:
        parser.error(str(error))
    torch.set_num_threads(args.cpu_threads)
    device = select_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    requested_origin=model.config.board_origin_search if args.origin_search is None else args.origin_search
    if requested_origin and not model.config.line_aware:
        parser.error('Origin search requires a line-aware v0.4 checkpoint')
    model.config=replace(model.config,board_origin_search=requested_origin)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with torch.inference_mode():
        for path in paths:
            image_out_dir = out_dir / path.name
            image_out_dir.mkdir(parents=True, exist_ok=True)
            gray, image = read_image(path)
            height, width = gray.shape
            tensor = torch.from_numpy(gray)[None]
            output = model(
                pad_image_list([tensor]).to(device),
                torch.tensor([[rows, cols]], device=device),
                torch.tensor([[height, width]], device=device),
            )
            points = output["points"][0, : rows * cols].float().cpu().numpy()
            quality = output["point_quality"][0, : rows * cols].float().cpu().numpy()
            inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
            record = {
                "file_name": path.name, "image_path": str(path.resolve()), "image_size": [width, height],
                "inner_pattern_size": [cols, rows], "image_points": points.tolist(),
                "point_quality": quality.tolist(), "inside_image": inside.tolist(),
                "grid_points": output["grid_points"][0, : rows * cols].cpu().tolist(),
                "subpixel_offsets": output["offsets"][0, : rows * cols].cpu().tolist(),
                "roi_bbox_xyxy": output["roi_boxes"][0].cpu().tolist(),
                "grid_quad": output["quad"][0].cpu().tolist(),
                "coordinate_convention": "original image pixels; integer coordinates are pixel centers; row-major grid",
                "checkpoint_epoch": checkpoint.get("epoch"),
                'pipeline_revision':'topology_evidence_v06' if model.config.topology_aware or model.config.evidence_aware else 'origin_grid_r3' if model.config.board_origin_search else 'line_grid_r2' if model.config.line_aware else 'board_grid_r1' if model.config.board_aware else checkpoint.get('pipeline_revision'),
                'checkpoint_pipeline_revision':checkpoint.get('pipeline_revision'),
                'decoder_config':model.config.to_dict(),
                'origin_search_enabled':model.config.board_origin_search,
                'board_aware':model.config.board_aware,
                "corner_ids": [[row, col] for row in range(rows) for col in range(cols)],
            }
            record["coarse_head"] = model.config.coarse_head
            record["refinement_head"] = model.config.refinement_head
            record["coarse_points"] = output["coarse_points"][0, : rows * cols].cpu().tolist()
            if output.get('heatmap_grid') is not None:
                fit = output['heatmap_grid']
                record['grid_fit_valid'] = bool(fit['fit_valid'][0])
                record['coarse_used_fallback'] = not record['grid_fit_valid']
                record['grid_heatmap_support'] = float(fit['support'][0])
                record['heatmap_num_peaks'] = int(fit['num_peaks'][0])
                record['grid_fit_residual_cells'] = float(fit['fit_residual_cells'][0])
                record['grid_update_valid'] = bool(output['grid_update_valid'][0])
                if 'origin_valid' in fit:
                    record['board_aware']=True
                    for field in ('origin_valid','origin_ambiguous','extent_valid','final_extent_consistent','calibration_valid'):
                        record[field]=bool(fit[field][0])
                    record['usable']=record['calibration_valid']
                    record['origin_score_gap']=float(fit['origin_score_gap'][0])
                    record['board_mask_iou']=float(fit['mask_iou'][0])
                    record['final_board_mask_iou']=float(fit['final_mask_iou'][0])
                    record['num_suppressed_peaks']=int(fit['suppressed_peaks'][0])
                    record['board_dedup_radius']=model.config.board_dedup_radius
                    record['peak_coordinates']=output['board_hypotheses']['peaks'][0].cpu().tolist()
                    record['matched_corner_mask']=fit['matched_mask'][0,:rows*cols].cpu().tolist()
                    record['hypotheses']=[{'homography':output['board_hypotheses']['homographies'][0,k].cpu().tolist(),
                                           'score':float(fit['scores'][0,k]),
                                           'support':float(output['board_hypotheses']['statistics'][0,k,0]),
                                           'mask_iou':float(output['board_hypotheses']['statistics'][0,k,4]),
                                           'selected':k==int(fit['selected_index'][0])}
                                          for k in range(model.config.board_hypotheses)
                                          if output['board_hypotheses']['valid'][0,k]]
                    if 'line_axis_scores' in fit:
                        record['line_aware']=True
                        record['line_axis_scores']=fit['line_axis_scores'][0].cpu().tolist()
                        for field in ('strong_num_peaks','weak_num_peaks','line_only_num_peaks'):
                            record[field]=int(fit[field][0])
                        record['effective_peak_threshold']=float(fit['effective_peak_threshold'][0])
                        record['peak_sources']=output['board_hypotheses']['peak_sources'][0].cpu().tolist()
                    if model.config.board_origin_search:
                        record['origin_search_enabled']=True
                        record['origin_candidate_count']=int(fit['origin_candidate_count'][0])
                        record['origin_parent_index']=int(fit['origin_parent_index'][0])
                        record['origin_winning_shift_col_row']=fit['origin_winning_shift'][0].cpu().tolist()
                        pool=output['board_hypotheses']['origin_search_pool']
                        full_selected=int(fit['origin_full_selected_index'][0])
                        audit=[]
                        for k in range(pool['homographies'].shape[1]):
                            if not pool['valid'][0,k]:continue
                            audit.append({'index':k,'selected':k==full_selected,
                                'candidate_source':('integer_graph' if int(pool['origin_parent_index'][0,k])==-2 else 'local_seed'),
                                'topology_bonus_raw':float(pool['topology_bonus'][0,k]) if 'topology_bonus' in pool else None,
                                'parent_index':int(pool['origin_parent_index'][0,k]),
                                'shift_col_row':pool['origin_shift_cells'][0,k].cpu().tolist(),
                                'homography':pool['homographies'][0,k].cpu().tolist(),
                                'score':float(pool['scores'][0,k]),
                                'geometric_score':float(pool['geometric_scores'][0,k]),
                                'learned_logit':float(pool['rank_logits'][0,k]),
                                'statistics':pool['statistics'][0,k].cpu().tolist(),
                                'line_axis_scores':pool['line_axis_scores'][0,k].cpu().tolist()})
                        save_json(image_out_dir/f'{path.stem}_origin_search.json',{
                            'image':path.name,'input_is_gt':False,'winning_shift_col_row':record['origin_winning_shift_col_row'],
                            'origin_score_gap':record['origin_score_gap'],'candidates':audit})
            if output.get("coarse_match") is not None:
                match = output["coarse_match"]
                record["coarse_fit_valid"] = bool(match["fit_valid"][0])
                record["coarse_used_fallback"] = not record["coarse_fit_valid"]
                record["coarse_fit_residual_bins"] = float(match["fit_residual_bins"][0])
                record["coarse_match_points"] = match["match_points"][0, :rows * cols].cpu().tolist()
                record["coarse_match_confidence"] = match["match_confidence"][0, :rows * cols].cpu().tolist()
            if 'graph_selected' in (output.get('heatmap_grid') or {}):
                record['graph_selected']=bool(fit['graph_selected'][0])
                record['graph_candidate_count']=int(fit['graph_candidate_count'][0])
                record['topology_score_bonus_raw']=float(fit['topology_bonus'][0])
            if output.get('evidence') is not None:
                ev=output['evidence']
                record['peak_matched']=fit['matched_mask'][0,:rows*cols].tolist()
                record['local_observability']=ev['local_probability'][0,:rows*cols].tolist()
                record['grid_reliability']=float(ev['grid_probability'][0])
                record['shared_factor_valid']=bool(ev['shared_factor_valid'][0])
                if record['shared_factor_valid']:
                    record['conditional_grid_factor_px']=ev['shared_grid_factor'][0,:rows*cols].tolist()
            if output.get("refinement") is not None:
                refinement = output["refinement"]
                record["refinement_solver_valid"] = bool(refinement["solver_valid"][0])
                record["refinement_geometry_valid"] = bool(refinement["geometry_valid"][0])
                record["refinement_image_support"] = refinement["image_support"][0, :rows * cols].cpu().tolist()
                record["refinement_prior_strength"] = refinement["prior_strength"][0, :rows * cols].cpu().tolist()
                record["refinement_step_scale"] = float(refinement["step_scale"][0])
            if output.get('board_mask_logits') is not None:
                board_diagnostics(image,output,record,rows,cols,path.stem,image_out_dir)
            if output.get('line_raw') is not None:
                line_diagnostics(image,output,record,path.stem,image_out_dir)
            save_json(image_out_dir / f"{path.stem}.json", record)
            if output.get('corner_heatmap_logits') is not None:
                heatmap = (output['corner_heatmap_logits'][0, 0].float().sigmoid().cpu().numpy()*255).round().astype('uint8')
                cv2.imwrite(str(image_out_dir / f'{path.stem}_heatmap.png'), heatmap)
            if output.get('board_mask_logits') is not None:
                board=(output['board_mask_logits'][0,0].float().sigmoid().cpu().numpy()*65535).round().astype('uint16')
                cv2.imwrite(str(image_out_dir/f'{path.stem}_board_probability.png'),board)
            cv2.imwrite(str(image_out_dir / f"{path.stem}_overlay.png"), draw_prediction(image, points, rows, cols, quality))
            records.append(record)
    save_json(out_dir / "predictions.json", {"num_images": len(records), "inner_pattern_size": [cols, rows], "records": records})
    print(f"Saved {len(records)} predictions to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
