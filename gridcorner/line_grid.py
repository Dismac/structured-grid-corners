"""Line-guided weak-peak recovery and robust board-grid initialization."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .board_grid import propose_grids
from .line_prior import image_context
from .origin_search import candidate_capacity


def decode_line_grid(logits, raw_offsets, board_logits, line_raw, gray, specs,
                     image_sizes, scale, boxes, box_scores, config, topology_head=None, feature=None):
    # Discrete decoding stays detached; only the sparse head needs autograd.
    logits, raw_offsets, board_logits, line_raw, gray, boxes, box_scores = (
        value.detach() for value in (logits, raw_offsets, board_logits, line_raw, gray, boxes, box_scores))
    probability=logits.float().sigmoid()
    region=board_logits.float().sigmoid()
    batch,_,height,width=probability.shape
    yy,xx=torch.meshgrid(torch.arange(height,device=logits.device),torch.arange(width,device=logits.device),indexing='ij')
    native=(torch.stack((xx,yy),-1)*4+.5)/scale-.5
    inside=((native[None]>=0)&(native[None]<image_sizes[:,None,None,[1,0]])).all(-1)
    maxima=(probability==F.max_pool2d(probability,3,1,1))&inside[:,None]
    offsets=.5*raw_offsets.float().tanh()
    count=candidate_capacity(config) + (config.topology_quota if topology_head is not None else 0)
    nmax=int(specs.prod(-1).max())
    device=logits.device
    output={
        'homographies':torch.zeros(batch,count,3,3,device=device),
        'valid':torch.zeros(batch,count,dtype=torch.bool,device=device),
        'statistics':torch.zeros(batch,count,8,device=device),
        'geometric_scores':torch.full((batch,count),-1e4,device=device),
        'assignments':torch.full((batch,count,nmax),-1,dtype=torch.long,device=device),
        'fallback_homography':torch.zeros(batch,3,3,device=device),
        'raw_num_peaks':torch.zeros(batch,dtype=torch.long,device=device),
        'num_peaks':torch.zeros(batch,dtype=torch.long,device=device),
        'suppressed_peaks':torch.zeros(batch,count,dtype=torch.long,device=device),
        'line_axis_scores':torch.zeros(batch,count,2,device=device),
        'strong_num_peaks':torch.zeros(batch,dtype=torch.long,device=device),
        'weak_num_peaks':torch.zeros(batch,dtype=torch.long,device=device),
        'line_only_num_peaks':torch.zeros(batch,dtype=torch.long,device=device),
        'effective_peak_threshold':torch.zeros(batch,device=device),
        'origin_parent_index':torch.full((batch,count),-1,device=device,dtype=torch.long),
        'origin_shift_cells':torch.zeros(batch,count,2,device=device,dtype=torch.long),
        'peaks':[], 'peak_confidences':[], 'peak_sources':[],
    }
    if topology_head is not None:
        output['graphs']=[]
        output['topology_bonus']=torch.zeros(batch,count,device=device)
        output['graph_candidate_count']=torch.zeros(batch,dtype=torch.long,device=device)
    transform=np.array([[4/float(scale[0]),0,.5/float(scale[0])-.5],
                        [0,4/float(scale[1]),.5/float(scale[1])-.5],[0,0,1.]])
    for i,(rows,cols) in enumerate(specs.tolist()):
        raw=probability[i,0].cpu().numpy()
        pboard=region[i,0].cpu().numpy()
        # Feature coordinate x corresponds to global image pixel 4*x, not
        # the center of a generic 4x4 area-resize bin.
        gray_native=gray[i,0].float().cpu().numpy()
        gray_feature=cv2.GaussianBlur(gray_native,(0,0),1.)[::4,::4][:height,:width]
        context=image_context(gray_feature,line_raw[i].float().cpu().numpy())
        peak_map=maxima[i,0].cpu().numpy()
        valid=inside[i].cpu().numpy()
        gate=config.board_gate_floor+(1-config.board_gate_floor)*pboard
        strong_threshold=max(config.heatmap_peak_threshold,.2*float(raw[valid].max()))
        strong=peak_map&(raw>=strong_threshold)&(pboard>=config.board_mask_reject_threshold)
        recovery=int(strong.sum())<int(np.ceil(config.line_recovery_target*rows*cols))
        threshold=strong_threshold
        eligible=strong.copy()
        sources=np.zeros_like(raw,dtype=np.int64)
        if recovery:
            threshold=max(config.line_weak_peak_floor,.02*float(raw[valid].max()))
            supported=np.maximum(context['junction'],context['intersection'])>=config.line_weak_support
            weak=peak_map&(raw>=threshold)&supported&(pboard>=config.board_mask_reject_threshold)&~strong
            eligible|=weak;sources[weak]=1
            intersection=context['intersection']
            inter_nms=intersection>=cv2.dilate(intersection,np.ones((3,3),np.uint8))-1e-8
            line_only=inter_nms&(intersection>=config.line_intersection_threshold)&valid&~eligible
            line_only&=pboard>=config.board_mask_reject_threshold
            eligible|=line_only;sources[line_only]=2
        indices=np.flatnonzero(eligible)
        confidence=raw.ravel()[indices]*gate.ravel()[indices]
        provenance=sources.ravel()[indices]
        # Line-only points must be two confident, nonparallel learned lines.
        confidence=np.where(provenance==2,.25*context['intersection'].ravel()[indices],confidence)
        rank=confidence*(.5+.5*context['junction'].ravel()[indices])
        # Recovery supplements the primary pool; weak points cannot evict
        # primary responses merely because they have a high junction score.
        order=np.lexsort((-rank,provenance!=0))[:min(config.heatmap_max_peaks,rows*cols*3)]
        indices,confidence,provenance=indices[order],confidence[order],provenance[order]
        # Learned offsets were trained at heatmap maxima, not line-only points.
        points=np.stack((indices%width,indices//width),-1).astype(np.float32)
        correction=offsets[i].permute(1,2,0).cpu().numpy().reshape(-1,2)[indices]
        points+=correction*(provenance!=2)[:,None]
        feature_boxes=(((boxes[i].reshape(-1,2,2)+.5)*scale-.5)/4).reshape(-1,4)
        candidates,fallback=propose_grids(points,confidence,rows,cols,(height,width),
            feature_boxes.cpu().numpy(),box_scores[i].cpu().numpy(),pboard,valid,config,context)
        if topology_head is not None:
            from .topology import graph_candidates, probabilities, score_assignments
            peak_xy=torch.as_tensor(points,device=device)
            extent=image_sizes[i,[1,0]].float()*scale/4
            graph=topology_head(feature[i:i+1],peak_xy,torch.as_tensor(confidence,device=device),
                                rows,cols,extent,config.topology_neighbors)
            output['graphs'].append(graph)
            dest=graph['dest'].cpu().numpy()
            probs=probabilities(graph)
            extra=graph_candidates(points,confidence,dest,probs,rows,cols,(height,width),
                feature_boxes.cpu().numpy(),box_scores[i].cpu().numpy(),pboard,valid,config,context,gray_feature)
            output['graph_candidate_count'][i]=len(extra)
            candidates=[*candidates,*extra]
            if candidates:
                bonus=score_assignments(np.stack([c['assignment'] for c in candidates]),dest,probs,rows,cols)
                output['topology_bonus'][i,:len(candidates)]=torch.as_tensor(bonus,device=device)
        output['raw_num_peaks'][i]=int((peak_map&(raw>=strong_threshold)).sum())
        output['strong_num_peaks'][i]=int((provenance==0).sum())
        output['weak_num_peaks'][i]=int((provenance==1).sum())
        output['line_only_num_peaks'][i]=int((provenance==2).sum())
        output['effective_peak_threshold'][i]=threshold
        output['num_peaks'][i]=len(points)
        output['peaks'].append(torch.as_tensor((points*4+.5)/scale.cpu().numpy()-.5,device=device))
        output['peak_confidences'].append(torch.as_tensor(confidence,device=device))
        output['peak_sources'].append(torch.as_tensor(provenance,device=device))
        fallback_h=torch.as_tensor(transform@fallback['homography'],device=device,dtype=torch.float32)
        output['fallback_homography'][i]=fallback_h
        output['homographies'][i]=fallback_h
        for k,candidate in enumerate(candidates):
            output['valid'][i,k]=True
            output['homographies'][i,k]=torch.as_tensor(transform@candidate['homography'],device=device,dtype=torch.float32)
            output['statistics'][i,k]=torch.tensor(candidate['statistics'],device=device)
            output['geometric_scores'][i,k]=candidate['score']
            output['assignments'][i,k,:rows*cols]=torch.as_tensor(candidate['assignment'],device=device)
            output['suppressed_peaks'][i,k]=candidate['suppressed_peaks']
            output['line_axis_scores'][i,k]=torch.as_tensor(candidate['line_axis_scores'],device=device)
            if config.board_origin_search:
                output['origin_parent_index'][i,k]=candidate['origin_parent_index']
                output['origin_shift_cells'][i,k]=torch.tensor(candidate['origin_shift_cells'],device=device)
    return output
