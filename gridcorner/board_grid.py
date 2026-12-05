"""Detached, image-only board-aware grid proposals in P4 feature pixels."""
from __future__ import annotations

from itertools import combinations
import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .heatmap import (fit_projective, project, valid_homographies, grid_coordinates,
                      local_spacing, roi_agreement, reconstruct_grid)


def outer_uv(rows, cols, margin=1.):
    return np.array([[-margin/(cols-1), -margin/(rows-1)],
                     [1+margin/(cols-1), -margin/(rows-1)],
                     [1+margin/(cols-1), 1+margin/(rows-1)],
                     [-margin/(cols-1), 1+margin/(rows-1)]], np.float64)


def pattern_domain_valid(h, rows, cols):
    """The extra outer squares must also stay on one side of the horizon."""
    h=np.asarray(h)
    if not np.isfinite(h).all():return False
    corners=outer_uv(rows,cols)
    z=np.c_[corners,np.ones(4)]@h[2]
    scale=max(float(np.abs(z).max()),1e-8)
    return bool((z>.002*scale).all() or (z<-.002*scale).all())


def board_polygon(h, rows, cols, shape):
    mask = np.zeros(shape, np.uint8)
    if not pattern_domain_valid(h,rows,cols):return mask
    polygon = project(h, outer_uv(rows, cols))
    if np.isfinite(polygon).all():
        cv2.fillConvexPoly(mask, np.clip(np.rint(polygon), -100000, 100000).astype(np.int32), 1)
    return mask


def mask_iou(h, rows, cols, probability, valid_pixels=None):
    polygon = board_polygon(h, rows, cols, probability.shape).astype(np.float32)
    valid = np.ones_like(polygon) if valid_pixels is None else valid_pixels
    intersection = float((polygon * probability * valid).sum())
    union = float(((polygon + probability - polygon*probability) * valid).sum())
    return intersection / max(union, 1e-8)


def canonicalize(h, assignment, rows, cols):
    xy = project(h, grid_coordinates(rows, cols)).reshape(rows, cols, 2)
    fr = xy[-1,:,1].mean() < xy[0,:,1].mean()
    fc = xy[:,-1,0].mean() < xy[:,0,0].mean()
    flip = np.array([[-1. if fc else 1., 0., float(fc)],
                     [0., -1. if fr else 1., float(fr)], [0., 0., 1.]])
    h = h @ flip
    h = h / h[2,2]
    if assignment is None:
        return h, None
    a = assignment.reshape(rows, cols)
    if fr: a = a[::-1]
    if fc: a = a[:,::-1]
    return h, a.flatten().copy()


def suppress_in_grid(h, peaks, confidence, rows, cols, radius=.38):
    """One response per small grid-cell neighbourhood, without averaging xy."""
    if not len(peaks):
        return np.zeros(0, bool)
    try:
        rectified = project(np.linalg.inv(h), peaks) * [cols-1, rows-1]
    except np.linalg.LinAlgError:
        return np.zeros(len(peaks), bool)
    keep = np.zeros(len(peaks), bool)
    selected = []
    for i in np.argsort(-confidence, kind='stable'):
        if not np.isfinite(rectified[i]).all():
            continue
        if not selected or np.linalg.norm(rectified[selected]-rectified[i], axis=1).min() >= radius:
            selected.append(int(i)); keep[i] = True
    return keep


def assign_grid(h, uv, peaks, confidence, rows, cols, radius=.38, retained=None):
    """All feasible pairs compete; a used nearest peak has fallbacks."""
    keep = suppress_in_grid(h, peaks, confidence, rows, cols, radius) if retained is None else retained
    indices = np.flatnonzero(keep)
    assignment = np.full(len(uv), -1, np.int64)
    residual = np.ones(len(uv), np.float64)
    if not len(indices):
        return assignment, residual, keep
    xy = project(h, uv)
    tolerance = (.4*local_spacing(h, uv, rows, cols)).clip(.8, 6)
    distance = np.linalg.norm(xy[:,None]-peaks[None,indices], axis=-1) / tolerance[:,None]
    node, peak = np.where(distance <= 1.)
    merit = confidence[indices[peak]] / (1 + distance[node,peak]**2)
    used = set()
    for k in np.argsort(-merit, kind='stable'):
        n,j = int(node[k]),int(indices[peak[k]])
        if assignment[n] < 0 and j not in used:
            assignment[n] = j
            residual[n] = distance[n,peak[k]]
            used.add(j)
    return assignment, residual, keep


def consensus_seed_cells(points, confidence, limit, line_context=None):
    """Local cells ranked by repeated lattice vectors, not simply short edges."""
    if len(points) < 4:
        return []
    distance = np.linalg.norm(points[:,None]-points[None], axis=-1)
    neighbours = distance.argsort(1)[:,1:min(9,len(points))]
    anchors = min(80,len(points))
    vectors = (points[neighbours[:anchors,:min(6,neighbours.shape[1])]]-points[:anchors,None]).reshape(-1,2)
    seeds=[];seen=set()
    for i in range(anchors):
        for j,k in combinations(neighbours[i],2):
            a,b=points[j]-points[i],points[k]-points[i]
            la,lb=np.linalg.norm(a),np.linalg.norm(b)
            if min(la,lb)<.8 or max(la,lb)>5*min(la,lb) or abs(a@b)>.94*la*lb:
                continue
            error=np.linalg.norm(points-(points[j]+points[k]-points[i]),axis=1)
            error[[i,j,k]]=np.inf;fourth=int(error.argmin())
            deviation=float(error[fourth]/min(la,lb))
            key=tuple(sorted((i,int(j),int(k),fourth)))
            if deviation>.55 or key in seen:
                continue
            seen.add(key)
            consensus=[]
            for vector,length in ((a,la),(b,lb)):
                mismatch=np.minimum(np.linalg.norm(vectors-vector,axis=1),np.linalg.norm(vectors+vector,axis=1))/length
                consensus.append(float(np.exp(-.5*(mismatch/.25)**2).mean()))
            sine=math.sqrt(max(0,1-float(a@b/(la*lb))**2))
            score=float(confidence[list(key)].mean())*math.exp(-2*deviation**2)*math.sqrt(sine)
            score*=math.sqrt(consensus[0]*consensus[1])/(la+lb)**.25
            cell=points[[i,j,k,fourth]]
            if line_context is not None:
                from .line_prior import cell_line_score
                axes=cell_line_score(cell,line_context)
                score*=(.05+float(axes.min()))**2
            seeds.append((score,cell))
    chosen=[]
    for _,cell in sorted(seeds,key=lambda x:x[0],reverse=True):
        spacing=min(np.linalg.norm(cell[1]-cell[0]),np.linalg.norm(cell[2]-cell[0]))
        if all(np.linalg.norm(cell.mean(0)-old.mean(0))>.7*spacing for old in chosen):
            chosen.append(cell)
        if len(chosen)>=limit:break
    return chosen


def distinct_candidates(candidates, rows, cols, limit, separation=.3):
    selected=[];summaries=[];scales=[]
    uv=np.array([[0,0],[1,0],[1,1],[0,1],[.5,.5]],np.float64)
    for item in candidates:
        h=item['homography'];summary=project(h,uv)
        scale=float(np.median(local_spacing(h,uv,rows,cols)))
        if all(np.linalg.norm(summary-old,axis=1).mean()/max(min(scale,s),.8)>separation
               for old,s in zip(summaries,scales)):
            selected.append(item);summaries.append(summary);scales.append(scale)
        if len(selected)>=limit:break
    return selected


def propose_grids(peaks, confidence, rows, cols, shape, boxes, box_scores,
                  board_probability, valid_pixels, config, line_context=None):
    uv=grid_coordinates(rows,cols)
    fallback=reconstruct_grid(peaks[:0],confidence[:0],rows,cols,shape,boxes,box_scores)
    if len(peaks)<4:
        return [],fallback
    seeds=consensus_seed_cells(peaks,confidence,config.heatmap_seed_cells,line_context)
    candidates=[]
    cell_uv=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    stride_limit=2 if config.board_allow_stride_two else 1
    for cell in seeds:
        for order in ([0,1,2,3],[0,2,1,3]):
            local=fit_projective(cell_uv,cell[order])
            if local is None:continue
            for sc in range(1,min(stride_limit,cols-1)+1):
                for sr in range(1,min(stride_limit,rows-1)+1):
                    offsets=np.array([(c/sc,r/sr) for r in range(rows-sr) for c in range(cols-sc)])
                    transform=np.broadcast_to(np.diag([(cols-1.)/sc,(rows-1.)/sr,1.]),(len(offsets),3,3)).copy()
                    transform[:,:2,2]=-offsets
                    proposed=local[None]@transform
                    proposed/=np.where(np.abs(proposed[:,2:3,2:3])>1e-8,proposed[:,2:3,2:3],1)
                    candidates.extend(proposed[valid_homographies(proposed,shape)])
    if not candidates:return [],fallback
    candidates=np.asarray(candidates)
    mask=np.ones(shape,np.uint8);integer=np.rint(peaks).astype(int)
    mask[integer[:,1].clip(0,shape[0]-1),integer[:,0].clip(0,shape[1]-1)]=0
    field=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    xy=project(candidates,uv[None])
    distance=cv2.remap(field,xy[...,0].astype(np.float32),xy[...,1].astype(np.float32),cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT,borderValue=1000)
    tolerance=(.3*local_spacing(candidates,uv[None],rows,cols)).clip(.8,6)
    initial=np.exp(-.5*(distance/tolerance)**2).mean(1)+.08*roi_agreement(candidates,rows,cols,boxes,box_scores)
    if line_context is not None:
        from .line_prior import grid_line_score
        shortlisted=np.argsort(-initial)[:1024]
        evidence=grid_line_score(candidates[shortlisted],rows,cols,line_context)
        updated=np.full_like(initial,-1e4)
        updated[shortlisted]=initial[shortlisted]+config.line_score_weight*evidence.mean(-1)
        initial=updated
    # Visit more than the old top16 and discard near-identical fits BEFORE
    # spending the shortlist on them; include explicit adjacent origins.
    pre=[]
    for index in np.argsort(-initial):
        h,_=canonicalize(candidates[index],None,rows,cols)
        pre.append({'homography':h})
        if len(pre)>=config.board_preselection_limit*8:break
    pre=distinct_candidates(pre,rows,cols,config.board_preselection_limit)
    shifted=[]
    for item in pre[:config.board_hypotheses]:
        for dc,dr in ((-1,0),(1,0),(0,-1),(0,1)):
            shift=np.array([[1.,0.,dc/(cols-1)],[0.,1.,dr/(rows-1)],[0.,0.,1.]])
            h=item['homography']@shift
            if valid_homographies(h,shape)[0]:shifted.append({'homography':h})
    pre+=shifted
    for item in pre:
        h=item['homography'];xy=project(h,uv)
        d=cv2.remap(field,xy[:,0].astype(np.float32).reshape(1,-1),xy[:,1].astype(np.float32).reshape(1,-1),
                    cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1000).ravel()
        tol=(.3*local_spacing(h,uv,rows,cols)).clip(.8,6)
        item['pre_score']=float(np.exp(-.5*(d/tol)**2).mean())+config.board_mask_score_weight*mask_iou(h,rows,cols,board_probability,valid_pixels)
        if line_context is not None:
            item['pre_score']+=config.line_score_weight*float(grid_line_score(h,rows,cols,line_context).mean())
    pre.sort(key=lambda x:x['pre_score'],reverse=True)
    pre=distinct_candidates(pre,rows,cols,config.board_refit_limit)
    fitted=[]
    for item in pre:
        h=item['homography']
        for _ in range(config.heatmap_fit_iterations):
            assignment,residual,_=assign_grid(h,uv,peaks,confidence,rows,cols,config.board_dedup_radius)
            valid=assignment>=0
            if valid.sum()<4:break
            weights=confidence[assignment[valid]]/(1+residual[valid]**2)
            if line_context is None:
                proposal=fit_projective(uv[valid],peaks[assignment[valid]],weights)
            else:
                from .line_prior import robust_projective
                step=float(np.median(local_spacing(h,uv,rows,cols)))
                proposal=robust_projective(uv[valid],peaks[assignment[valid]],weights,h,step)
            if proposal is None or not valid_homographies(proposal,shape)[0]:break
            h=proposal
        if line_context is not None:
            from .line_prior import line_intersections, robust_projective
            assignment,residual,_=assign_grid(h,uv,peaks,confidence,rows,cols,config.board_dedup_radius)
            valid=assignment>=0
            intersections,line_weight=line_intersections(h,rows,cols,line_context)
            usable=line_weight>.08
            if config.line_intersection_weight>0 and valid.sum()>=4 and usable.sum()>=4:
                observed_weight=confidence[assignment[valid]]
                observed_weight=observed_weight/max(float(np.percentile(observed_weight,75)),1e-8)
                all_uv=np.r_[uv[valid],uv[usable]]
                all_xy=np.r_[peaks[assignment[valid]],intersections[usable]]
                weight=np.r_[observed_weight,config.line_intersection_weight*line_weight[usable]]
                step=float(np.median(local_spacing(h,uv,rows,cols)))
                refined=robust_projective(all_uv,all_xy,weight,h,step)
                if valid_homographies(refined,shape)[0] and pattern_domain_valid(refined,rows,cols):h=refined
        assignment,residual,kept=assign_grid(h,uv,peaks,confidence,rows,cols,config.board_dedup_radius)
        valid=assignment>=0
        if valid.sum()<max(4,math.ceil(rows*cols*config.heatmap_min_support)):continue
        if not pattern_domain_valid(h,rows,cols):continue
        span=np.ptp(uv[valid],axis=0)
        if span.min()<.2:continue
        support=float(valid.mean());explained=float(confidence[assignment[valid]].sum()/max(confidence.sum(),1e-8))
        error=float(residual[valid].mean());agreement=float(roi_agreement(h,rows,cols,boxes,box_scores)[0])
        overlap=mask_iou(h,rows,cols,board_probability,valid_pixels)
        suppressed=1-float(kept.mean())
        statistics=[support,explained,error,agreement,overlap,float(span[0]),float(span[1]),suppressed]
        score=support+.2*explained-.03*error+.08*agreement+config.board_mask_score_weight*overlap
        axes=np.zeros(2)
        if line_context is not None:
            axes=grid_line_score(h,rows,cols,line_context)[0]
            if axes.min()<config.line_min_axis_score:continue
            score+=config.line_score_weight*float(axes.mean())
        h,assignment=canonicalize(h,assignment,rows,cols)
        fitted.append({'homography':h,'assignment':assignment,'statistics':statistics,'score':score,
                       'support':support,'fit_residual_cells':error*.4,'suppressed_peaks':int((~kept).sum()),
                       'line_axis_scores':axes})
    fitted.sort(key=lambda x:x['score'],reverse=True)
    if config.board_origin_search:
        from .origin_search import complete_origins
        return complete_origins(fitted,peaks,confidence,rows,cols,shape,boxes,box_scores,
            board_probability,valid_pixels,config,line_context),fallback
    return distinct_candidates(fitted,rows,cols,config.board_hypotheses),fallback


@torch.no_grad()
def decode_board_proposals(logits, raw_offsets, board_logits, specs, image_sizes, scale, boxes, box_scores, config):
    probability=logits.float().sigmoid();board=board_logits.float().sigmoid()
    maxima=F.max_pool2d(probability,3,1,1)
    batch,_,height,width=probability.shape
    yy,xx=torch.meshgrid(torch.arange(height,device=logits.device),torch.arange(width,device=logits.device),indexing='ij')
    native=(torch.stack((xx,yy),-1)*4+.5)/scale-.5
    inside=(native[None]<image_sizes[:,None,None,[1,0]]).all(-1)
    raw_map=probability*(probability==maxima)*inside[:,None]
    gate=config.board_gate_floor+(1-config.board_gate_floor)*board
    ranked=raw_map*gate
    offsets=.5*raw_offsets.float().tanh()
    kmax=config.board_hypotheses;nmax=int((specs[:,0]*specs[:,1]).max())
    output={
        'homographies':torch.zeros(batch,kmax,3,3,device=logits.device),
        'valid':torch.zeros(batch,kmax,dtype=torch.bool,device=logits.device),
        'statistics':torch.zeros(batch,kmax,8,device=logits.device),
        'geometric_scores':torch.full((batch,kmax),-1e4,device=logits.device),
        'assignments':torch.full((batch,kmax,nmax),-1,dtype=torch.long,device=logits.device),
        'fallback_homography':torch.zeros(batch,3,3,device=logits.device),
        'raw_num_peaks':torch.zeros(batch,dtype=torch.long,device=logits.device),
        'num_peaks':torch.zeros(batch,dtype=torch.long,device=logits.device),
        'suppressed_peaks':torch.zeros(batch,kmax,dtype=torch.long,device=logits.device),
        'peaks':[], 'peak_confidences':[],
    }
    transform=np.array([[4/float(scale[0]),0,.5/float(scale[0])-.5],
                        [0,4/float(scale[1]),.5/float(scale[1])-.5],[0,0,1.]])
    for i,(rows,cols) in enumerate(specs.tolist()):
        count=min(config.heatmap_max_peaks,rows*cols*3,height*width)
        _,index=ranked[i,0].flatten().topk(count)
        raw=raw_map[i,0].flatten()[index]
        threshold=max(config.heatmap_peak_threshold,float(raw_map[i].max())*.2)
        keep=raw>=threshold
        output['raw_num_peaks'][i]=keep.sum()
        keep &= board[i,0].flatten()[index]>=config.board_mask_reject_threshold
        index=index[keep]
        confidence=ranked[i,0].flatten()[index]
        order=confidence.argsort(descending=True);index=index[order];confidence=confidence[order]
        points=torch.stack((index%width,index//width),-1).float()+offsets[i].flatten(1).T[index]
        feature_boxes=(((boxes[i].reshape(-1,2,2)+.5)*scale-.5)/4).reshape(-1,4)
        candidates,fallback=propose_grids(points.cpu().numpy(),confidence.cpu().numpy(),rows,cols,(height,width),
                                        feature_boxes.cpu().numpy(),box_scores[i].cpu().numpy(),
                                        board[i,0].cpu().numpy(),inside[i].cpu().numpy(),config)
        output['num_peaks'][i]=len(points)
        output['peaks'].append(((points*4+.5)/scale-.5))
        output['peak_confidences'].append(confidence)
        output['fallback_homography'][i]=torch.as_tensor(transform@fallback['homography'],device=logits.device,dtype=torch.float32)
        output['homographies'][i]=output['fallback_homography'][i]
        for k,candidate in enumerate(candidates):
            output['valid'][i,k]=True
            output['homographies'][i,k]=torch.as_tensor(transform@candidate['homography'],device=logits.device,dtype=torch.float32)
            output['statistics'][i,k]=torch.tensor(candidate['statistics'],device=logits.device)
            output['geometric_scores'][i,k]=candidate['score']
            output['assignments'][i,k,:rows*cols]=torch.as_tensor(candidate['assignment'],device=logits.device)
            output['suppressed_peaks'][i,k]=candidate['suppressed_peaks']
    return output
