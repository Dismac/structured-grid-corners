"""Small full-board candidate scorer and GT-only auxiliary supervision."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .board_grid import board_polygon, fit_projective, grid_coordinates, mask_iou, project,pattern_domain_valid
from .geometry import sample_native


class BoardCandidateScorer(nn.Module):
    def __init__(self, channels, patch_size=12):
        super().__init__()
        self.patch_size=patch_size
        self.encode=nn.Sequential(nn.Conv2d(channels+2,16,1),nn.SiLU(),
                                  nn.Conv2d(16,16,3,padding=1,groups=16),nn.SiLU(),
                                  nn.AdaptiveAvgPool2d((3,3)))
        self.score=nn.Sequential(nn.Linear(16*9+2,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, feature, board_logits, homographies, specs, image_sizes, scale):
        with torch.autocast(device_type=feature.device.type,enabled=False):
            batch,count=homographies.shape[:2]
            axis=torch.linspace(0,1,self.patch_size,device=feature.device)
            yy,xx=torch.meshgrid(axis,axis,indexing='ij')
            unit=torch.stack((xx,yy),-1)[None]
            # One square of physical border plus a small exterior context ring.
            margin=1.3/(specs[:,[1,0]].float()-1)
            uv=unit*(1+2*margin[:,None,None])-margin[:,None,None]
            homogeneous=F.pad(uv,(0,1),value=1)
            mapped=torch.einsum('bkij,bhwj->bkhwi',homographies.float(),homogeneous)
            z=mapped[...,2:]
            safe_z=torch.where(z>=0,1.,-1.)*z.abs().clamp_min(1e-5)
            native=mapped[...,:2]/safe_z
            feature_xy=((native+.5)*scale-.5)/4
            values=sample_native(feature.float(),feature_xy)
            region=sample_native(board_logits.float().sigmoid(),feature_xy)
            inside=((native>=0)&(native<image_sizes[:,None,None,None,[1,0]])).all(-1).float()
            inputs=torch.cat((values,region,inside[:,:,None]),dim=2)
            descriptor=self.encode(inputs.reshape(batch*count,*inputs.shape[2:])).flatten(1).reshape(batch,count,-1)
            specification=(specs.float().log()/4)[:,None].expand(-1,count,-1)
            inputs=torch.cat((descriptor,specification),dim=-1)
            return self.score(inputs).squeeze(-1)


@torch.no_grad()
def ground_truth_boards(batch, feature_shape, scale):
    """Complete pattern extent, independent of photometric visibility labels.

    Source UV is built AFTER the dataset's canonical row/column permutation.
    Physical pattern extends one square beyond the inner-corner envelope.
    Targets never enter the inference proposal function.
    """
    points=batch['points'].detach().float().cpu().numpy()
    specs=batch['specs'].tolist()
    height,width=feature_shape
    s=scale.detach().cpu().numpy()
    transform=np.array([[s[0]/4,0,(.5*s[0]-.5)/4],
                        [0,s[1]/4,(.5*s[1]-.5)/4],[0,0,1.]])
    homographies=[];masks=[];valid=[]
    for xy,(rows,cols) in zip(points,specs):
        h=fit_projective(grid_coordinates(rows,cols),xy[:rows*cols])
        good=h is not None and pattern_domain_valid(h,rows,cols)
        if good:
            corners=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
            denominator=np.c_[corners,np.ones(4)]@h[2]
            good=bool((denominator>1e-6).all() or (denominator<-1e-6).all())
        if not good:h=np.eye(3)
        mask=board_polygon(transform@h,rows,cols,(height,width)) if good else np.zeros((height,width),np.uint8)
        homographies.append(h);masks.append(mask);valid.append(good)
    device=batch['points'].device
    return {'homographies':torch.tensor(np.stack(homographies),device=device,dtype=torch.float32),
            'mask':torch.tensor(np.stack(masks)[:,None],device=device,dtype=torch.float32),
            'valid':torch.tensor(valid,device=device,dtype=torch.bool)}


def hard_negative_candidates(truth, specs):
    batch=len(specs);device=specs.device
    # First candidate is positive. All alternatives have a different origin
    # or a wrong grid step. These tensors are LOSS-ONLY.
    shifts=[(0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    transforms=torch.eye(3,device=device)[None,None].repeat(batch,len(shifts)+2,1,1)
    for k,(dc,dr) in enumerate(shifts):
        transforms[:,k,0,2]=dc/(specs[:,1].float()-1)
        transforms[:,k,1,2]=dr/(specs[:,0].float()-1)
    transforms[:,-2,0,0]=2;transforms[:,-2,0,2]=-.5
    transforms[:,-1,1,1]=2;transforms[:,-1,1,2]=-.5
    return truth['homographies'][:,None]@transforms


def select_hypothesis(proposals, rank_logits, specs, config):
    score=proposals['geometric_scores']+config.board_rank_score_weight*rank_logits.float().tanh()
    if 'topology_bonus' in proposals:
        score=score+config.topology_score_weight*proposals['topology_bonus']
    score=score.masked_fill(~proposals['valid'],-1e4)
    selected=score.argmax(1)
    batch=torch.arange(len(specs),device=score.device)
    fitted=proposals['valid'].any(1)
    h=proposals['homographies'][batch,selected]
    h=torch.where(fitted[:,None,None],h,proposals['fallback_homography'])
    with torch.no_grad():
        origin_gap=torch.ones(len(specs),device=score.device)
        ambiguous=torch.zeros_like(fitted)
        for i,(rows,cols) in enumerate(specs.tolist()):
            uv=np.array([[0,0],[1,0],[1,1],[0,1],[.5,.5]],float)
            chosen=h[i].detach().cpu().numpy()
            reference=project(chosen,uv)
            center=np.array([[.5,.5]])
            step=min(np.linalg.norm(project(chosen,center+[1/(cols-1),0])-project(chosen,center)),
                     np.linalg.norm(project(chosen,center+[0,1/(rows-1)])-project(chosen,center)))
            competitors=[]
            for k in range(score.shape[1]):
                if not proposals['valid'][i,k] or k==int(selected[i]):continue
                candidate=proposals['homographies'][i,k].detach().cpu().numpy()
                if np.linalg.norm(project(candidate,uv)-reference,axis=1).mean()>config.board_origin_separation*max(step,1e-5):
                    competitors.append(score[i,k])
            if competitors:
                origin_gap[i]=score[i,selected[i]]-torch.stack(competitors).max()
                ambiguous[i]=origin_gap[i]<config.board_ambiguity_margin
    statistics=proposals['statistics'][batch,selected]
    matched=proposals['assignments'][batch,selected]>=0
    extent_valid=fitted&(statistics[:,4]>=config.board_min_extent_iou)
    result={'homography':h,'fit_valid':fitted,'origin_valid':fitted&~ambiguous,
            'origin_ambiguous':ambiguous,'origin_score_gap':origin_gap,
            'extent_valid':extent_valid,'mask_iou':statistics[:,4],
            'support':statistics[:,0]*fitted,'fit_residual_cells':statistics[:,2]*.4*fitted,
            'num_peaks':proposals['num_peaks'],'raw_num_peaks':proposals['raw_num_peaks'],
            'matched_mask':matched&fitted[:,None],
            'assignment':proposals['assignments'][batch,selected],
            'suppressed_peaks':proposals['suppressed_peaks'][batch,selected],
            'selected_index':selected,'scores':score,'rank_logits':rank_logits,
            'calibration_valid':fitted&~ambiguous&extent_valid}
    if 'line_axis_scores' in proposals:
        result['line_axis_scores']=proposals['line_axis_scores'][batch,selected]
        for field in ('strong_num_peaks','weak_num_peaks','line_only_num_peaks','effective_peak_threshold'):
            result[field]=proposals[field]
    if config.board_origin_search:
        from .origin_search import reduce_ranked_origins
        result=reduce_ranked_origins(proposals,result,specs,config)
    return result


def board_losses(outputs,batch):
    zero=outputs['points'].sum()*0
    if outputs.get('board_mask_logits') is None:
        return {'board_mask':zero,'board_candidate':zero}
    logits=outputs['board_mask_logits'].float()
    truth=outputs.get('board_truth')
    if truth is None:truth=ground_truth_boards(batch,logits.shape[-2:],outputs['global_scale'])
    yy,xx=torch.meshgrid(torch.arange(logits.shape[-2],device=logits.device),
                         torch.arange(logits.shape[-1],device=logits.device),indexing='ij')
    native=(torch.stack((xx,yy),-1)*4+.5)/outputs['global_scale']-.5
    valid=(native[None]<batch['image_sizes'][:,None,None,[1,0]]).all(-1)[:,None]
    valid=valid&truth['valid'][:,None,None,None]
    target=truth['mask']
    pixel_bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    positive=(target*valid).sum((1,2,3));negative=((1-target)*valid).sum((1,2,3))
    pos_weight=(negative/positive.clamp_min(1)).clamp(1,20)
    weights=torch.where(target>.5,pos_weight[:,None,None,None],torch.ones_like(target))*valid
    bce=(pixel_bce*weights).sum()/weights.sum().clamp_min(1)
    probability=logits.sigmoid()*valid
    dice=1-(2*(probability*target).sum((1,2,3))+1)/(probability.sum((1,2,3))+(target*valid).sum((1,2,3))+1)
    dice=(dice*truth['valid']).sum()/truth['valid'].sum().clamp_min(1)
    rank=outputs.get('board_aux_rank_logits')
    if rank is not None:
        loss=F.cross_entropy(rank.float(),torch.zeros(len(rank),device=rank.device,dtype=torch.long),reduction='none')
        candidate=(loss*truth['valid']).sum()/truth['valid'].sum().clamp_min(1)
    else:
        candidate=zero
    return {'board_mask':bce+dice,'board_candidate':candidate}


@torch.no_grad()
def final_extent_consistency(homography, board_logits, specs, image_sizes, scale):
    probability=board_logits.float().sigmoid().cpu().numpy()[:,0]
    height,width=probability.shape[-2:]
    yy,xx=np.mgrid[:height,:width]
    s=scale.detach().cpu().numpy()
    transform=np.array([[s[0]/4,0,(.5*s[0]-.5)/4],[0,s[1]/4,(.5*s[1]-.5)/4],[0,0,1.]])
    scores=[]
    for h,p,(rows,cols),size in zip(homography.detach().cpu().numpy(),probability,specs.tolist(),image_sizes.tolist()):
        native_x=(xx*4+.5)/s[0]-.5;native_y=(yy*4+.5)/s[1]-.5
        valid=(native_x<size[1])&(native_y<size[0])
        scores.append(mask_iou(transform@h,rows,cols,p,valid))
    return torch.tensor(scores,device=homography.device,dtype=torch.float32)
