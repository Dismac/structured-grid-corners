"""Separate local image evidence from confidence in the selected grid."""
import torch
from torch import nn
from torch.nn import functional as F


class EvidenceHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
        self.grid = nn.Sequential(nn.Linear(dimension+4,24),nn.SiLU(),nn.Linear(24,1))
        for layer in (self.local[-1], self.grid[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, point, row, col, board, fit):
        with torch.autocast(device_type=point.device.type,enabled=False):
            local=self.local(torch.cat((point,row,col),-1).float()).squeeze(-1)
            stats=torch.stack((fit['support'],fit['mask_iou'],fit['origin_score_gap'].clamp(0,1),
                               fit['fit_residual_cells'].clamp(0,1)),-1)
            grid=self.grid(torch.cat((board.float(),stats.float()),-1)).flatten()
            return dict(local_logit=local,grid_logit=grid,local_probability=local.sigmoid(),
                        grid_probability=grid.sigmoid())


def evidence_losses(output,batch,target,valid,permutations):
    head,ref=output['evidence'],output['refinement']
    with torch.no_grad():
        raw_support=batch.get('photometric_support',batch.get('visibility',batch['point_mask']))
        support=raw_support.clone()
        for b,perm in enumerate(permutations):
            support[b,:len(perm)]=raw_support[b,perm]
        # Two distinct gradient directions that actually intersect near the labelled point.
        g=ref['gradients'].detach()
        norm=g.norm(dim=-1)
        distance=((ref['observation_positions']-target[:,:,None])*g).sum(-1).abs()/norm.clamp_min(1e-6)
        good=ref['valid_observations']*torch.exp(-.5*(distance/1.5).square())
        moments=torch.einsum('bnk,bnki,bnkj->bnij',good,g,g)/ref['valid_observations'].sum(-1).clamp_min(1)[...,None,None]
        weakest=torch.linalg.eigvalsh(moments.float())[...,0].clamp_min(0)
        local_target=support.float()*weakest/(weakest+.01**2)
        norm_error=(output['grid_points']-target).norm(dim=-1)/output['grid_spacing'].clamp_min(1)
        grid_target=torch.exp(-4*(norm_error*valid).sum(1)/valid.sum(1).clamp_min(1))
    local_loss=F.binary_cross_entropy_with_logits(head['local_logit'][valid],local_target[valid]) if valid.any() else head['local_logit'].sum()*0
    # Coarse fit statistics refer to the image hypothesis, so exclude teacher-substituted H.
    grid_valid=valid.any(1)&~output['teacher_mask']
    grid_loss=F.binary_cross_entropy_with_logits(head['grid_logit'][grid_valid],grid_target[grid_valid]) if grid_valid.any() else head['grid_logit'].sum()*0
    return local_loss,grid_loss


@torch.no_grad()
def shared_grid_factor(h,uv,points,proposals,fit,local,mask):
    """Conditional linearized uncertainty (px) from matched peaks, given this lattice.
    Each [N,2,8] factor L exposes cross-covariance L_i L_j^T without storing N².
    Discrete identity ambiguity cannot be represented by this covariance.
    """
    batch,nodes=mask.shape
    uv=uv.double()
    # Coordinate chart is H / H[2,2]. Columns use row-major free entries of H.
    h=h.double()
    scale=h[:,2,2]
    chart_ok=scale.abs()>1e-9
    h=h/torch.where(chart_ok,scale,1.)[:,None,None]
    uv1=torch.cat((uv,torch.ones_like(uv[:,:,:1])),-1)
    homogeneous=uv1@h.transpose(1,2)
    w=homogeneous[:,:,2:]
    safe=torch.where(w.abs()>1e-8,w,1.)
    p=homogeneous[:,:,:2]/safe
    a=uv1/safe
    z=torch.zeros_like(a)
    j=torch.stack((torch.cat((a,z,-p[:,:,0:1]*a[:,:,:2]),-1),
                   torch.cat((z,a,-p[:,:,1:2]*a[:,:,:2]),-1)),2)
    factor=points.new_zeros((batch,nodes,2,8))
    usable=torch.zeros(batch,dtype=torch.bool,device=h.device)
    for b in range(batch):
        matched=mask[b]&fit['matched_mask'][b]
        if not fit['calibration_valid'][b] or not chart_ok[b] or matched.sum()<6:
            continue
        indices=fit['assignment'][b,matched]
        peaks=proposals['peaks'][b][indices].double()
        residual=peaks-p[b,matched]
        weight=local[b,matched].double().clamp(.02,1)
        obs=j[b,matched]*weight.sqrt()[:,None,None]
        design=obs.flatten(0,1)
        # Normalize parameter units before conditioning checks.
        units=design.norm(dim=0).clamp_min(1e-12)
        design=design/units
        normal=design.T@design
        if not torch.isfinite(normal).all() or torch.linalg.eigvalsh(normal)[0]<1e-7:
            continue
        chol,info=torch.linalg.cholesky_ex(normal)
        if info!=0:
            continue
        sigma=((weight*residual.square().sum(1)).sum()/(2*len(indices)-8)).clamp_min(.25).sqrt()
        query=(j[b]/units).reshape(-1,8)
        projected=torch.linalg.solve_triangular(chol,query.T,upper=False).T*sigma
        if not torch.isfinite(projected).all():
            continue
        factor[b]=projected.reshape(nodes,2,8).float()*mask[b,:,None,None]
        usable[b]=True
    return factor,usable
