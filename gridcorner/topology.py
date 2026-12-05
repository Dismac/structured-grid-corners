"""Sparse integer relations between P4 peaks. All grid proposals are image-only."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import sample_native
from .heatmap import fit_projective, project
from .board_grid import pattern_domain_valid
from .origin_search import evaluate_origin


# Class 12 is the null relation (background, duplicate or beyond two cells).
# Other classes encode (delta_column, delta_row) within a 5 x 5 stencil.
NULL = 12
CLASSES = 25


def axis_basis(count, reference):
    t = torch.linspace(-1, 1, count, device=reference.device)
    return torch.stack((t, t.square(), *(f(t * w * torch.pi) for w in (1, 2, 3)
                        for f in (torch.sin, torch.cos))), -1)


class PeakTopology(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(channels + 7, 32), nn.LayerNorm(32), nn.SiLU())
        self.edge = nn.Sequential(nn.Linear(68, 48), nn.SiLU(), nn.Linear(48, CLASSES))
        self.axis = nn.Linear(32, 16)
        for layer in (self.edge[-1], self.axis):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, feature, xy, confidence, rows, cols, extent, neighbors):
        # xy and extent both use P4 pixel centers. GT is never required here.
        with torch.autocast(device_type=feature.device.type, enabled=False):
            xy = xy.float()
            m = len(xy)
            if m:
                local = sample_native(feature.float(), xy[None, :, None, None])[0, :, :, 0, 0]
                lo, hi = xy.amin(0), xy.amax(0)
            else:
                local = xy.new_empty(0, feature.shape[1])
                lo = hi = xy.new_zeros(2)
            metadata = torch.cat((xy / extent.clamp_min(1), (xy-lo)/(hi-lo).clamp_min(1),
                                  confidence.float()[:, None], xy.new_tensor([rows, cols]).log().expand(m, 2)), -1)
            node = self.node(torch.cat((local, metadata), -1))
            weights = self.axis(node).reshape(m, 2, 8)
            col_logits = weights[:, 0] @ axis_basis(cols, xy).T
            row_logits = weights[:, 1] @ axis_basis(rows, xy).T
            k = min(neighbors, max(0, m-1))
            if k:
                distance = torch.cdist(xy, xy)
                distance.fill_diagonal_(float('inf'))
                nearest, dest = distance.topk(k, largest=False)
                pitch = nearest[:, :min(4,k)].median(1).values.clamp_min(1)
            else:
                dest = torch.empty((m,0), dtype=torch.long, device=xy.device)
                pitch = xy.new_ones(m)
            delta = xy[dest] - xy[:, None]
            geometry = torch.cat((delta/pitch[:,None,None], delta/extent.clamp_min(1)), -1).clamp(-12,12)
            edges = torch.cat((node[:,None].expand(-1,k,-1), node[dest], geometry), -1)
            return dict(xy=xy, dest=dest, edge=self.edge(edges), col=col_logits, row=row_logits)


def relation_losses(graph, gt, rows, cols):
    """GT and peaks use P4 coordinates. At most one observed peak owns a GT ID."""
    xy, dest = graph['xy'], graph['dest']
    zero = graph['edge'].sum()*0 + graph['col'].sum()*0
    if not len(xy):
        return zero, zero
    with torch.no_grad():
        grid = gt.reshape(rows, cols, 2)
        dx = torch.diff(grid, dim=1).norm(dim=-1)
        dy = torch.diff(grid, dim=0).norm(dim=-1)
        pitch = torch.minimum(torch.cat((dx,dx[:,-1:]),1), torch.cat((dy,dy[-1:]),0)).flatten()
        distances = torch.cdist(xy, gt)
        near, ids = distances.min(1)
        good = (near <= (.30*pitch[ids]).clamp(.5,3.0)) & (distances.argmin(0)[ids] == torch.arange(len(xy),device=xy.device))
        col, row = ids % cols, ids // cols
        dc, dr = col[dest]-col[:,None], row[dest]-row[:,None]
        related = good[:,None] & good[dest] & (dc.abs()<=2) & (dr.abs()<=2)
        label = torch.where(related, (dr+2)*5+dc+2, NULL)
    axis_loss = (F.cross_entropy(graph['col'][good],col[good])+F.cross_entropy(graph['row'][good],row[good]))*.5 if good.any() else zero
    if not label.numel():
        return zero, axis_loss
    losses = F.cross_entropy(graph['edge'].flatten(0,1),label.flatten(),reduction='none')
    positive = label.flatten()!=NULL
    parts = [losses[mask].mean() for mask in (positive,~positive) if mask.any()]
    return torch.stack(parts).mean(), axis_loss


def probabilities(graph):
    return tuple(graph[key].detach().softmax(-1).cpu().numpy() for key in ('edge','col','row'))


def integer_components(dest, edge, rows, cols, threshold):
    """Join confident compatible components; validate redundant edges independently."""
    m = len(dest)
    if not dest.size:
        return []
    best = edge.argmax(-1)
    votes = {}
    for i,j in zip(*np.nonzero((best!=NULL) & (edge.max(-1)>=threshold))):
        other = int(dest[i,j])
        code = best[i,j]
        shift = np.array([code%5-2, code//5-2])
        pair = tuple(sorted((int(i),other)))
        score = float(edge[i,j,code])
        if pair not in votes or score>votes[pair][0]:
            votes[pair] = (score,shift if i==pair[0] else -shift)
    owner = list(range(m))
    groups = {i:{i:np.zeros(2,dtype=int)} for i in owner}
    for (a,b),(_,delta) in sorted(votes.items(),key=lambda item:-item[1][0]):
        left,right = owner[a],owner[b]
        if left==right:
            continue
        shift = groups[left][a]+delta-groups[right][b]
        moved = {i:p+shift for i,p in groups[right].items()}
        combined = np.array([*groups[left].values(),*moved.values()])
        if np.any(np.ptp(combined,axis=0)>=[cols,rows]) or len(set(map(tuple,combined)))!=len(combined):
            continue
        groups[left].update(moved)
        del groups[right]
        for i in moved:
            owner[i]=left
    components=[]
    for nodes in groups.values():
        if len(nodes)<6:
            continue
        checks = [np.array_equal(nodes[b]-nodes[a],delta) for (a,b),(_,delta) in votes.items() if a in nodes and b in nodes]
        ids, uv = np.array(list(nodes)), np.array(list(nodes.values()))
        if sum(checks)>=len(ids) and np.mean(checks)>=.8 and np.ptp(uv,axis=0).min()>=1:
            components.append((ids,uv-uv.min(0)))
    return sorted(components,key=lambda group:-len(group[0]))


def phase_support(h, rows, cols, gray, valid):
    """Agreement of interior cell-center intensities with alternating polarity."""
    if not pattern_domain_valid(h,rows,cols):
        return 0.
    r,c = np.mgrid[:rows-1,:cols-1]
    uv=np.stack(((c.ravel()+.5)/(cols-1),(r.ravel()+.5)/(rows-1)),-1)
    xy=project(h,uv)
    height,width=gray.shape
    inside=np.isfinite(xy).all(1)&(xy>=0).all(1)&(xy<[width-.5,height-.5]).all(1)
    p=np.rint(xy[inside]).astype(int)
    if not len(p):
        return 0.
    keep=valid[p[:,1],p[:,0]]
    values=gray[p[keep,1],p[keep,0]]
    pattern=(1-2*((r+c).ravel()%2))[inside][keep]
    if len(values)<4 or np.unique(pattern).size<2:
        return 0.
    # Bounded, low contrast makes this cue abstain. Polarity may invert in IR.
    contrast=abs(np.median(values[pattern==1])-np.median(values[pattern==-1]))
    return float(np.clip(contrast/(.05+np.ptp(values)),0,1))


def graph_candidates(points, confidence, dest, probs, rows, cols, shape, boxes, box_scores,
                     region, valid, config, context, gray):
    edge,col,row=probs
    results=[]
    for ids,uv in integer_components(dest,edge,rows,cols,config.topology_edge_threshold)[:2]:
        # The graph fixes relative integer spacing. Absolute translations remain discrete.
        initial,inliers=cv2.findHomography(uv.astype(float),points[ids].astype(float),cv2.RANSAC,1.25)
        if initial is None or inliers is None:
            continue
        ok=inliers.ravel().astype(bool)
        if ok.sum()<6 or ok.mean()<.7:
            continue
        ids,uv=ids[ok],uv[ok]
        uv=uv-uv.min(0)
        h=fit_projective(uv,points[ids],confidence[ids])
        if h is None:
            continue
        for dr in range(rows-int(uv[:,1].max())):
            for dc in range(cols-int(uv[:,0].max())):
                transform=np.array([[cols-1,0,-dc],[0,rows-1,-dr],[0,0,1.]])
                full=h@transform
                item=evaluate_origin(full,points,confidence,rows,cols,shape,boxes,box_scores,region,valid,config,context)
                if item is None:
                    continue
                # Include full-board extent before pruning translations from a partial component.
                phase=phase_support(item['homography'],rows,cols,gray,valid)
                item.update(origin_parent_index=-2,origin_shift_cells=[dc,dr])
                results.append((item,phase))
    if not results:
        return []
    assignments=np.stack([item['assignment'] for item,_ in results])
    bonus=score_assignments(assignments,dest,probs,rows,cols)
    # Phase only shortlists graph origins. Both sources get the same final scoring rule.
    scores=[item['score']+config.topology_score_weight*b+.15*phase
            for (item,phase),b in zip(results,bonus)]
    order=np.argsort(-np.array(scores),kind='stable')
    distinct=[]
    for k in order:
        item=results[k][0]
        if not any(np.array_equal(item['assignment'],old['assignment']) for old in distinct):
            distinct.append(item)
            if len(distinct)==config.topology_quota:
                break
    return distinct


def score_assignments(assignments, dest, probs, rows, cols):
    """Centered probabilities: a uniform untrained head contributes exactly zero."""
    edge,col,row=probs
    m=len(dest)
    if not len(assignments) or not dest.size:
        return np.zeros(len(assignments))
    # Raster node -> peak is injective; invert it for each candidate.
    inverse=np.full((len(assignments),m),-1,int)
    batch,node=np.nonzero(assignments>=0)
    inverse[batch,assignments[batch,node]]=node
    known=inverse>=0
    ids=np.maximum(inverse,0)
    c,r=ids%cols,ids//cols
    p=np.arange(m)
    unary=(col[p,c]-1/cols+row[p,r]-1/rows)*.5
    unary=(unary*known).sum(1)/np.maximum(known.sum(1),1)
    dc,dr=c[:,dest]-c[:,:,None],r[:,dest]-r[:,:,None]
    comparable=known[:,:,None]&known[:,dest]&(np.abs(dc)<=2)&(np.abs(dr)<=2)
    code=np.clip((dr+2)*5+dc+2,0,24)
    likelihood=edge[p[:,None],np.arange(dest.shape[1]),code]-1/CLASSES
    pair=(likelihood*comparable).sum((1,2))/np.maximum(comparable.sum((1,2)),1)
    return unary+pair
