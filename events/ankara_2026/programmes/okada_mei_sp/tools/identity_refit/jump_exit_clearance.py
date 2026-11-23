"""Separating-axis margins for paired skin and skate triangles."""
import torch


def margin(left,right):
    e=left.roll(-1,1)-left;f=right.roll(-1,1)-right
    axes=torch.cat([torch.cross(e[:,0],e[:,1],dim=-1)[:,None],torch.cross(f[:,0],f[:,1],dim=-1)[:,None],
        torch.cross(e[:,:,None].expand(-1,3,3,3),f[:,None].expand(-1,3,3,3),dim=-1).reshape(-1,9,3)],1)
    size=axes.norm(dim=-1)
    axes=axes/size[:,:,None].clamp_min(1.e-14)
    p=left@axes.transpose(-1,-2);q=right@axes.transpose(-1,-2)
    sep=torch.maximum(p.amin(1)-q.amax(1),q.amin(1)-p.amax(1))
    return sep.masked_fill(size<1.e-11,-10.).amax(1)

