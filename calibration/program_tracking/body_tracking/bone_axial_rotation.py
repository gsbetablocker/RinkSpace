"""Time-continuous axial roll about shaped limb bones with an unchanged distal rigid pose."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

@dataclass(frozen=True)
class BoneAxialRotation:
    chains: np.ndarray
    axes: np.ndarray
    controls: np.ndarray

    def __post_init__(self):
        chains=np.asarray(self.chains);axes=np.asarray(self.axes,float);controls=np.asarray(self.controls,float)
        if (chains.ndim!=2 or not len(chains) or chains.shape[1]!=3 or not np.issubdtype(chains.dtype,np.integer) or
                (chains<1).any() or len(np.unique(chains))!=chains.size or
                axes.shape!=(len(chains),2,3) or controls.ndim!=3 or controls.shape[1:]!=(len(chains),2) or
                not np.isfinite(controls).all() or not np.isfinite(axes).all() or
                not np.allclose(np.linalg.norm(axes,axis=-1),1.,atol=1e-8,rtol=0)):
            raise ValueError('Invalid limb axial rotation parameters')
        for name,value in [('chains',chains),('axes',axes),('controls',controls)]:
            a=value.copy();a.setflags(write=False);object.__setattr__(self,name,a)

    def apply(self,rotation,basis,blocks=None):
        n,j=rotation.shape[:2]
        if self.chains.max()>=j or basis.shape!=(n,len(self.controls)):
            raise ValueError('Axial rotations do not match native pose spline')
        theta=(basis@self.controls.reshape(len(self.controls),-1)).reshape(n,-1,2)
        matrices=Rotation.from_rotvec((theta[...,None]*self.axes).reshape(-1,3)).as_matrix().reshape(n,-1,2,3,3)
        for i,(top,middle,end) in enumerate(self.chains):
            a,b=matrices[:,i,0],matrices[:,i,1]
            rotation[:,top]=rotation[:,top]@a
            rotation[:,middle]=a.transpose(0,2,1)@rotation[:,middle]@b
            rotation[:,end]=b.transpose(0,2,1)@rotation[:,end]
            if blocks is not None:
                blocks[:,:,top]=a.transpose(0,2,1)[:,None]@blocks[:,:,top]
                blocks[:,:,middle]=b.transpose(0,2,1)[:,None]@blocks[:,:,middle]
    def packet(self):
        return dict(axial_bone_chains=self.chains,axial_bone_axes=self.axes,axial_bone_angle_controls=self.controls)
