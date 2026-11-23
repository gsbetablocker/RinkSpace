"""Check the two legs and skates as surfaces throughout each landing exit."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from calibration.program_tracking.body_tracking.programme_anatomy import skin_assignment,hinge_angles
from calibration.program_tracking.body_tracking.programme_anatomy_review import segment_triangle_cross
from jump_exit_refit import EXITS,BASE,OUT
from query_single_motion import ProgrammeMotion
from runner_image_review import write,digest
from review_jump_pose import quant


def intersections(A,B):
    # Conservative cross-group sphere and AABB broad phase before testing the
    # six triangle edges. Return the material witnesses, not a capsule distance.
    ac=A.mean(1);bc=B.mean(1)
    ra=np.linalg.norm(A-ac[:,None],axis=-1).max(1)
    rb=np.linalg.norm(B-bc[:,None],axis=-1).max(1)
    pick=cKDTree(ac).sparse_distance_matrix(cKDTree(bc),ra.max()+rb.max(),output_type='coo_matrix')
    keep=pick.data<=ra[pick.row]+rb[pick.col];i=pick.row[keep];j=pick.col[keep]
    al,ah=A.min(1),A.max(1);bl,bh=B.min(1),B.max(1)
    ok=((al[i]<=bh[j])&(bl[j]<=ah[i])).all(1)
    i=i[ok];j=j[ok];a=A[i];b=B[j];hit=np.zeros(len(i),bool)
    for k in range(3):
        hit|=segment_triangle_cross(a[:,k],a[:,(k+1)%3],b)
        hit|=segment_triangle_cross(b[:,k],b[:,(k+1)%3],a)
    return i[hit],j[hit]


def groups(q,m):
    labels=skin_assignment(m.ref.binding.surface);faces=q['body_faces']
    # Keep lower-body triangles assigned to each anatomical leg. The shared
    # pelvic skin is one continuous surface, not two colliding limbs.
    shell=[faces[np.all(np.isin(labels[faces],side),axis=1)] for side in ((1,4,7,10),(2,5,8,11))]
    skin=q['body_vertices_m']
    sets=[skin[:,idx] for idx in shell]
    for f in (0,1):
        sets.append(np.concatenate([q['shoe_lower_m'][:,f,q['shoe_lower_faces']],q['shoe_upper_m'][:,f,q['shoe_upper_faces']]],1))
    return sets


def check(folder,step=.005):
    m=ProgrammeMotion(folder);report={}
    rest=m.ref.body.J
    axis=np.cross(rest[7]-rest[4],-(rest[10]-rest[7]));axis/=np.linalg.norm(axis)
    for name,lo,hi,on,extended in EXITS:
        t=np.arange(round(lo/step),round(hi/step)+1)*step
        records=[]
        for a in range(0,len(t),8):
            ticks=t[a:a+8];q=m(ticks,surface=True)
            sets=groups(q,m);J=q['native22_m'];Q=q['root_rotation']
            loc=q['body_local_rotation']
            flex,swing=hinge_angles(loc[:,3],axis)
            flex_x,_=hinge_angles(loc[:,3],np.array([1.,0.,0.]))
            rel=(Q.transpose(0,2,1)@(J[:,7]-J[:,8])[...,None])[...,0]
            for i,stamp in enumerate(ticks):
                counts=[]
                for l,r in ((0,1),(0,3),(2,1),(2,3)):
                    A=sets[l][i];B=sets[r][i]
                    counts.append(len(intersections(A,B)[0]))
                records.append(dict(t=round(float(stamp),5),crossings=counts,knee_deg=float(np.rad2deg(flex[i])),
                    knee_x_deg=float(np.rad2deg(flex_x[i])),knee_off_axis_deg=float(np.rad2deg(swing[i])),ankle_deg=float(np.rad2deg(Rotation.from_matrix(loc[i,6]).magnitude())),
                    ankle_left_forward_m=rel[i,[0,2]].tolist()))
        after=[r for r in records if r['t']>=on]
        counts=np.array([r['crossings'] for r in after])
        report[name]=dict(rows=records,source_window=[lo,hi],after_landing_checks=len(after),
            collision_samples_after_landing=(counts>0).sum(0).tolist(),any_after_landing=int((counts.sum(1)>0).sum()),
            knee_after_landing_range_deg=[min(r['knee_deg'] for r in after),max(r['knee_deg'] for r in after)],
            maximum_off_axis_deg=max(r['knee_off_axis_deg'] for r in after))
        print(folder.name,name,{k:v for k,v in report[name].items() if k!='rows'},flush=True)
    write(OUT/(folder.name+'_leg_surfaces.json'),dict(model=digest(folder/'candidate.npz'),step_seconds=step,
          groups=['left skin/right skin','left skin/right skate','left skate/right skin','left skate/right skate'],cases=report))


def views(folder):
    """Pelvis-following views of the posed skin and attached equipment during release."""
    m=ProgrammeMotion(folder);surface=m.ref.binding.surface
    labels=skin_assignment(surface);f=surface.faces
    left=np.isin(labels[f],[1,4,7,10]).sum(1)>=2
    right=np.isin(labels[f],[2,5,8,11]).sum(1)>=2
    for name,lo,hi,on,extended in EXITS:
        times=np.linspace(on,extended,9)
        q=m(times,surface=True);sheets=[]
        for bearing in (-.4,1.35):
            tiles=[]
            for i,t in enumerate(times):
                P=q['native22_m'][i,0];ax=q['root_rotation'][i,:,0].copy();ax[2]=0;ax/=np.linalg.norm(ax)
                front=np.cross(ax,[0.,0.,1.]);hor=-ax*np.cos(bearing)+front*np.sin(bearing)
                depth=np.cross(hor,[0.,0.,1.])
                points=[q['body_vertices_m'][i]];faces=[f]
                cols=np.tile([150,163,170],(len(f),1));cols[left]=[244,164,78];cols[right]=[91,180,223];colors=[cols]
                for foot,color in enumerate([[248,175,74],[92,195,246]]):
                    for v,face in [('shoe_lower_m','shoe_lower_faces'),('shoe_upper_m','shoe_upper_faces')]:
                        tri=q[face];faces.append(tri+sum(map(len,points)));points.append(q[v][i,foot]);colors.append(np.tile(color,(len(tri),1)))
                V=np.vstack(points)-P;F=np.vstack(faces);C=np.vstack(colors)
                den=(V@depth)[F].mean(1)
                px=np.rint(np.stack([102+130*(V@hor),76-130*V[:,2]],1)).astype('i4')
                tri=px[F];shown=(tri[:,:,1].min(1)<201)&(tri[:,:,1].max(1)>=0)
                n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
                n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1e-12)
                shade=.58+.4*np.abs(n@(depth*.85+np.array([0.,0.,.47])))
                rgb=(C*shade[:,None]).astype('uint8').tolist();frame=np.full((222,204,3),32,'uint8')
                for j in np.flatnonzero(shown)[den[shown].argsort()]:cv2.fillConvexPoly(frame,tri[j],rgb[j])
                cv2.rectangle(frame,(0,201),(204,222),(32,32,32),-1)
                cv2.putText(frame,f'{name}  {int(t//60):02d}:{t%60:06.3f}',(6,217),0,.46,(240,242,245),1,cv2.LINE_AA)
                tiles.append(frame)
            sheets.append(np.hstack(tiles))
        cv2.imwrite(str(folder/(name+'_opening_3d.jpg')),cv2.cvtColor(np.vstack(sheets),cv2.COLOR_RGB2BGR))


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--step',type=float,default=.005)
    v=p.parse_args();check(v.folder,v.step)
