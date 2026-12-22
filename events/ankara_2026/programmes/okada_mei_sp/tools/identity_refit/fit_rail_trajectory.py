"""Fit the rigid skates to resolved original steel and observed shoe transport."""
import json
import shutil

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline,CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from rail_source_fit import OUT,PARENT,geometry,log
from query_single_motion import ProgrammeMotion
from runner_image_review import digest,write
from visible_skate_input import PROGRAMME_READINGS
from joint_validation import JUMPS


# Rear, mid and forward sections read on the ORIGINAL 1920x1080 footage.
# White glare changes to a dark runner halfway through this interval.
OPENING = [
    [(946,1060),(998,1062),(1044,1061)],[(948,1060),(999,1061),(1045,1060)],
    [(950,1060),(1001,1060),(1047,1059)],[(951,1057),(1003,1059),(1048,1058)],
    [(951,1056),(1002,1058),(1047,1057)],[(948,1055),(999,1057),(1043,1056)],
    [(943,1053),(993,1055),(1038,1055)],[(936,1050),(986,1053),(1030,1053)],
    [(927,1048),(976,1051),(1020,1051)],[(917,1046),(966,1049),(1010,1049)],
    [(906,1042),(955,1045),(999,1046)],[(896,1038),(945,1041),(988,1042)],
    [(886,1033),(934,1038),(977,1039)],[(877,1029),(925,1034),(967,1035)]]

# Additional original-exposure reads, after inspecting the full-run residuals.
# Keep them separate from the image tracker so that its observations stay frozen.
STEEL_READBACK=[
    (26.52,0,[(934,1069),(984,1074),(1030,1073)],6.),
    # Re-opened source readouts: hold out the middle exposure in each
    # sequence. The forefoot rolls over on the first; the second free blade
    # swings upright. A horizontal reflection can mimic the steel on the ice.
    (80.18,1,[(1074,854),(1083,857),(1094,860),(1104,861),(1112,862)],6.),
    (80.22,1,[(1056,851),(1068,854),(1082,858),(1090,861),(1102,861),(1108,860)],6.),
    (116.80,1,[(989,729),(991,741),(994,753),(996,765),(996,775)],6.),
    (116.84,1,[(990,718),(992,728),(994,737),(993,748),(991,759)],6.),
    (120.54,0,[(1002,881),(1030,883),(1065,882)],6.),
    (120.58,0,[(1040,877),(1080,878),(1110,877)],6.),
    (154.50,0,[(975,839),(977,850),(980,857)],5.),
    (154.54,0,[(979,824),(980,838),(983,852),(990,860)],6.),
    (154.58,0,[(993,816),(996,839),(1000,853),(1007,864)],5.)]
# Lower edge of the leather at the forefoot, above the front support.
OUTSOLE_READBACK=[
    (47.38,[(969,988),(988,988),(1004,987)]),
    (47.42,[(985,989),(1005,988),(1021,987)]),
    (47.46,[(1005,988),(1026,987),(1043,987)]),
    (47.50,[(1044,986),(1068,986),(1084,986)]),
    (47.54,[(1088,984),(1110,983),(1130,983)])]
# In head-on views the visible end below the toe gives a point, even when
# most of the side of the blade is behind the boot or lost to motion blur.
END_READBACK=[(27.50,1,1249,810),(27.54,1,1301,833),
              (157.48,0,916,888),(157.50,0,917,888),
              (158.44,0,936,917),(188.26,1,937,890),
              (188.30,1,946,891),(188.34,1,961,883),
              (188.38,1,969,881)]


def skew(a):
    return np.cross(np.eye(3),a[...,None,:]).swapaxes(-1,-2)


def blocks(j,weight,ids,n):
    k=j.shape[-1]
    cols=ids[...,None]*k+np.arange(k)
    values=j*weight[...,None]
    return sparse.csr_matrix((values.ravel(),np.broadcast_to(cols,values.shape).ravel(),
                             np.arange(0,values.size+1,k)),shape=(values.size//k,n*k))


def differences(n,order):
    kernel=np.diff(np.eye(order+1),n=order,axis=0)[0]
    return sparse.diags(kernel,np.arange(order+1),shape=(n-order,n),format='csr')


def original_marks():
    rows=[]
    for f,book in enumerate(PROGRAMME_READINGS):
        for sec,points in book.items():
            rows.append((sec,f,[p for p in points[4:] if p is not None],3.0))
    meta=json.loads((PARENT/'fit_summary.json').read_text('utf8'))
    for sec,f,points,band in meta['visible_source_motion_refit']['extra_steel_readings']:
        rows.append((sec,f,points,2.8))
    for i,points in enumerate(OPENING):
        # Four exposures are read back directly, but their hand marks do not
        # enter the fit. They share the same clip and are a regression check.
        if i not in (2,6,9,12):
            rows.append((26.84+i*.02,1,points,8.0 if i not in (7,8) else 4.0))
    # The front skate in the crossing stays visible below the other boot.
    # Use the bottom of the steel at three longitudinal positions.
    for sec,points in [
        (47.06,[(756,986),(804,992),(854,994)]),
        (47.10,[(775,991),(825,996),(876,997)]),
        (47.14,[(796,995),(846,1000),(897,1000)]),
        (47.18,[(817,999),(867,1003),(919,1002)]),
        (47.22,[(842,1003),(893,1007),(943,1006)])]:
        rows.append((sec,1,points,8.))
    # The raised skate crosses a continuous spectator rail. These transverse
    # sections are on the moving steel just above the blade supports.
    for sec,points in [(181.56,[(803,193),(850,197),(892,203)]),
                       (182.38,[(794,207),(837,211),(879,218)]),
                       (184.26,[(752,232),(790,231),(826,235)])]:
        rows.append((sec,0,points,5.))
    from fit_readable_blades import READINGS
    for f,crop,start,endpoints in READINGS:
        for j,ends in enumerate(endpoints):
            a,b=np.asarray(ends).reshape(2,2)+crop
            rows.append((start+.02*j,f,[a+.10*(b-a),b-.10*(b-a)],2.))
    return rows


def protected(pts,f):
    t=pts/12800.
    keep=np.zeros(len(t),bool)
    for _,a,b in JUMPS:keep|=(t>=a-.04)&(t<=b+.04)
    if f==0:
        with np.load(PARENT/'result.npz') as z:hold=json.loads(str(z['grasp_relations_json']))['grip_interval']
        keep|=(pts>=hold['start_pts']-256)&(pts<=hold['end_pts']+256)
    return keep


def solve_side(m,base,reads,warp,ends,stance,f):
    t=base['pts']/12800.;n=len(t);ix=np.arange(n)
    line=base['line'][:,f];normal=base['normal'][:,f]
    local=base['local'][f];origin=base['origin'][:,f];orientation=base['rotation'][:,f]
    mid=local[len(local)//2]
    rel=np.einsum('nij,kj->nki',orientation,local-mid)
    centre=origin+orientation@mid
    points=centre[:,None]+rel
    ratio=m.ref.binding.ratio
    camera=np.concatenate([m.camera.with_jacobian(points[a]/ratio,a)[1]/ratio for a in np.array_split(ix,80)])
    # Local axes are the blade's length, lateral axis and boot vertical.
    # Rotate about mid-steel so both observed ends constrain actual pitch.
    rot_jac=skew(rel)@orientation[:,None]
    J=np.concatenate((camera,camera@rot_jac),axis=-1)
    y=reads['target'][:,f];weights=reads['weight'][:,f].copy()
    with np.load(OUT/'turned_steel.npz') as z:
        np.testing.assert_array_equal(z['pts'],base['pts'])
        turned=z['weight'][:,f];turned_uv=z['target'][:,f]
    nearby=gaussian_filter1d(maximum_filter1d((turned>0).astype(float),size=7),1.6)
    # An approximate line can cross the whole shoe when the sole faces the
    # camera. Give the resolved short projection precedence in that interval.
    weights*=1.-.96*nearby[:,None]
    # A line on a rink board can extend straight past both ends of a high
    # free skate. An unbounded line supplies little evidence for that foot.
    terminal=ends['weight'][:,f].max(1)
    free=~stance[:,f]
    weights*=np.where(free,.21+.79*terminal,1.)[:,None]
    sample=np.array([2,7,12,17,22]);j=J[:,sample]
    rowtime=(line[:,sample,1]/1079.-.5)*m.camera.readout_times(ix)[:,None]/.02
    rowtime=np.clip(rowtime,-.8,.8)
    # Retain a continuous rigid solution when there is no source evidence.
    # No individual landmark can translate or rotate independently.
    def image_rows(projected,weight):
        ii=np.broadcast_to(ix[:,None],weight.shape)
        h=abs(rowtime)
        adj=(ii+np.sign(rowtime).astype(int)).clip(0,n-1)
        return blocks(projected,weight*(1-h),ii,n)+blocks(projected,weight*h,adj,n)
    nj=(normal[:,None,:,None]*j).sum(2)
    residual=((y[:,sample]-line[:,sample])*normal[:,None]).sum(2)
    img_w=3.9*np.sqrt(weights)
    image=image_rows(nj,img_w);rhs_image=(img_w*residual).ravel()
    A=[];rhs=[]
    def add(a,b):
        A.append(a);rhs.append(np.asarray(b).reshape(-1))
    # A weakly observed depth shift must not create a large 3D stage-space
    # excursion. Anchor both spatial and angular degrees in native units.
    ridge=np.array([32.,32.,25.,21.,8.,13.])
    fixed=protected(base['pts'],f)
    flight=protected(base['pts'],1)
    grasp=fixed&~flight
    clamp=fixed.copy()
    if np.any(grasp):
        with np.load(PARENT/'result.npz') as z:
            segment=z['grasp_segment_world_mid'];hand=z['grasp_palm_world_mid']
        direction=segment[:,1]-segment[:,0]
        frac=((hand-segment[:,0])*direction).sum(-1)/np.maximum(1.e-12,(direction**2).sum(-1))
        pivot=segment[:,0]+frac.clip(0,1)[:,None]*direction
        arm=pivot-centre
        pivot_local=np.einsum('nji,nj->ni',orientation,arm)+mid
        mat=np.concatenate((np.broadcast_to(np.eye(3),(n,3,3)),skew(arm)@orientation),axis=-1)
        clamp[grasp]=False
        add(blocks(mat,grasp[:,None]*np.ones((n,3))*9500.,ix[:,None],n),np.zeros((n,3)))
    add(sparse.diags((ridge*(1+1000*clamp[:,None]+2.*grasp[:,None])).ravel()),np.zeros(n*6))
    # Observing a normal displacement alone leaves projected length and the
    # tangential position of each end free. Retain their locations until
    # original endpoint pixels supply an observed tangential displacement.
    tangent=normal[:,::-1]*[-1,1]
    tj=(tangent[:,None,:,None]*j).sum(2)
    fraction=(sample*74/24.+2)/80.
    dw=ends['weight'][:,f];observed=ends['offset'][:,f]
    shift=((dw*observed)[:,:1]*(1-fraction)+(dw*observed)[:,1:]*fraction)
    tangential_sign=(tangent*ends['direction'][:,f]).sum(1)
    # Weak or partially covered terminations fall back to the previous
    # extent. New tangential data can change the projected blade length.
    tangential_target=shift*tangential_sign[:,None]
    tw=np.broadcast_to(1.15+np.minimum(base['length'][:,f,None]/75.,1.),weights.shape).copy()
    tw*=np.where(free,.8,1.)[:,None]
    tw*=1.-.92*nearby[:,None]
    add(image_rows(tj,tw),tw*tangential_target)
    # Keep independently observed leather with the steel. A close, visible
    # contour pixel constrains only the normal at that shell material point.
    with np.load(PARENT/'source_raster.npz') as z:
        boundary=z['source'][:,f,0];valid=z['use'][:,f,0].astype(bool)
    with np.load(PARENT/'tracked_material_map.npz') as z:
        shell=z['local_m'][:,f,:boundary.shape[1]]
    # Material membership follows the boot-local vertical, derived from the
    # ankle relative to the running surface (independent of camera attitude).
    anchor=m.ref.continuous_skate_mount.anchor[f]
    up=(anchor-mid)/np.linalg.norm(anchor-mid)
    leather=((shell-mid)@up)>.02
    shell_rel=np.einsum('nij,nkj->nki',orientation,shell-mid)
    shell_world=centre[:,None]+shell_rel
    proj=[];jac=[]
    for batch in np.array_split(ix,80):
        uv,partial=m.camera.with_jacobian(shell_world[batch]/ratio,batch)[:2]
        proj.append(uv);jac.append(partial/ratio)
    raw_uv=np.concatenate(proj)
    row=(raw_uv[...,1]/1079.-.5)*m.camera.readout_times(ix)[:,None]/.02
    uv=raw_uv+np.gradient(raw_uv,axis=0)*row.clip(-.8,.8)[...,None]
    good=np.isfinite(boundary).all(-1)&valid
    edge=np.where(good[...,None],boundary,0)
    dist=np.linalg.norm(uv[:,:,None]-edge[:,None],axis=-1)
    near=np.argmin(np.where(good[:,None],dist,np.inf),axis=-1)
    ids=np.arange(n)[:,None];point=edge[ids,near];delta=point-uv
    ray=uv-uv.mean(1,keepdims=True);ray/=np.maximum(1.,np.linalg.norm(ray,axis=-1,keepdims=True))
    usable=good[ids,near]&leather&(np.linalg.norm(delta,axis=-1)<6.)
    shell_j=np.concatenate(jac)
    shell_j=np.concatenate((shell_j,shell_j@(skew(shell_rel)@orientation[:,None])),axis=-1)
    sw=.48*usable
    add(blocks((ray[...,None]*shell_j).sum(2),sw,ids,n),sw*(ray*delta).sum(-1))
    for order,reg in [(1,[38,38,26,10,5,8]),(2,[210,210,175,40,32,36]),(3,[450,450,360,88,61,70])]:
        diff=differences(n,order)
        add(sparse.kron(diff,sparse.diags(reg),format='csr'),np.zeros((n-order,6)))
    # A local turn has different effects on the toe and the heel, particularly
    # on the free skate through a spin. Constrain rapid changes of both actual
    # world endpoints, as well as the centre, when fitting their image tracks.
    eye=np.broadcast_to(np.eye(3),(n,3,3))
    for k in (0,len(local)//2,len(local)-1):
        world_j=np.concatenate((eye,rot_jac[:,k]),axis=-1)
        M=blocks(world_j,np.ones((n,3)),ix[:,None],n)
        for order,weight in ((3,1850.),(4,2250.)):
            difference=sparse.kron(differences(n,order),sparse.eye(3),format='csr')
            baseline=difference@points[:,k].ravel()
            # Real turns retain their sustained angular acceleration. Damp
            # a fraction of the parent's abrupt high-order variation.
            add(weight*(difference@M),-.20*weight*baseline)
    # Centroid and attitude are jointly constrained by the source warp of the
    # textured shoe. Use its displacement only on uninterrupted original pairs.
    M=warp['matrix'][:,f];q=warp['quality'][:,f]
    for k in (0,2,4):
        prev=np.einsum('nij,nj->ni',M[:,:,:2],line[:-1,sample[k]])+M[:,:,2]
        move=prev-line[1:,sample[k]]
        transported=M[:,:,:2]@j[:-1,k]
        for axis,coefficient in [(normal[1:],2.6),(normal[1:,::-1]*[-1,1],.7)]:
            mag=(move*axis).sum(-1)
            w=coefficient*q*np.minimum(1.,8./np.maximum(1.,abs(mag)))*(base['shot'][1:]==base['shot'][:-1])
            diff=blocks((j[1:,k]*axis[:,:,None]).sum(1),w,ix[1:],n)-blocks((transported*axis[:,:,None]).sum(1),w,ix[:-1],n)
            add(diff,mag*w)
    # Within a sustained support interval, regularize a short upward excursion
    # of the lowest running surface relative to the measured local height.
    # Work at pixel-scale sensitivity and let the observed line override it.
    low=points[:,:,2].argmin(1);height=points[ix,low,2]
    use=median_filter(stance[:,f].astype(float),size=9)*stance[:,f]
    h=np.c_[np.tile([0,0,1.],(n,1)),rot_jac[ix,low,2,:]]
    vertical=np.linalg.norm(camera[ix,low,:,2],axis=1).clip(12,650)
    h_weight=.58*use*vertical
    add(blocks(h,h_weight,ix,n),(median_filter(height,size=23)-height)*h_weight)
    # Guard the registered raw-pixel readings. A mark can lie anywhere along
    # the curve, so only its perpendicular residual enters these equations.
    js=[];target=[];conf=[];frames=[]
    for sec,side,pts,w in original_marks()+STEEL_READBACK:
        if side!=f:continue
        i=int(np.abs(t-sec).argmin())
        for xy in pts:
            seg=np.diff(line[i],axis=0)
            alpha=np.clip(((xy-line[i,:-1])*seg).sum(-1)/(seg*seg).sum(-1).clip(.001),0,1)
            nearest=line[i,:-1]+alpha[:,None]*seg;k=np.linalg.norm(nearest-xy,axis=-1).argmin()
            a=alpha[k];norm=seg[k,::-1]*[-1,1]/max(.01,np.linalg.norm(seg[k]))
            js.append(norm@((1-a)*J[i,k]+a*J[i,k+1]));target.append(norm@(xy-nearest[k]));conf.append(w);frames.append(i)
    # Use the outward lip of the visible forefoot sole. In this side view an
    # edge from the far side of the shoe cannot explain the observed outline.
    if f==1:
        gear=m.ref.binding.packet()
        upper=m.ref.binding.deform(gear['upper'],m.ref.binding.rigid_upper_shape[None])[0][f]*ratio
        sole=upper[:len(gear['xs'])*6].reshape(-1,6,3)[6:,:2].reshape(-1,3)
        sole_rel=np.einsum('nij,kj->nki',orientation,sole-mid)
        frames47=np.flatnonzero((t>=47.34)&(t<=47.58))
        uv,cam=m.camera.with_jacobian((centre[frames47,None]+sole_rel[frames47])/ratio,frames47)[:2]
        # Evaluate the observed image rows on the exposure clock.
        row=(uv[...,1]/1079.-.5)*m.camera.readout_times(frames47)[:,None]/.02
        uv+=np.gradient(uv,axis=0)*row[...,None]
        jj=np.concatenate((cam/ratio,(cam/ratio)@(skew(sole_rel[frames47])@orientation[frames47,None])),axis=-1)
        for sec,marks in OUTSOLE_READBACK:
            k=np.abs(t[frames47]-sec).argmin();i=frames47[k];p=uv[k].reshape(-1,2,2)
            which=p[:,:,1].argmax(1);ids=np.arange(len(p))*2+which
            pts2=uv[k,ids]
            for x,ypos in marks:
                seg=pts2[1:]-pts2[:-1]
                a=np.clip((x-pts2[:-1,0])/np.where(abs(seg[:,0])>.1,seg[:,0],.1),0,1)
                near=pts2[:-1]+a[:,None]*seg
                j0=abs(near[:,0]-x).argmin()
                if abs(near[j0,0]-x)>6:continue
                norm=np.array([-seg[j0,1],seg[j0,0]]);norm/=max(.01,np.linalg.norm(norm))
                js.append(norm@((1-a[j0])*jj[k,ids[j0]]+a[j0]*jj[k,ids[j0+1]]))
                target.append(norm@(np.array([x,ypos])-near[j0]));conf.append(7.);frames.append(i)
    for sec,side,x,ypos in END_READBACK:
        if f!=side:continue
        i=np.abs(t-sec).argmin();k=line[i,:,1].argmax()
        for axis in range(2):
            js.append(J[i,k,axis]);target.append((x,ypos)[axis]-line[i,k,axis]);conf.append(4.);frames.append(i)
    conf=np.array(conf);add(blocks(np.array(js),conf,np.array(frames),n),np.asarray(target)*conf)
    system=sparse.vstack(A,format='csr');regular=(system.T@system).tocsc();right=system.T@np.concatenate(rhs)
    x=np.zeros(n*6)
    # Re-linearize both rigid material positions, including perspective and
    # foreshortening. A single normal about the old projected line cannot
    # recover a skate which has turned almost perpendicular to that line.
    marked=np.flatnonzero(turned)
    sel=np.array([2,22]);arm=local[sel]-mid
    resolved=[(abs(t-sec).argmin(),np.asarray(p,dtype=float)) for sec,side,marks,_ in STEEL_READBACK
              if side==f for p in marks]
    if resolved:
        stations=np.array([entry[0] for entry in resolved]);observed=np.stack([entry[1] for entry in resolved])
        def reference_curve(params):
            rotation=orientation[stations]@Rotation.from_rotvec(params[:,3:]).as_matrix()
            world=(centre[stations]+params[:,:3])[:,None]+np.einsum('nij,kj->nki',rotation,local-mid)
            return m.camera.project(world/ratio,stations)
        row_bias_mark=line[stations]-reference_curve(np.zeros((len(stations),6)))
    def turned_projection(parameters):
        rot=orientation[marked]@Rotation.from_rotvec(parameters[:,3:]).as_matrix()
        world=(centre[marked]+parameters[:,:3])[:,None]+np.einsum('nij,kj->nki',rot,arm)
        return m.camera.project(world/ratio,marked)
    if len(marked):
        zero=turned_projection(np.zeros((len(marked),6)))
        row_bias=line[marked][:,sel]-zero
        target_uv=turned_uv[marked]
        rows=(target_uv[...,1]/1079.-.5)*m.camera.readout_times(marked)[:,None]/.02
        fraction=abs(rows).clip(0,.8)
        neighbour=(marked[:,None]+np.sign(rows).astype(int)).clip(0,n-1)
        reliability=np.clip((turned[marked]-.47)/.53,0.,1.)
        # Every retained match was also read on the original frame. A lower
        # appearance score does not discard its verified steel direction.
        wt=np.broadcast_to((22.+10.*reliability)[:,None,None],target_uv.shape)
        axes=np.eye(6)*.00005
    static_pixels=np.concatenate([m.camera.project(points[a][:,sample]/ratio,a) for a in np.array_split(ix,80)])
    measured_rhs=rhs_image.copy()
    for step in range(10):
        if step:
            q=x.reshape(n,6)
            fitted_r=orientation@Rotation.from_rotvec(q[:,3:]).as_matrix()
            world=(centre+q[:,:3])[:,None]+np.einsum('nij,kj->nki',fitted_r,local[sample]-mid)
            pixels=np.concatenate([m.camera.project(world[a]/ratio,a) for a in np.array_split(ix,80)])
            displacement=((pixels-static_pixels)*normal[:,None]).sum(-1)
            linear=(nj*q[:,None]).sum(-1)
            bias=displacement-linear
            bias=bias+np.gradient(bias,axis=0)*rowtime
            rhs_image=measured_rhs-(img_w*bias).ravel()
        error=(image@x-rhs_image).reshape(n,-1)
        robust=np.minimum(1.,5.*img_w/np.maximum(.001,abs(error))).ravel() if step else np.ones(error.size)
        wr=image.multiply(robust[:,None])
        hess=regular+image.T@wr;gradient=right+image.T@(rhs_image*robust)
        if resolved:
            q=x.reshape(n,6)[stations]
            curve=reference_curve(q)+row_bias_mark
            seg=curve[:,1:]-curve[:,:-1];d=observed[:,None]-curve[:,:-1]
            a=((d*seg).sum(-1)/np.maximum(.00001,(seg*seg).sum(-1))).clip(0,1)
            seg_id=np.linalg.norm(d-a[...,None]*seg,axis=-1).argmin(1)
            ii=np.arange(len(q));frac=a[ii,seg_id,None]
            def on_curve(v):
                return (1-frac)*v[ii,seg_id]+frac*v[ii,seg_id+1]
            pos=on_curve(curve);target=observed-pos
            # A clamped closest point can also miss along the blade direction.
            # Re-select its material segment after every actual 3D turn.
            direction=target/np.maximum(.001,np.linalg.norm(target,axis=1,keepdims=True))
            ja=np.stack([(on_curve(reference_curve(q+dq)+row_bias_mark)-pos)/.00005
                         for dq in np.eye(6)*.00005],axis=-1)
            w=np.full(len(q),14.)
            F=blocks((direction[...,None]*ja).sum(1),w,stations,n)
            hess+=F.T@F;gradient+=F.T@(F@x+(target*direction).sum(1)*w)
        if len(marked):
            pars=x.reshape(n,6);pose=pars[marked]
            uv=turned_projection(pose)
            jac=np.stack([(turned_projection(pose+d)-uv)/.00005 for d in axes],axis=-1)
            M=blocks(jac,wt*(1-fraction[...,None]),marked[:,None,None],n)
            M+=blocks(jac,wt*fraction[...,None],neighbour[:,:,None],n)
            uv+=row_bias+np.einsum('nkaj,nkj->nka',jac,(pars[neighbour]-pose[:,None])*fraction[...,None])
            g=M@x+((target_uv-uv)*wt).ravel()
            hess+=M.T@M;gradient+=M.T@g
            # Turning a foreshortened boot does not require moving the ankle
            # far along the monocular viewing ray. Preserve its observed
            # neighbourhood while allowing the skate to pivot about it.
            zone=np.flatnonzero(nearby>.015);q=pars[zone]
            ankle_arm=anchor-mid
            def ankle_shift(v):
                rot=orientation[zone]@Rotation.from_rotvec(v[:,3:]).as_matrix()
                return v[:,:3]+(rot-orientation[zone])@ankle_arm
            shift=ankle_shift(q)
            ankle_j=np.stack([(ankle_shift(q+d)-shift)/.00005 for d in axes],axis=-1)
            ankle_w=np.broadcast_to(480.*nearby[zone,None],shift.shape)
            F=blocks(ankle_j,ankle_w,zone[:,None],n)
            hess+=F.T@F;gradient+=F.T@(F@x-(shift*ankle_w).ravel())
        updated=spsolve(hess,gradient)
        x+=((.72 if len(marked) else 1.) if step<5 else .9)*(updated-x)
    x=x.reshape(n,6)
    x[clamp]=0
    if np.any(grasp):
        g=np.flatnonzero(grasp)
        phase=np.minimum(g-g[0],g[-1]-g).clip(0,8)/8
        x[g]*=(phase**3*(10-15*phase+6*phase**2))[:,None]
    r=orientation@Rotation.from_rotvec(x[:,3:]).as_matrix()
    o=centre+x[:,:3]-r@mid
    if np.any(grasp):
        o[grasp]=pivot[grasp]-np.einsum('nij,nj->ni',r[grasp],pivot_local[grasp])
    log('foot_fit',side=f,translation_p95=float(np.percentile(np.linalg.norm(x[:,:3],axis=1),95)),
        turn_p95=float(np.percentile(np.linalg.norm(x[:,3:],axis=1)*180/np.pi,95)))
    return o,r


def realize_reach(m,base,o,r,packet):
    n=len(o);idx=np.arange(n);ratio=m.ref.binding.ratio
    with np.load(PARENT/'result.npz') as z:
        hips=z['native22_world_mid'][:,1:3];pelvis=z['native22_world_mid'][:,0]
    ankle=o+np.einsum('nfij,fj->nfi',r,packet['csk_anchor'])
    reach=np.linalg.norm(packet['csk_bones'][1:],axis=-1).sum(0)*ratio
    ray=np.concatenate([pelvis[:,None],ankle],axis=1)
    jac=np.concatenate([m.camera.with_jacobian(ray[ii]/ratio,ii)[1]/ratio for ii in np.array_split(idx,90)])
    frozen=np.stack([protected(base['pts'],f) for f in (0,1)],axis=1)
    fixroot=frozen.all(1)
    scale=np.array([1.45,5.2,5.2])
    parts=[]
    for a in range(3):
        j=np.zeros((n,2,9));j[:,:,a*3:a*3+3]=jac[:,a]
        parts.append(blocks(j,np.ones((n,2))*scale[a],idx[:,None],n))
    prior=np.tile([95.,55.,55.],(n,1))*(1+1000*np.c_[fixroot,frozen&fixroot[:,None]])
    parts.append(sparse.diags(prior.repeat(3,axis=1).ravel()))
    held=frozen[:,0]&~fixroot
    for axis in range(3):
        j=np.zeros((n,9));j[:,axis]=-1;j[:,3+axis]=1
        parts.append(blocks(j,10000.*held,idx,n))
    for order,strength in ((1,65.),(2,340.),(3,1700.),(4,2100.)):
        parts.append(sparse.kron(differences(n,order),sparse.eye(9),format='csr')*strength)
    A=sparse.vstack(parts,format='csr');reg=(A.T@A).tocsc()
    dx=np.zeros((n,3,3));excess0=np.linalg.norm(ankle-hips,axis=2)-reach
    valid=~frozen
    def objective(shift):
        gap=np.linalg.norm(ankle+shift[:,1:]-hips-shift[:,:1],axis=-1)-reach
        prior_error=A@shift.ravel()
        return prior_error@prior_error+4800.**2*np.square(np.maximum(0,gap[valid])).sum()
    for it in range(32):
        leg=ankle+dx[:,1:]-hips-dx[:,:1];length=np.linalg.norm(leg,axis=-1)
        direction=leg/np.maximum(.001,length[...,None])
        current=length-reach
        # Active cone boundaries. Once a foot is just inside the feasible
        # volume, retain its active constraint while it carries a multiplier.
        j=np.zeros((n,2,9));j[:,:,:3]=-direction
        j[:,0,3:6]=direction[:,0];j[:,1,6:]=direction[:,1]
        rhs=(j*dx.reshape(n,1,9)).sum(-1)-current
        active=(current>0)&valid
        w=active*4800.
        term=blocks(j,w,idx[:,None],n)
        updated=spsolve(reg+term.T@term,term.T@(w*rhs).ravel()).reshape(n,3,3)
        change=updated-dx
        old=objective(dx)
        step=1.
        while step>1.e-5 and objective(dx+change*step)>old:
            step*=.5
        dx+=step*change
        if np.max(abs(step*change))<.000012:break
    dx[:,0][fixroot]=0
    for f in (0,1):dx[:,1+f][frozen[:,f]]=0
    dx[held,1]=dx[held,0]
    times=base['pts']/12800.;t=times-times[0];knots=packet['knots']
    greville=(knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    root=CubicSpline(t,dx[:,0],axis=0,bc_type='natural')(greville.clip(t[0],t[-1]))
    controls=spsolve(BSpline.design_matrix(greville,knots,3).tocsc(),root/ratio)
    excess=np.linalg.norm(ankle+dx[:,1:]-hips-dx[:,:1],axis=2)-reach
    log('reachable',unreachable_prior_cm=float(max(0,excess0.max())*100),
        final_excess_cm=float(np.maximum(excess[~frozen],0).max()*100),
        crossing_excess_cm=(excess[np.abs(times-47.14).argmin()]*100).tolist(),
        max_pelvis_translation_cm=float(np.linalg.norm(dx[:,0],axis=1).max()*100))
    return o+dx[:,1:],controls


def fit(destination=None):
    destination=OUT if destination is None else destination
    destination.mkdir(exist_ok=True)
    log('fit_start',parent=digest(PARENT/'candidate.npz'))
    m=ProgrammeMotion(PARENT)
    with np.load(OUT/'raw_profiles.npz') as data:
        base={k:data[k] for k in ('parent','pts','shot','local','line','length','normal','rotation','origin')}
    with np.load(OUT/'rail_readings.npz') as z:reads=dict(z)
    with np.load(OUT/'shoe_warp.npz') as z:warp=dict(z)
    with np.load(OUT/'rail_ends.npz') as z:ends=dict(z)
    with np.load(PARENT/'modes.npz') as z:stance=z['conditional_foot']
    assert str(base['parent'])==str(reads['parent'])==digest(PARENT/'candidate.npz')
    np.testing.assert_array_equal(m.pts,warp['pts'])
    result=[solve_side(m,base,reads,warp,ends,stance,f) for f in range(2)]
    rotation=np.stack([v[1] for v in result],axis=1)
    with np.load(PARENT/'trajectory.npz') as z:
        origin,root=realize_reach(m,base,np.stack([v[0] for v in result],axis=1),rotation,z)
    desc=dict(parent=str(PARENT),parent_sha256=str(base['parent']),readings=str(OUT/'rail_readings.npz'),
              readings_sha256=digest(OUT/'rail_readings.npz'),transport=str(OUT/'shoe_warp.npz'),
              endpoints_sha256=digest(OUT/'rail_ends.npz'),
              visibility_sha256=digest(OUT/'material_visibility.npz'),
              turned_source_sha256=digest(OUT/'turned_steel.npz'),
              transport_sha256=digest(OUT/'shoe_warp.npz'),opening_source_pts=m.pts[236:250].tolist(),
              opening_steel_uv=OPENING,opening_hand_readback=[2,6,9,12],
              secondary_steel_uv=STEEL_READBACK,visible_end_uv=END_READBACK,forefoot_outsole_uv=OUTSOLE_READBACK)
    meta=json.loads((PARENT/'fit_summary.json').read_text('utf8'));meta['visible_rail_refit']=desc
    doc=json.loads((PARENT/'source.json').read_text('utf8'));doc['single_programme_joint_trajectory']=meta
    write(destination/'source.json',doc);write(destination/'fit_summary.json',meta)
    for name in ('candidate','trajectory'):
        with np.load(PARENT/(name+'.npz')) as z:packet=dict(z)
        packet['csk_origin']=origin
        packet['csk_rotation']=rotation
        if name=='candidate':
            packet['source_evidence_sha256']=digest(destination/'source.json')
            packet['visible_rail_fit_json']=json.dumps(desc,ensure_ascii=False)
            for key in ('absolute_position_controls','absolute_seed_position_controls'):
                packet[key]=packet[key]+root
        else:
            packet['candidate_sha256']=digest(destination/'candidate.npz')
            packet['position']=packet['position']+root
        tmp=destination/(name+'.pending.npz');np.savez_compressed(tmp,**packet);tmp.replace(destination/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):
        shutil.copy2(PARENT/name,destination/name)
    log('fit_saved',candidate=digest(destination/'candidate.npz'),directory=str(destination))


if __name__=='__main__':fit()
