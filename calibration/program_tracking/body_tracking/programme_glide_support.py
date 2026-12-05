"""Fit source-confirmed glides to a soft ice band while preserving both skate images."""
import json

import numpy as np
from scipy.interpolate import BSpline

from .action_clip_input import _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices


def fit(reg, out, path, glides, version, *, previous_glides=None):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    doc, pts, shots, cam = calibration(reg)
    fn = ProgrammeMotion(path)
    p = fn.packet
    evidence = json.loads(glides.read_text(encoding='utf8'))
    if evidence['source_sha256'] != doc['source']['sha256']:
        raise ValueError('Support observations belong to another source')
    np.testing.assert_array_equal(pts, p['pts'])
    np.testing.assert_array_equal(evidence['time_base'], p['time_base'])
    root = p['pelvis_world_m']
    mat = quat_matrices(p['local_quaternion'])
    j, R, gear, _ = evaluate_fk(root, mat, p, p['mount_local_m'])
    scale = cam.info['metres_per_scene_unit']
    upper = [0, 12, 15, 16, 17, 18, 19, 20, 21]
    body = upper + [4, 5, 7, 8]
    points = np.concatenate((j[:,body], gear.reshape(len(pts),12,3)), axis=1)
    result = p['local_quaternion'].copy()
    pelvis = root.copy()
    covered = np.zeros(len(pts), bool)
    report = []

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    windows = evidence['glides']
    if previous_glides is not None:
        previous = json.loads(previous_glides.read_text(encoding='utf8'))
        prefix = previous['glides']
        if (str(p.get('glide_support_sha256','')) != _sha256(previous_glides)
                or previous['source_sha256'] != evidence['source_sha256'] or windows[:len(prefix)] != prefix):
            raise ValueError('Different support observations for existing trajectory')
        windows = windows[len(prefix):]
    for e in windows:
        a, b = e['range']
        feet = {'left':[0], 'right':[1], 'either':[0,1]}[e['foot']]
        interval = (fn.times>=a)&(fn.times<=b)
        shot = np.unique(cam.shot_ids[interval])
        if len(shot)!=1:raise ValueError('Split the observed glide at the source cut')
        ix = np.flatnonzero((fn.times>=a-.50)&(fn.times<=b+.50)&(cam.shot_ids==shot[0]))
        if covered[ix].any():
            raise ValueError('Glide kernel crosses a cut or another support interval')
        covered[ix] = True
        t = fn.times[ix]
        knots = np.arange(-3, len(t)/5+4)*5
        basis = T(BSpline.design_matrix(np.arange(len(t)), knots, 3).toarray())
        edge = np.clip(np.minimum(t-t[0],t[-1]-t)/.50, 0, 1)
        fade = T(edge**3*(10-15*edge+6*edge**2))
        use = T((t>=a)&(t<=b))
        _, jac = cam.with_jacobian(points[ix]/scale,ix)
        jac = T(jac/scale)
        fixed = T(mat[ix][:,[4,5]])
        hip0 = T(R[ix][:,[1,2]])
        u = T(p['rest'][[4,5]]-p['rest'][[1,2]])
        v = T(p['rest'][[7,8]]-p['rest'][[4,5]])
        thigh0 = T(j[ix][:,[4,5]]-j[ix][:,[1,2]])
        shin0 = T(j[ix][:,[7,8]]-j[ix][:,[4,5]])
        height = T(gear[ix][:,:,3:,2].min(2)[:,feet])
        oldflex = T(np.arctan2(mat[ix][:,[4,5],2,1],mat[ix][:,[4,5],1,1]))
        controls = torch.nn.Parameter(T(np.zeros((basis.shape[1],11))))
        opt = torch.optim.Adam([controls], lr=.008)

        def forward():
            par = (basis@controls)*fade[:,None]
            translation = par[:,:3]
            swing = par[:,3:9].reshape(-1,2,3)
            bend = par[:,9:11]
            hip = hip0@axis_angle_to_matrix(swing)
            hinge = axis_angle_to_matrix(torch.stack((bend,0*bend,0*bend),-1))
            shin = hip@fixed@hinge
            dk = translation[:,None] + (hip@u[...,None]).squeeze(-1)-thigh0
            da = dk + (shin@v[...,None]).squeeze(-1)-shin0
            dg = da[:,:,None].expand(-1,-1,6,-1).reshape(len(t),12,3)
            shift = torch.cat((translation[:,None].expand(-1,len(upper),-1),dk,da,dg),1)
            duv = (jac@shift[:,:,:,None]).squeeze(-1)
            return translation, bend, hip, shin, shift, duv, (height+da[:,:,2][:,feet]).amin(1)

        for step in range(200):
            tr, bend, hip, shin, shift, uv, z = forward()
            # Native picture position and motion of the complete boot and steel.
            # The common world orientation of each skate is preserved exactly.
            def robust2(x):
                return (torch.sqrt(1+x.square().sum(-1))-1).mean()
            loss = 1.8*robust2(uv[:,len(body):]/1.6) + robust2(uv[:,:len(upper)]/3.1)
            loss += .65*robust2(uv[:,len(upper):len(body)]/3.5)
            loss += .75*robust2(torch.diff(uv,dim=0)/1.1)
            loss += (use*torch.relu(z-.038).square()).sum()/use.sum()/.021**2
            loss += 2*(use*torch.relu(-.030-z).square()).sum()/use.sum()/.022**2
            loss += .18*(tr.square().sum(1)/.17**2).mean()
            loss += .30*(torch.diff(shift,n=2,dim=0).square().sum(-1)/.0027**2).mean()
            if len(feet) == 2:
                # Both runners pass each other. A smooth common translation
                # keeps an apparent support switch from making the body bounce.
                loss += (torch.diff(tr,n=2,dim=0).square().sum(-1)/.0016**2).mean()
            loss += .12*(torch.diff(shift,dim=0).square().sum(-1)/.012**2).mean()
            loss += .25*(bend/.20).square().mean()
            loss += 2*torch.relu(torch.minimum(oldflex,0*oldflex-.035)-oldflex-bend).square().mean()/.035**2
            opt.zero_grad(); loss.backward(); opt.step()
            if step in (95,145,177):opt.param_groups[0]['lr'] *= .42
        with torch.no_grad():
            tr, _, hip, shin, _, uv, z = forward()
        active = np.flatnonzero(edge>0)
        frames = ix[active]
        pelvis[frames] += tr.cpu().numpy()[active]
        h, sh = hip.cpu().numpy(), shin.cpu().numpy()
        for s in (0,1):
            bones = [1+s,4+s,7+s]
            local = np.stack((R[ix,0].transpose(0,2,1)@h[:,s],
                              h[:,s].transpose(0,2,1)@sh[:,s],
                              sh[:,s].transpose(0,2,1)@R[ix,7+s]),1)
            q = make_quat(local[active]); old = result[np.ix_(frames,bones)]
            result[np.ix_(frames,bones)] = np.where((q*old).sum(-1,keepdims=True)<0,-q,q)
        mid = (t>=a)&(t<=b)
        report.append(dict(range=e['range'],foot=e['foot'],before=float(np.median(height.amin(1).cpu().numpy()[mid])),
                           after=float(np.median(z.cpu().numpy()[mid])),
                           max_skate_image_change_px=float(uv[:,len(body):].norm(dim=-1).max())))
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=pelvis,local_quaternion=result,glide_support_sha256=_sha256(glides)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'native_glide_support',parent=_sha256(path),path=str(dest),windows=report)
    return dest,report


def review(reg, reference, candidate, glides):
    from .programme_world_player import dump
    doc, pts, shots, _ = calibration(reg)
    source = json.loads(glides.read_text(encoding='utf8'))
    with np.load(candidate) as packet:
        if str(packet['glide_support_sha256']) != _sha256(glides) or source['source_sha256'] != doc['source']['sha256']:
            raise ValueError('Wrong native support evidence')
    rows = [dict(window) for window in source['glides']]
    images = []
    for packet, name in [(reference,'before'),(candidate,'after')]:
        folder = packet.with_suffix('')
        audit = json.loads((folder/'audit.json').read_text(encoding='utf8'))
        if audit['parameter_sha256'] != _sha256(packet):raise ValueError('Wrong glide state')
        nodes = []
        for shot in shots:
            with np.load(folder/(shot+'.npz')) as shot_data:
                nodes.append(shot_data['skate6_uv'])
        images.append(np.concatenate(nodes))
        with np.load(folder/'errors.npz') as data:
            np.testing.assert_array_equal(pts,data['pts'])
            for r in rows:
                lo, hi = r['range']
                ix = (pts >= round(lo*12800)) & (pts <= round(hi*12800))
                feet = {'left':[0], 'right':[1], 'either':[0,1]}[r['foot']]
                height = data['gear'][ix][:,:,3:,2].min(2)[:,feet].min(1)
                r[name] = dict(exposures=int(ix.sum()),median_runner_height_m=float(np.median(height)),
                               range_runner_height_m=[float(height.min()),float(height.max())])
    for r in rows:
        lo, hi = r['range']
        ix = (pts >= round(lo*12800)) & (pts <= round(hi*12800))
        dif = np.linalg.norm(images[1][ix,:,3:]-images[0][ix,:,3:],axis=-1)
        r['both_blades_model_displacement_px'] = dict(median=float(np.median(dif)), p90=float(np.percentile(dif,90)),
                                                       max=float(dif.max()))
    result = dict(parameter_sha256=_sha256(candidate),source_sha256=source['source_sha256'],
                  reference_sha256=_sha256(reference),reads_sha256=_sha256(glides),windows=rows,
                  excluded=source['unconstrained'])
    dump(candidate.with_suffix('')/'native_glides.json',result)
    return result
