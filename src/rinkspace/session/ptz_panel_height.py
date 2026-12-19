"""Condition a common board and installed print on the native camera trajectories."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import ptz_rig_balance as rig
from ..review import ptz_panel_height as obs
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file
from ..review.ptz_audit import save_json

base, source = rig.base, rig.source
panel = base.panel
shape = panel.panel
PARAMS = ("cap_left", "cap_right", "lift", "rise", "height", "blue_width", "yellow_left", "yellow_right")
N = len(PARAMS)
ROLL = N
# Width and yellow height are nuisance variables in every test.
TESTS = dict(control=(), pose=(ROLL,), cap=(0, 1), installed=(0, 1, 2, 3, 4),
             joint=(0, 1, 2, 3, 4, ROLL), anchored=(0, 1), surveyed=(0, 1))
MODES = ("working","adaptive",*TESTS)


def rolled(c, mrad):
    """Roll the optical reference about its axis, keeping the centre and both physical axes in world space."""
    if mrad == 0.:
        return c
    a = mrad*.001
    s, b = np.sin(a), np.cos(a)
    z = np.array([[b, -s, 0.], [s, b, 0.], [0., 0., 1.]])
    r = c.rig.copy()
    r[:9] = (z@r[:9].reshape(3,3)).ravel()
    for k in (12, 18):
        r[k:k+3] = z@r[k:k+3]
    return replace(c, rig=r)


def chart(g, m, plan, cfg):
    p = shape.Plane.create(g, plan["instance"])
    width = -p.axes[0,0]*m
    cut = plan["seams_m"][cfg["cap_start"]]/width
    a = cfg["cap_blend_m"]/width
    b = cfg["right_blend_m"]/width
    require(0. < a < cut < 1. and b > 0., "invalid board support")
    s = np.linspace(-.3, 1.+b+.2, 801)
    t = p.origin[0]+p.axes[0,0]*s
    tree = cKDTree(shape.surface(g, np.c_[t, t*0.])[:,:2])
    return NS(g=g, plane=p, m=m, cut=cut, blend=a, end=b, t=t, tree=tree, label=plan["instance"])


def station(ch, xyz):
    """Invert the unrolled surface for archived as well as current vertices."""
    a = ch.t[ch.tree.query(xyz[:,:2])[1]]
    sz = np.c_[a, xyz[:,2]]
    for _ in range(2):
        t = panel.axes(ch.g, sz)[:,:,0]
        sz[:,0] += np.sum((shape.surface(ch.g,sz)-xyz)*t, axis=1)/np.sum(t*t,axis=1)
    return sz


def profile(ch, s):
    u = (s-ch.plane.origin[0])/ch.plane.axes[0,0]
    a = np.clip((u-ch.cut+ch.blend)/(2.*ch.blend),0.,1.)
    b = np.clip((1.+ch.end-u)/ch.end,0.,1.)
    w = (a*a*(3.-2.*a))*(b*b*(3.-2.*b))
    return np.c_[w*(1.-u),w*u]


def install(plane, sz, m, theta):
    """Rotate the entire print in its developed surface. Scaling acts only along its height."""
    center = plane.coords(np.array([.5, .5]))
    width, height = plane.size(m)
    phi = -theta[3]/width
    c, s = np.cos(phi), np.sin(phi)
    a, h = plane.axes
    u = plane.local(sz)-.5
    scaled = u[:,0,None]*a+u[:,1,None]*h*(1.+theta[4]/height)
    return center+scaled@np.array([[c,s],[-s,c]])+np.array([0.,theta[2]/(1000.*m)])


def surface(ch, sz, theta):
    return shape.surface(ch.g,install(ch.plane, sz, ch.m, theta))


def portions(ch, xyz, cap, print0, sz=None):
    """Track only the rows in the two affected materials and leave all neighbours untouched."""
    c, p = np.flatnonzero(cap), np.flatnonzero(print0)
    if len(c):
        c = c[ch.tree.query(xyz[c,:2])[0]*ch.m < .1]
    t = station(ch, xyz[c])[:,0] if len(c) else np.zeros(0)
    basis = profile(ch, t)
    keep = np.any(basis != 0.,axis=1)
    c, basis = c[keep],basis[keep]
    v = (station(ch,xyz[p]) if sz is None else sz[p]) if len(p) else np.empty((0,2))
    if len(p):
        require(np.max(abs(shape.surface(ch.g,v)-xyz[p]))*ch.m < .0002, "unmatched print surfaces")
    return NS(ch=ch, c=c, basis=basis, p=p, sz=v)


def tagged(ch, row, kind):
    empty = np.zeros(len(row.j),bool)
    if kind in ("relative", "slope"):
        return portions(ch, row.xyz, empty, ~empty, row.sz)
    if hasattr(row, "pid"):
        labels = np.array([p["label"] for p in row.g.paths.values()])[row.pid]
        cap, print0 = labels == "board.top", labels == ch.label
    elif kind == "depth":
        # Relative depth rows contain a subset of the actual observations.
        parent, ix = row.parent, row.indices
        cap, print0 = np.isin(ix, parent.c), np.isin(ix, parent.p)
    else:
        cap, print0 = empty, empty
    return portions(ch, row.xyz, cap, print0)


def moved(row, theta, jac=False):
    part = row.partitions
    c, p, ch = part.c, part.p, part.ch
    xyz = row.xyz.copy() if len(c)+len(p) else row.xyz
    if len(c):
        xyz[c,2] += (part.basis@theta[:2])/(ch.m*1000.)
    deriv = None
    if len(p):
        q = surface(ch, part.sz, theta)
        xyz[p] += q-shape.surface(ch.g,part.sz)
        if jac:
            deriv = np.stack([(surface(ch,part.sz,theta+d)-q)/.01 for d in .01*np.eye(N)[2:5]],axis=2)
    return xyz, deriv


def baseline(v, g, c, cm, out, ctx):
    if v.mount == ctx.cfg["mount"]:
        return source.restore(out.parent/"focal_transfer"/"solution"/"adaptive"/(v.name+".npz"), NS(v=v,c=c))
    visible = out.parent/"panel"/"native"/(v.name+"_"+ctx.plan["instance"]+".npz")
    if v.name in ctx.used or v.prior or visible.exists():
        systems, _, _ = base.previous.build(v, out, ctx.root, ctx.spec, ctx.risks[v.name],
                                            ctx.plan, ctx.config, [], None, ctx.profiles, ctx.affected)
        return replace(cm, ctrl=cm.ctrl+systems["previous"]["response"][:,:,0])
    return cm


def recover(job, ctx, out):
    """Reinsert the preceding revision's observations on their proper edition, including QR evidence."""
    rec = base.previous.recovery
    v, g, c = job.v, job.g, job.c
    cfg = read(ctx.root/"ptz_panel_recovery.json")
    _, records, _ = rec.requests(v,out,ctx.plan,cfg,ctx.profiles.get(v.name),ctx.root)
    rec.image.assess(records,*rec.collect(v,out.parent/"panel_recovery",records,c))
    packets = rec.packet_set(v,g,c,ctx.plan["instance"])
    cap = rec.allocate(packets, records, cfg["duplicate_px"], ctx.config["contrast_sigma_px"])
    for batch,gf,_,initial,a,st,_,added in rec.changed_packets(packets,records,cap,"balanced"):
        row = next(r for r in job.data if r.name == batch)
        labels = np.array([p["label"] for p in row.g.paths.values()])[row.pid]
        ix = np.flatnonzero(labels == ctx.plan["instance"])
        require(len(ix) == len(initial) and np.array_equal(row.uv[ix],a["uv"][:len(ix)]),
                "recovery address changed")
        change = base.sample(gf, c, a, st, batch, job.m, v.settings["house"])
        for k in ("j","xyz","uv","n","start","weight","fixed","depth","group","pid"):
            getattr(row,k)[ix] = getattr(change,k)[:len(ix)]
        if added:
            extra = panel.base.depth.subset(a,np.arange(len(ix),len(st)))
            pos = st[len(ix):]
            if batch == "archive":
                path,pos = rec.current_frame(g,c,ctx.plan,extra["frame"],extra["uv"][:,1],
                                             np.array([r["feature"] for r in added]))
                extra["path"][:] = path
            job.data.append(base.sample(g,c,extra,pos,"recovered",job.m,v.settings["house"]))


def emphasis(job, cfg, ref):
    if job.v.name not in cfg["focus"]:
        return source.guard_exteriors(job)
    r = next(r for r in job.data if r.name == "current")
    labels = np.array([p["label"] for p in job.g.paths.values()])[r.pid]
    masks = dict(profiles=labels == cfg["outer"])
    if job.v.name == cfg["focus"][1]:
        masks = dict(profiles=np.isin(labels,["board.top","board.bottom"]),
                     outer=labels == cfg["companion"][0],stripe=labels == cfg["companion"][1])
    for suffix,use in masks.items():
        z = arrays(ref/(job.v.name+"_"+suffix+".npz"))
        require(np.allclose(r.uv[use],z["uv"]) and np.array_equal(job.c.pts[r.j[use]],z["pts"]),
                "different material evidence")
        r.weight[use] *= z["multiplier"]
    return job


def prepare(v, out, ctx, cfg):
    prev = read(ctx.root/"ptz_focal_transfer.json")
    job = base.shot(v, out, ctx.cfg, ctx.spec, ctx.risks[v.name])
    if v.name == prev["review"]["shot"]:
        job.prior_camera = source.restore(out.parent/"panel_depth"/"solution"/"pooled"/(v.name+".npz"),job)
        source.resolve(job,ctx,prev["review"],out)
        for k in ("identities.csv","source.npz"):
            require(digest(out/k) == digest(out.parent/"rig_balance"/k), "different protected rows")
    if v.name in ctx.affected:
        recover(job,ctx,out)
    job.aux = list(base.constraints(job,out,ctx.plan,ctx.config))
    if v.mount == ctx.cfg["mount"]:
        job = emphasis(job,prev,out.parent/"rig_balance")
    job.parent = baseline(v,job.g,job.c,job.cm,out,ctx)
    job.chart = chart(job.g,job.m,ctx.plan,cfg)
    job.contours = list(rig.contours(job))
    job.anchor = base.house.equations(v)["P"].tocsr()+sparse.eye(job.B.shape[1], format="csr")*.01
    active = next(r for r in job.data if r.name == "current")
    for row in job.data:
        ch = job.chart if row.g is job.g else chart(row.g,job.m,ctx.plan,cfg)
        row.partitions = tagged(ch,row,row.name)
    for row,_,_,_,kind in job.aux:
        if kind == "depth":
            distance, ix = cKDTree(np.c_[active.j,active.xyz]).query(np.c_[row.j,row.xyz])
            require(distance.max() < 1.e-9, "unknown depth sample")
            row.indices, row.parent = ix, active.partitions
        row.partitions = tagged(job.chart,row,kind)
    job.roll_check = check_roll(job)
    return job


def check_roll(job):
    """A pure change of sensor orientation must preserve the centre at every exposure."""
    t = job.parent.time
    a = job.parent.pose(job.g.core,t)
    b = rolled(job.parent,1.).pose(job.g.core,t)
    err = abs(a["centre"]-b["centre"]).max()
    require(err < 1.e-11 and not b["status"].any(), "roll changed camera centre")
    return float(err)


def edge_xyz(ch, edge, t, theta):
    plane = ch.plane
    if edge in (2,3):
        return surface(ch,plane.coords(np.c_[t,t*0.+edge-2]),theta)
    s = plane.origin[0]+t*plane.axes[0,0]
    z = np.zeros(len(s))
    if edge < 2:
        z += ch.g.board[5]+(profile(ch,s)@theta[:2]-edge*theta[5])/(1000.*ch.m)
    elif edge == 4:
        z += ((1.-t)*theta[6]+t*theta[7])/(1000.*ch.m)
    # The native chart clips at the registered cap. Extend its vertical ruling for a taller trial.
    xyz = shape.surface(ch.g,np.c_[s,np.zeros(len(s))])
    xyz[:,2] = z
    return xyz


def column(job, edge, j, x, u, cam, theta, jac=False):
    """Re-solve station at the exact sensor column, including its own row time and curved surface."""
    ch, g, t = job.chart, job.g, u.copy()
    for _ in range(7):
        xyz = edge_xyz(ch,edge,t,theta)
        tangent = (edge_xyz(ch,edge,t+1.e-6,theta)-edge_xyz(ch,edge,t-1.e-6,theta))/.000002
        p = cam.project(g.core,j,xyz,jac=True)
        direction = np.einsum("nij,nj->ni",p["jacobian_xyz"],tangent)
        ok = (p["status"] == 0) & (direction[:,0] > 5.)
        dx = x-p["uv"][:,0]
        if np.max(abs(dx[ok]),initial=0.) < 1.e-5:
            break
        t += np.clip(np.divide(dx,direction[:,0],out=np.zeros(len(t)),where=ok),-.05,.05)
    ok &= abs(dx)<.001
    if edge in (2,3):
        ok &= (t >= 0.) & (t <= 1.)
    if not jac:
        return p["uv"][:,1],ok
    require(ok.all(), "lost native column")
    n = np.c_[-direction[:,1]/direction[:,0],np.ones(len(t))]
    uv, a, d, w = response(job,cam,j,xyz,n)
    for k in ((0,1,5) if edge < 2 else (2,3,4) if edge < 4 else (6,7) if edge == 4 else ()):
        inc = theta.copy()
        inc[k] += .005
        step = edge_xyz(ch,edge,t,inc)-xyz
        d[:,k] = np.sum(w*step,axis=1)/.005
    return uv[:,1], a, d


def sections(job, data, cfg):
    part = data["name"] == job.v.name
    y, frame, u, x = [data[k][part] for k in ("y","frame","station","x")]
    require(np.array_equal(job.c.pts[frame], data["pts"][part]), "wrong native sections")
    # The same raw column contributes to both the direct and relative terms.
    # Share its precision across a section and across these two uses.
    edge, i = np.nonzero(np.isfinite(y.T))
    if not len(i):
        return None
    col = np.full(y.shape,-1)
    col[i,edge] = np.arange(len(i))
    rows = np.arange(len(i))
    matrices = [sparse.eye(len(i),format="csr")]
    sigma = [np.asarray(cfg["edge_sigma_px"])[edge]]
    code = [edge]
    addr = [i]
    for k,std in enumerate(cfg["distance_sigma_px"]):
        active = np.flatnonzero((col[:,k]>=0) & (col[:,k+1]>=0))
        if not len(active):
            continue
        idx = col[active,k:k+2].ravel()
        op = sparse.csr_matrix((np.tile([-1.,1.],len(active)),idx,2*np.arange(len(active)+1)),
                               shape=(len(active),len(rows)))
        matrices.append(op)
        sigma.append(np.full(len(active),std))
        code.append(np.full(len(active),k+len(obs.EDGES)))
        addr.append(active)
    groups = np.concatenate(addr)
    _,inv,count = np.unique(np.c_[frame[groups],data["side"][part][groups],np.concatenate(code)],
                            axis=0,return_inverse=True,return_counts=True)
    weight = 1./(np.concatenate(sigma)*np.sqrt(2.*count[inv.ravel()]))
    return NS(j=frame[i],x=x[i],u=u[i],edge=edge,y=y[i,edge],idx=np.flatnonzero(part)[i],
              op=sparse.vstack(matrices,format="csr"),weight=weight)


def response(job, cam, j, xyz, n):
    """Pull back PTZ and optical roll through the implicit source-row projector."""
    c = job.g.core
    q = cam.project(c,j,xyz,jac=True)
    require(not q["status"].any(), "projection failed")
    t = cam.time[j]+cam.rig[37]*(q["row"]/1079.-.5)
    pose = cam.pose(c,t)
    require(not pose["status"].any(), "invalid row pose")
    w = np.einsum("ni,nij->nj",n,q["jacobian_xyz"])
    r = pose["rotation"]
    arm = xyz-pose["centre"]
    roll = np.sum(w*np.cross(r[:,2],arm),axis=1)
    pan = np.sum(w*np.cross(cam.rig[9:12],xyz-cam.rig[15:18]),axis=1)
    local = np.einsum("nij,nj->ni",r,arm)+cam.rig[18:21]
    z = pose["zoom_log_ratio"]
    local[:,2] += z*(cam.rig[22]+z*cam.rig[23])
    tilt = np.sum(np.einsum("nij,nj->ni",r,w)*np.cross(cam.rig[12:15],local),axis=1)
    focus = replace(cam,ctrl=cam.ctrl+[0.,0.,1.e-6]).project(c,j,xyz)
    require(not focus["status"].any(), "invalid focal response")
    zoom = np.sum(n*(focus["uv"]-q["uv"]),axis=1)*1.e6
    a = base.house.local_design(cam,t,np.c_[pan,tilt,zoom],job.B)
    d = np.zeros((len(j),N+1))
    d[:,ROLL] = roll*.001
    return q["uv"],a,d,w


def camera(job, local, roll):
    c = job.parent
    return rolled(replace(c,ctrl=c.ctrl+(job.B@local).reshape(c.ctrl.shape)),roll)


def adjusted(job, row, cam, theta, jac):
    xyz, deriv = moved(row,theta,jac)
    part = row.partitions
    fixed = getattr(row,"fixed",np.zeros(len(row.j),bool))
    jj = np.r_[np.arange(len(row.j)),np.flatnonzero(fixed)]
    n = row.n.copy()
    n[fixed] = [1.,0.]
    n = np.vstack((n,np.tile([0.,1.],(fixed.sum(),1))))
    if not jac:
        p = cam.project(job.g.core,row.j,xyz)
        require(not p["status"].any(),"trial lost source row")
        return np.sum(n*(row.uv-p["uv"])[jj],axis=1),None,None
    uv, a, d, w = response(job,cam,row.j[jj],xyz[jj],n)
    if len(part.c):
        d[part.c,:2] = w[part.c,2,None]*part.basis/(job.m*1000.)
    if len(part.p):
        d[part.p,2:5] = np.einsum("ni,nij->nj",w[part.p],deriv)
    if fixed.any():
        index = np.flatnonzero(fixed)
        for ids in (part.c,part.p):
            loc = np.flatnonzero(fixed[ids])
            if not len(loc):
                continue
            target = len(row.j)+np.searchsorted(index,ids[loc])
            if ids is part.c:
                d[target,:2] = w[target,2,None]*part.basis[loc]/(job.m*1000.)
            else:
                d[target,2:5] = np.einsum("ni,nij->nj",w[target],deriv[loc])
    return np.sum(n*(row.uv[jj]-uv),axis=1),a,d


def native(job, cam, theta, jac):
    d = job.obs
    values, designs, direct = [], [], []
    for edge in np.unique(d.edge):
        use = d.edge == edge
        p = column(job,edge,d.j[use],d.x[use],d.u[use],cam,theta,jac)
        values.append(p[0])
        if jac:
            designs.append(p[1])
            direct.append(p[2])
        else:
            require(p[1].all(), "trial lost paired edge")
    delta = d.y-np.concatenate(values)
    if jac:
        return delta,sparse.vstack(designs,format="csr"),np.vstack(direct)
    return delta,None,None


def normal(job, local, roll, theta, jac=True):
    """Joint robust objective and its Schur block, with the same native pixels in every test."""
    cam = camera(job,local,roll)
    k = job.anchor
    b = -(k@local)
    if jac:
        h = np.zeros((N+1,N+1))
        cross = np.zeros((len(local),N+1))
        rhs = np.zeros(N+1)
    cost = -.5*local@b

    def add(y, a, d, weight, radius=3.):
        nonlocal cost,k
        if radius is None:
            w = weight
            cost += .5*(w@y**2)
        else:
            factor = np.hypot(1.,weight*y/radius)
            cost += radius**2*np.sum(factor-1.)
            w = weight**2/factor
        if jac:
            m = a.T.multiply(w).tocsr()
            k = k+m@a
            b[:] += m@y
            cross[:] += m@d
            h[:] += d.T@(d*w[:,None])
            rhs[:] += d.T@(w*y)

    for r in job.blocks:
        y,a,d = adjusted(job,r,cam,theta,jac)
        add(y,a,d,np.r_[r.weight,r.weight[r.fixed]])
    for r, op, observed, sigma, _ in job.aux:
        y,a,d = adjusted(job,r,cam,theta,jac)
        add(observed+op@y,op@a if jac else None,op@d if jac else None,1./sigma,2.)
    for r in job.contours:
        a,d = None,None
        if jac:
            n = np.tile(np.eye(2),(len(r.j),1))
            p,a,d,_ = response(job,cam,np.repeat(r.j,2),np.repeat(r.xyz,2,axis=0),n)
            uv = p[::2]
            a,d = r.matrix@a,r.matrix@d
        else:
            p = cam.project(job.g.core,r.j,r.xyz)
            require(not p["status"].any(),"lost contour")
            uv = p["uv"]
        add(r.obs-r.matrix@(uv-r.ref).ravel(),a,d,r.weight,None)
    if job.obs is not None:
        y,a,d = native(job,cam,theta,jac)
        op = job.obs.op
        add(op@y,op@a if jac else None,op@d if jac else None,job.obs.weight,2.)
    require(np.isfinite(cost),"nonfinite objective")
    if not jac:
        return cost
    sol = splu(k.tocsc()).solve(np.c_[b,-cross])
    return cost,h+cross.T@sol[:,1:],rhs-cross.T@sol[:,0],sol


def ready(job, data, cfg):
    job.obs = sections(job,data,cfg)
    job.blocks = []
    batch = base.house.ROW_BATCH
    for row in job.data:
        if len(row.j) <= batch:
            job.blocks.append(row)
        else:
            for start in range(0,len(row.j),batch):
                part = source.subset(row,slice(start,start+batch))
                part.partitions = tagged(row.partitions.ch,part,row.name)
                job.blocks.append(part)
    return job


def parameters(jobs, cfg, mode):
    n = len(jobs)
    maps = []
    ref = np.r_[cfg["reference_mm"],np.zeros(n)]
    std = np.r_[cfg["prior_mm"],np.full(n,cfg["roll_sigma_mrad"])]
    require(len(ref)==len(std)==N+n and np.all(std>0.),"invalid geometry scales")
    free = [5,6,7]+[k for k in TESTS[mode] if k < ROLL]
    if ROLL in TESTS[mode]:
        free += list(range(N,N+n))
    for i in range(n):
        m = np.eye(N+1,N+n)
        m[-1] = 0.
        m[-1,N+i] = 1.
        maps.append(m)
    return ref, 1./std**2, maps, sorted(free)


def solve(jobs, pool, cfg, mode, initial):
    ref, precision, maps, active = parameters(jobs,cfg,mode)
    x = ref.copy()
    local = [np.zeros(j.B.shape[1]) for j in jobs]
    seq = range(len(jobs))
    history = []

    def block(i):
        return normal(jobs[i],local[i],x[N+i],x[:N])

    def evaluate(i):
        return normal(jobs[i],local[i],x[N+i],x[:N],False)

    for it in range(cfg["iterations"]):
        parts = list(pool.map(block,seq)) if it else initial
        cost = sum(row[0] for row in parts)+.5*precision@(x-ref)**2
        h, b = np.diag(precision),precision*(ref-x)
        for (_,mat,y,_),m in zip(parts,maps):
            h += m.T@mat@m
            b += m.T@y
        dx = np.zeros_like(x)
        dx[active] = np.linalg.solve(h[np.ix_(active,active)],b[active])
        dl = [s@np.r_[1.,m@dx] for (_,_,_,s),m in zip(parts,maps)]
        old, before = x,local
        for fraction in (1., .5, .25, .125, .0625, .03125, .015625, 0.):
            x = old+fraction*dx
            local = [a+fraction*b0 for a,b0 in zip(before,dl)]
            trial = sum(pool.map(evaluate,seq))+.5*precision@(x-ref)**2
            if trial <= cost:
                break
        require(trial<=cost and np.isfinite(trial),"objective increased")
        history.append(dict(mode=mode,iteration=it+1,fraction=fraction,before=cost,after=trial,
                            max_roll_mrad=max(abs(x[N:])), **dict(zip(PARAMS,x))))
        print(mode,it+1,round(cost-trial,2),fraction,x[:N].round(2),round(max(abs(x[N:])),3),flush=True)
        if not fraction:
            break
    cams = [camera(j,l,r) for j,l,r in zip(jobs,local,x[N:])]
    return x, cams, history


def selected(views, data, cfg):
    names = set(data["name"]) | set(cfg["additional_support"])
    group = [v for v in views if v.name in names]
    require(len(group) == len(names), "missing views")
    return group


def candidate(jobs, pool, out, cfg, mode, initial):
    code = base.motion.local.source_key(rolled,chart,station,profile,install,surface,portions,tagged,moved,
                                         baseline,recover,emphasis,prepare,edge_xyz,column,sections,response,
                                         camera,adjusted,native,normal,ready,parameters,solve)
    key = dict(solver=code, source=digest(out/"bottom.json"), mode=mode, config=cfg, variables=list(TESTS[mode]),
               views=[j.v.name for j in jobs], columns=list(PARAMS))
    folder = out/"solution"/mode
    require(folder.resolve() == folder, "invalid camera destination")
    folder.mkdir(exist_ok=True,parents=True)
    receipt = folder/"fit.json"
    paths = [folder/(j.v.name+".npz") for j in jobs]
    if receipt.exists():
        result = read(receipt)
        require(result["key"] == key and result["hashes"] == {p.name:digest(p) for p in paths},
                "different board fit")
        cams = [source.restore(p,j) for p,j in zip(paths,jobs)]
        x,history = np.array(result["solution"]),result["history"]
    else:
        if not initial:
            initial.extend(pool.map(lambda j:normal(j,np.zeros(j.B.shape[1]),0.,np.array(cfg["reference_mm"],float)),jobs))
        x,cams,history = solve(jobs,pool,cfg,mode,initial)
        for j,c in zip(jobs,cams):
            base.save_candidate(j,out,c,mode)
        save_json(receipt,dict(key=key,hashes={p.name:digest(p) for p in paths},history=history,solution=x.tolist()))
    return x,cams,history,paths+[receipt]


def derivatives(job, cfg):
    """Check the shared profile and independent rolls against a numerical camera replay."""
    row = next(r for r in job.data if r.name == "current")
    ii = np.unique(np.r_[row.partitions.p[::7],row.partitions.c[::5],np.arange(0,len(row.j),201)])
    sub = source.subset(row,ii)
    sub.partitions = tagged(job.chart,sub,"current")
    theta = np.array(cfg["reference_mm"],float)
    probe = np.linspace(.3,1.2,N+1)
    h = .0001
    trial = rolled(job.parent,h*probe[-1])
    shift = theta+h*probe[:N]
    r,_,b = adjusted(job,sub,job.parent,theta,True)
    t = adjusted(job,sub,trial,shift,False)[0]
    raw = float(np.max(abs((r-t)/h-b@probe)))
    edge = 0.
    if job.obs is not None:
        r,_,b = native(job,job.parent,theta,True)
        t = native(job,trial,shift,False)[0]
        edge = float(np.max(abs((r-t)/h-b@probe)))
    require(max(raw,edge)<.001, "roll or installed-edge Jacobian failed")
    return dict(name=job.v.name,centre_error=job.roll_check,edge=edge,original=raw)


def validate(tested, metrics, parent, data, pairs, seams):
    clocks = [r for r,_,_ in tested]
    totals = {k:sum(r[k] for r in clocks) for k in ("frames","middle","rows","added","visible","visible_mid")}
    totals.update(shots=len(clocks),programmes=len({r["pg"] for r in clocks}),
                  contrasts=sum(len(a) for _,z,_ in tested for k,a in z.items() if k.startswith("drift_")),
                  **{k:sum(len(z.get(k,[])) for _,z,_ in tested) for k in ("source","archive")})
    before = read(parent/"summary.json")["totals"]
    require(all(v==before[k] for k,v in totals.items()),"wrong replay population")
    load = base.motion.base.corners.read_rows
    def common(r):
        return r["target"].startswith(("source","archive","cut_","drift_")) or r["target"] in (
            "ice","rail","other_print")
    prior = [r for r in load(parent/"metrics.csv") if common(r)]
    cur = [r for r in metrics if common(r) and r["group"] != "active"]
    totals["verified"] = rig.comparison(cur,prior,("group","target"))
    def keys(records):
        return sorted((r["name"],int(r["pts"]),int(r["left"]),int(r["right"])) for r in records)
    require(keys(load(parent/"paired.csv"))==keys(pairs), "changed paired observations")
    all_six = np.isfinite(data["y"]).all(1)
    totals.update(active=sum(r["active"] for r in clocks),held_out=before["held_out"],pairs=len(pairs),
                  six=int(all_six.sum()),columns=len(all_six),native=int(np.isfinite(data["y"]).sum()),
                  complete_shots=len(set(data["name"][all_six])),complete_programmes=len(set(data["pg"][all_six])),
                  seams=len(seams),lower_cap=sum("adaptive_lower_cap" in r for r in seams),
                  yellow_lower=sum("adaptive_yellow_lower" in r for r in seams))
    return totals


def stripe_job(job, data, cfg, stripe, out):
    """Use every original site once and add only noncoincident native paint readings."""
    cur = next(r for r in job.data if r.name=="current")
    proof = job.stripe = obs.stripe_readings(job,cur,stripe,out/"stripe.npz")
    old = proof.old
    y = np.sum(old.n*(old.uv-old.start),axis=1)
    factor = source.image.emphasis(y,proof.verified,np.zeros(len(y),int),[stripe["tail_rise"]])
    weight = cur.weight.copy()
    scale = stripe["precision_scale"]
    require(scale>0.,"invalid stripe precision")
    weight[proof.take] *= factor*np.where(proof.verified,scale,1.)
    rows = [NS(**dict(vars(cur),weight=weight)) if r is cur else r for r in job.data]
    if proof.add.any():
        new = source.subset(proof.new,proof.add)
        _,inv,count = np.unique(new.j,return_inverse=True,return_counts=True)
        new.weight = scale*np.minimum(1.,2./np.sqrt(count[inv.ravel()]))
        new.partitions = tagged(job.chart,new,"stripe")
        rows.append(new)
    return ready(NS(**dict(vars(job),data=rows)),data,cfg)


def stripe_report(job,models):
    proof = job.stripe
    y = obs.stripe_scores(proof,models)["stripe_grid"]
    pts = job.c.pts[proof.new.j]
    third = proof.new.uv[:,0]//640
    for time in np.unique(pts):
        for i,name in enumerate(("left","middle","right")):
            mask = (pts==time)&(third==i)
            if mask.any():
                yield dict(pts=int(time),third=name,n=int(mask.sum()),**dict(zip(models,np.median(y[mask],axis=0))))


def execute(views, root, out, workers, cfg):
    cfg = dict(cfg)
    stripe = cfg.pop("stripe")
    parent = out.parent/"rig_balance"
    ctx = base.context(root,out,read(root/"ptz_panel_depth.json"))
    prior = {r["name"]:r for r in base.motion.base.corners.read_rows(parent/"clock.csv")}
    data = obs.evidence(views,out,ctx.plan,workers)
    active = selected(views,data,cfg)
    require(set(prior)=={v.name for v in views},"incomplete clock coverage")
    files = [out/p for p in ("bottom.npz","bottom.json","identities.csv","source.npz")]
    modes = MODES
    history,geometry,rigs,initial = [],[],[],[]
    cameras = {}
    ref = np.array(cfg["reference_mm"],float)
    with ThreadPoolExecutor(workers) as pool:
        print("prepare installed edges",len(active),flush=True)
        jobs = list(pool.map(lambda v:ready(prepare(v,out,ctx,cfg),data,cfg),active))
        by_name = {j.v.name:j for j in jobs}
        for j in jobs:
            cameras[j.v.name] = dict(working=(ref,j.c),adaptive=(ref,j.parent))
            rigs.append(dict(base.rig_report(j,j.c,"working"),roll_mrad=0.))
            rigs.append(dict(base.rig_report(j,j.parent,"adaptive"),roll_mrad=0.))
        target = by_name[stripe["shot"]]
        guarded = stripe_job(target,data,cfg,stripe,out)
        files.append(out/"stripe.npz")
        guarded_cfg = dict(cfg,stripe=stripe,proof=digest(files[-1]),
                           extra=base.motion.local.source_key(stripe_job,obs.stripe_readings,obs.distinct))
        for mode in TESTS:
            use_stripe = mode in ("anchored","surveyed")
            fitting = [guarded if j is target and use_stripe else j for j in jobs]
            if mode == "surveyed":
                fitting = [NS(**dict(vars(j),parent=j.c)) for j in fitting]
            x,cams,steps,paths = candidate(fitting,pool,out,guarded_cfg if use_stripe else cfg,
                                          mode,[] if use_stripe else initial)
            files.extend(paths)
            history.extend(steps)
            geometry.append(dict(mode=mode,**dict(zip(PARAMS,x)),cost=steps[-1]["after"]))
            for j,cam,angle in zip(fitting,cams,x[N:]):
                require(cam.rig[37]==j.parent.rig[37],"changed line timing")
                rigs.append(dict(base.rig_report(j,cam,mode),roll_mrad=angle))
                cameras[j.v.name][mode] = (x[:N],cam)
        jacobian = list(pool.map(lambda j:derivatives(j,cfg),jobs))
        def evaluate(v):
            return obs.replay(v,out,by_name.get(v.name),cameras.get(v.name),ctx,cfg,data,prior[v.name])
        print("replay material and clock",len(views),flush=True)
        tested = list(pool.map(evaluate,views))
    metrics = list(obs.metrics(tested,modes))
    sections0,seams,pairs = [[r for _,_,t in tested for r in t[i]] for i in range(3)]
    totals = validate(tested,metrics,parent,data,pairs,seams)
    proof = target.stripe
    totals.update(stripe_rows=len(proof.new.j),stripe_verified=int(proof.verified.sum()),
                  stripe_fresh=int(proof.add.sum()),stripe_frames=len(np.unique(proof.new.j)))
    totals.update(fit_rows=sum(len(r.j) for j in jobs for r in j.data),
                  native_fit=sum(len(j.obs.j) for j in jobs if j.obs is not None))
    require(totals["native"]==totals["native_fit"] and totals["held_out"]==0,"incomplete native fit")
    tables = dict(geometry=geometry,rig=rigs,history=history,jacobian=jacobian,metrics=metrics,
                  stripe=list(stripe_report(target,cameras[target.v.name])),
                  sections=sections0,seams=seams,paired=pairs,clock=[r for r,_,_ in tested])
    for key,rows in tables.items():
        p = out/(key+".csv")
        csv_file(p,rows)
        files.append(p)
    failures = {k:{n:int((data["status"][:,i]==t).sum()) for t,n in enumerate(obs.REASONS)}
                for i,k in enumerate(("print","kick"))}
    return dict(totals=totals,bottom=failures,registered=False,geometry=geometry,modes=modes),files


def run(args):
    cv2.setNumThreads(1)
    obs.gap.run(args)
    views,ref = base.motion.local.view_pool(args)
    root = args.spec.resolve().parent
    spec = root/"ptz_panel_height.json"
    cfg = read(spec)
    require(cfg["schema"]=="rinkspace.ptz-panel-height/1","different height configuration")
    out = (ref/"opening_joint"/"separation").resolve()/"panel_height"
    require(out.resolve()==out and (out/"solution").resolve()==out/"solution","invalid panel output")
    out.mkdir(exist_ok=True)
    key = dict(parent=digest(out.parent/"rig_balance"/"gap.json"),session=digest(Path(__file__)),
               review=digest(Path(obs.__file__)),spec=digest(spec))
    receipt = out/"summary.json"
    if receipt.exists():
        report = read(receipt)
        require(report["key"]==key and all(digest(out/k)==h for k,h in report["hashes"].items()),
                "changed installation evidence")
    else:
        report,files = execute(views,root,out,args.workers,cfg)
        save_json(receipt,dict(key=key,hashes={p.relative_to(out).as_posix():digest(p) for p in files},**report))
    print("installed panel",report["totals"],flush=True)
    return 0
