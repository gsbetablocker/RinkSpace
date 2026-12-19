"""Identify apparent height of paint using independent multiview normal readings.

Camera trajectories stay fixed for this diagnostic. All line offsets and
orientations, circle centres and ring radii are nuisance coordinates. Fitted
height is relative to the supplied camera and never changes the contact plane.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from . import ptz_line_replay as lr, ptz_circle_views as cv
from .ptz_inputs import digest, read, require, checked
from .ptz_report import csv_file

def profile(groups,columns,*,balanced=False,programme=None,sigma=2.5,ridge=.75,steps=10):
    """Schur-eliminate independent local XY terms for each physical carrier."""
    charts={}
    for label,part in groups.items():
        use=slice(None) if programme is None else part["pg"]==programme
        y=part["e"][use]
        if len(y)<10 or len(np.unique(part["mount"][use]))<2:continue
        A=part["A"][use]
        charts[label]=dict(A=A,B=part["B"][use][:,list(columns)],y=y,d=np.zeros(A.shape[1]),
                           w=part["weight"][use] if balanced else 1.)
    z=np.zeros(len(columns))
    for _ in range(steps):
        H=np.eye(len(z))*.001
        g=np.zeros(len(z))
        for part in charts.values():
            A,B,e=part["A"],part["B"],part["y"]
            v=e+A@part["d"]+B@z
            mass=part["w"]/np.hypot(1.,v/sigma)
            M=A.T*mass
            N=B.T*mass
            F=M@B
            C=np.linalg.inv(M@A+np.eye(A.shape[1])*ridge)
            b=M@e
            H+=N@B-F.T@C@F
            g+=N@e-F.T@C@b
            part.update(C=C,F=F,b=b)
        z=-np.linalg.solve(H,g)
        for a in charts.values():a["d"]=-a["C"]@(a["b"]+a["F"]@z)
    for a in charts.values():a["fit"]=a["y"]+a["A"]@a["d"]+a["B"]@z
    require(np.isfinite(z).all() and all(np.isfinite(a["fit"]).all() for a in charts.values()),"unbounded plane")
    return z,charts

def take_rows(item,ctx,cfg,out,trial,state,files):
    from .ptz_line_report import installed
    pg,k,m,_,w,f,c,source=item
    name=pg+"/"+k+".npz"
    cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
    path=trial/"direct"/name
    require(digest(path)==files[name],"changed plane evidence")
    spec=read(checked(w["geometry"]["structure"]))
    code_by_label={p["label"]:p.get("generated_code",-1) for p in spec["paths"]}
    result=defaultdict(list)
    with np.load(path) as direct:
        require(np.array_equal(direct["clock"],c.pts) and str(direct["source"])==source,"wrong plane camera")
        for origin in ("native","neighbours"):
            file=out/origin/name
            require(str(direct[origin+"_proof"])==digest(file),"wrong plane controls")
            with np.load(file) as z:
                if not len(z["base"]):continue
                t=z["kind"]
                use=(t==lr.LINE)|(((t==lr.ARC)|((t==lr.HISTORY)&z["confirmed"]))&(z["branch"]>1.25))
                if not use.any():continue
                s={h:z[h][use] for h in ("kind","label","frame","xyz","n","uv","shift","base")}
            final=lr.changed_locations(s,f,after)
            codes,ii=np.unique(s["label"],return_inverse=True)
            for phase,scene,camera,xyz,check in (("before",f,c,s["xyz"],s["base"]),
                                ("after",after,cam,final,direct[origin+"_error"][use])):
                p=camera.project(f.core,s["frame"],xyz,jac=True)
                e=np.sum((s["uv"]-p["uv"])*s["n"],axis=1)
                require(not p["status"].any() and np.allclose(e,check,atol=.0001,rtol=0),"plane replay mismatch")
                e[s["kind"]==lr.HISTORY]+=s["shift"][s["kind"]==lr.HISTORY]
                J=-np.einsum("ij,ijk->ik",s["n"],p["jacobian_xyz"])/(100*w["metres"])
                # Tangential y displacements on tilted paint include their optical z.
                if getattr(scene,"marking_plane",None) is not None:J[:,1]+=J[:,2]*scene.marking_plane[1]
                paths={v["label"]:v for v in scene.paths.values() if v["layer"]=="ice"}
                for code,label in enumerate(codes):
                    path_info=paths[label]
                    line=path_info["kind"]==0
                    axis=np.asarray(path_info["parameters"])
                    if line:
                        # Connector endpoints and goal templates are not independent long baselines.
                        family=code_by_label[label]
                        if not (300<=family<324 or 400<=family<403):continue
                        group=label
                    else:group=label.rsplit(":",1)[0]
                    pick=ii==code
                    for kind in np.unique(s["kind"][pick]):
                        i=np.flatnonzero(pick&(s["kind"]==kind))
                        xy=xyz[i,:2]
                        if line:
                            v=axis[3:5]-axis[:2]
                            d=(xy-axis[:2])@v/(v@v)
                            r=J[i,:2]@np.array([-v[1],v[0]])/np.linalg.norm(v)
                        else:
                            radial=(xy-axis[:2])/axis[3]
                            d=np.arctan2(radial[:,1],radial[:,0])
                            r=np.sum(J[i,:2]*radial,axis=1)
                        mat=np.c_[e[i],J[i],xy*w["metres"],d,r]
                        result[phase,int(kind),group].append((pg,m,label,mat))
    return result

def collate(parts,programmes,mounts,line):
    labels=sorted({p[2] for p in parts})
    count=np.array([len(p[3]) for p in parts])
    pg,m,band=(np.repeat([keys.index(row[j]) for row in parts],count)
               for j,keys in enumerate((programmes,mounts,labels)))
    e,jx,jy,jz,x,y,station,r=np.vstack([p[3] for p in parts]).T
    if line:A=np.c_[r,r*(station-.5)]
    else:A=np.c_[jx,jy,r[:,None]*np.eye(len(labels))[band]]
    B=jz[:,None]*np.c_[np.ones(len(r)),x/30.,y/15.]
    tile=np.floor(station*(60 if line else 54/np.pi)).astype(int)
    _,ix,hits=np.unique(np.c_[pg,m,band,tile],axis=0,return_inverse=True,return_counts=True)
    return dict(A=A,B=B,e=e,pg=pg,mount=m,weight=1./np.maximum(1.,hits[ix]/45.))

def encoded(values):
    return {key:float(v) for key,v in zip(("p50","p95"),np.percentile(np.abs(values),[50,95]))}

def measure(parts,programmes,mounts):
    rows=[]
    details=[]
    phases=sorted({k[:2] for k in parts})
    for phase,kind in phases:
        mode={lr.ARC:"direct",lr.HISTORY:"reread",lr.LINE:"line"}[kind]
        groups={}
        for key in list(parts):
            if key[:2]!=(phase,kind):continue
            batch=parts.pop(key)
            if sum(len(p[3]) for p in batch)>=80:
                groups[key[2]]=collate(batch,programmes,mounts,kind==lr.LINE)
        for j in [None,*range(len(programmes))]:
            base=dict(phase=phase,material=mode,programme="all" if j is None else programmes[j])
            for model,cols,bal in (("xy",(),False),("transverse",(0,2),False),("full",(0,1,2),False),
                                   ("balanced",(0,1,2),True)):
                if j is not None and model in ("xy","balanced"):continue
                z,t=profile(groups,cols,programme=j,balanced=bal)
                if not t:continue
                fit=np.concatenate([a["fit"] for a in t.values()])
                dz={("z_cm","x30_cm","y15_cm")[k]:v for k,v in zip(cols,z)}
                rows.append(dict(**base,model=model,groups=len(t),n=len(fit),**dz,**encoded(fit)))
                if j is None and not bal:
                    for label,a in t.items():
                        details.append(dict(**base,model=model,label=label,n=len(a["fit"]),
                                            **encoded(a["fit"]),**{"observed_"+k:v for k,v in encoded(a["y"]).items()}))
                del t,fit
        del groups
    return rows,details

def audit(ctx,job,cfg,out,trial,dest,workers):
    state=np.array(read(trial/"proposal.json")["state"])
    files=read(trial/"direct/files.json")
    parts=defaultdict(list)
    programmes,mounts=set(),set()
    def one(item):return take_rows(item,ctx,cfg,out,trial,state,files)
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(one,cv.items(ctx,job)):
            for k,items in result.items():
                parts[k].extend(items)
                programmes.update(v[0] for v in items)
                mounts.update(v[1] for v in items)
    rows,details=measure(parts,sorted(programmes),sorted(mounts))
    csv_file(dest/"height_profiles.csv",rows)
    csv_file(dest/"height_materials.csv",details)
    return [r for r in rows if r["programme"]=="all"]
