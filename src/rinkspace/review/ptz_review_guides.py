"""Display-only vector guides for unmodified local footage. Numeric decisions never use these."""

from __future__ import annotations

import base64
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import ptz_review_audit as audit
from .ptz_inputs import digest, read, require
from .ptz_audit import save_json


@lru_cache(maxsize=1)
def paths(f, metres):
    blocks, layer, path = [], [], []
    for j,(key,p) in enumerate(f.paths.items()):
        kind = p["kind"]
        if kind==8:
            # Simplify the flat artwork before bending it onto the actual board.
            v = np.asarray(p["vertices"],np.float32)
            flat = cv2.approxPolyDP(v, .0003/metres, False).reshape(-1,2).astype(float)
            if len(flat)<2:
                continue
            pieces = np.maximum(1,np.ceil(abs(np.diff(flat[:,0]))*metres/.15)).astype(int)
            x = np.arange(len(flat))
            cut = np.cumsum(np.r_[0,pieces])
            q = np.arange(cut[-1]+1)
            site = np.asarray(f.core.board_points(f.board,np.interp(q,cut,flat[:,0]),np.interp(q,cut,flat[:,1])))
        else:
            count = {7:4097,0:257,1:257,6:257}[kind]
            site = f.exact(key,np.linspace(0., f.period if kind==7 else 1.,count))
        blocks.append(site)
        layer.extend([{"ice":1,"board":2,"advertisement":3}[p["layer"]]]*len(site))
        path.extend([j]*len(site))
    xyz = np.vstack(blocks)
    # Cheap conservative block test followed by the same native rolling-shutter projection.
    stride = 24
    first = np.arange(0,len(xyz),stride)
    low,high = [op.reduceat(xyz,first,axis=0) for op in (np.minimum,np.maximum)]
    return (xyz, np.array(layer), np.array(path), stride, (low+high)*.5,
            np.linalg.norm(high-low,axis=1)*.5)


def guide(f,cam,i,pose,scene):
    xyz,layer,path,stride,centre,radius = scene
    rot = pose["rotation"][i]
    eye = pose["centre"][i]
    hx,hy = 1700/pose["fx"][i],1300/pose["fy"][i]
    def inside(points,r):
        x,y,z = ((points-eye)@rot.T).T
        return (z+r>0)&(abs(x)<hx*(z+r)+r)&(abs(y)<hy*(z+r)+r)
    keep = np.flatnonzero(inside(centre,radius))
    ids = (keep[:,None]*stride+np.arange(stride)).ravel()
    ids = ids[ids<len(xyz)]
    ids = ids[inside(xyz[ids],0.)]
    if not len(ids):
        return ""
    proj = cam.project(f.core,np.full(len(ids),i),xyz[ids])
    u,v = proj["uv"].T
    good = (proj["status"]==0)&np.isfinite(u)&np.isfinite(v)
    adjacent = good[1:]&good[:-1]&(np.diff(ids)==1)&(np.diff(path[ids])==0)
    for x,b in ((u,1920),(v,1080)):
        adjacent &= (np.maximum(x[1:],x[:-1])>=-2)&(np.minimum(x[1:],x[:-1])<b+2)
    chunks = []
    for a,b in np.flatnonzero(np.diff(np.r_[False,adjacent,False])).reshape(-1,2):
        points = np.ascontiguousarray(proj["uv"][a:b+1],np.float32)
        if len(points)>2:
            points = cv2.approxPolyDP(points,.18,False).reshape(-1,2)
        if len(points)>1:
            chunks.append([[-layer[ids[a]],len(points)]])
            chunks.append(np.rint(np.clip(points,-4000,4000)*8))
    if not chunks:
        return ""
    return base64.b64encode(np.vstack(chunks).astype("<i2").tobytes()).decode("ascii")


def build(w,k,work,meta):
    cv2.setNumThreads(1)
    item = read(w["out"]/"automatic/summary.json")["shots"][k]
    camera = w["out"]/"automatic"/item["selected"]/(k+".npz")
    require(digest(camera)==item["final"]["camera"],"changed projection")
    cam = audit.replace_camera(camera)
    f = audit.field(w)
    f.core.motion_projection_threads = 1
    scene = paths(f,w["metres"])
    pose = cam.pose(f.core,cam.time)
    require(not pose["status"].any(),"invalid display pose")
    file = work/(k+".js")
    tmp = file.with_suffix(".partial")
    with tmp.open("w",encoding="ascii") as stream:
        stream.write("setGuide("+str(int(cam.pts[0]))+","+str(w["step"])+",[\n")
        for i in range(len(cam.pts)):
            stream.write('"'+guide(f,cam,i,pose,scene)+'",\n')
        stream.write("]);\n")
    tmp.replace(file)
    save_json(file.with_suffix(".json"),dict(meta=meta,frames=len(cam.pts),sha256=digest(file)))
    return len(cam.pts)


def run(args):
    root = audit.root(args.job,args.output)/args.arm/"guides"
    tasks = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for _, w in audit.jobs(args.job,args.arm):
            n = w["scope"]["programme_id"]
            work = root/n
            work.mkdir(parents=True,exist_ok=True)
            meta = dict(camera=audit.verify(w)["camera"],field=w["field"],source=w["source_sha256"],
                        method=digest(__file__))
            for k in w["shots"]:
                if (work/(k+".json")).exists():
                    m = read(work/(k+".json"))
                    require(m["meta"]==meta and digest(work/(k+".js"))==m["sha256"],"changed guide "+k)
                else:
                    tasks[pool.submit(build,w,k,work,meta)]=(n,k)
        for job in as_completed(tasks):
            print(*tasks[job],job.result(),"preview frames",flush=True)
    return 0
