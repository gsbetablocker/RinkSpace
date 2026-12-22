"""Original-pixel measurements of the visible parts of the rear skate in two crossings."""
import cv2
import numpy as np
from joint_review import SourceVideo,meta

# Source seconds, native broadcast pixels. The five fields are collar, toe of
# the white upper, front pick, blade tail, and two points on exposed steel.
# A hidden end has no pixel target. All rows here belong to the athlete's left foot.
READINGS={
    46.96: [(895,851),(979,918),(985,927),(875,927),(885,927),(975,929)],
    47.10: [(892,860),(988,930),(993,938),None,(890,946),(983,941)],
    47.18: [(909,854),(991,939),(996,947),None,(946,954),(991,950)],
    47.24: [(923,856),(998,942),(1001,950),None,(972,958),(996,954)],
    47.30: [None,(998,942),(1003,949),None,(989,956),(999,952)],
    47.38: [None,None,None,(848,959),(852,959),(888,959)],
    47.46: [None,None,None,(870,962),(877,962),(913,964)],
    187.20:[(994,861),None,None,(949,940),(956,940),(1011,937)],
    187.32:[None,(1073,911),(1079,916),(961,916),(970,916),(1003,918)],
    187.40:[None,(1091,912),(1098,916),None,(1068,917),(1094,916)],
    187.46:[(1038,859),(1106,911),(1113,917),None,(1069,920),(1109,916)],
    187.50:[(1040,859),(1116,909),(1124,915),None,(1082,914),(1120,915)],
    187.56:[(1055,850),(1134,902),(1142,909),None,(1110,910),(1139,909)],
    187.68:[(1086,833),(1147,901),(1153,912),None,(1131,902),(1151,911)],
    187.80:[(1096,807),None,(1123,900),None,(1134,878),(1124,898)],
}

# Additional native-frame readings across the programme, anatomical side.
PROGRAMME_READINGS=[
    {**READINGS,
     27.14:[None,None,None,None,(853,948),(904,947)],
     73.62:[None,(782,973),(760,985),(750,897),(751,911),(754,965)],
     118.58:[(562,606),None,(510,587),(490,635),(505,596),(493,626)],
     118.64:[None,None,(489,606),(483,654),(484,614),(482,645)],
     118.68:[(550,636),None,(483,624),(489,675),(481,638),(486,663)],
     118.72:[None,None,(485,641),(501,694),(484,652),(497,686)],
     118.76:[(569,669),None,(491,658),(518,709),(491,669),(512,699)],
     118.80:[None,None,(504,680),(547,729),(505,689),(538,722)],
     118.82:[(601,688),None,(516,693),(563,739),(522,705),(554,733)],
     118.86:[None,None,(548,717),(600,760),(553,727),(590,751)],
     118.92:[None,None,None,None,(617,768),(655,786)],
     132.68:[None,(962,842),(960,846),(1044,844),(969,846),(1034,844)],
     137.78:[None,None,(999,869),(889,887),(908,882),(985,874)],
     137.80:[None,None,(1014,861),(900,876),(921,871),(1001,864)],
     137.82:[None,None,(1025,854),(914,866),(932,862),(1012,857)],
     187.18:[None,None,None,(950,946),(952,947),(1029,945)]},
    {27.14:[None,(975,998),(973,1011),(854,1014),(866,1015),(960,1019)],
     73.62:[None,(1126,980),(1131,996),(1010,1006),(1019,1004),(1121,1000)],
     78.26:[None,(875,911),(874,929),(974,915),(884,931),(961,918)],
     132.68:[None,(761,834),(756,844),(833,861),(763,848),(830,859)],
     139.32:[None,(1146,898),(1146,910),(1066,917),(1077,916),(1138,912)],
     187.18:[None,(1105,983),(1101,1003),None,(1048,966),(1100,1002)]},
]


def material_tracks(pts, readings=READINGS, windows=((46.82,47.62),(187.06,187.92))):
    """Track real marks on adjacent frames, stopping on loss or contradictory feature flow."""
    src=SourceVideo(meta['source']['path'],(1,12800))
    n=len(pts);xy=np.zeros((n,6,2));weight=np.zeros((n,6));direct=np.zeros((n,6),bool)
    for start,end in windows:
        ids=np.flatnonzero((pts/12800>=start)&(pts/12800<=end))
        frames={i:cv2.cvtColor(src.read(int(pts[i])),cv2.COLOR_RGB2GRAY) for i in ids}
        for sec,row in readings.items():
            i=int(np.searchsorted(pts,round(sec*12800)))
            if i not in frames:continue
            valid=np.array([v is not None for v in row])
            raw=np.array([[0.,0.] if v is None else v for v in row],'f4')
            for direction in (-1,1):
                pos=raw.copy();ok=valid.copy()
                for step in range(1,5):
                    j=i+step*direction;k=j-direction
                    if j not in frames:break
                    opt=dict(winSize=(15,15),maxLevel=2)
                    nxt,st,_=cv2.calcOpticalFlowPyrLK(frames[k],frames[j],pos[:,None],None,**opt)
                    rev,back,_=cv2.calcOpticalFlowPyrLK(frames[j],frames[k],nxt,None,**opt)
                    ok &= st[:,0].astype(bool)&back[:,0].astype(bool)&(np.linalg.norm(rev[:,0]-pos,axis=-1)<.8)
                    # Do not extrapolate a disappearing toe into the foreground boot.
                    for kmark in range(6):
                        blocked=any((sec<ss<=pts[j]/12800 or pts[j]/12800<=ss<sec) and
                                    sample[kmark] is None for ss,sample in readings.items())
                        if blocked:ok[kmark]=False
                    pos=nxt[:,0]
                    w=(1-step/5)*ok
                    xy[j]+=pos*w[:,None];weight[j]+=w
            direct[i]=valid
    src.close()
    xy/=np.maximum(weight[...,None],1.e-10)
    weight=np.minimum(weight,.8)
    for sec,row in readings.items():
        i=np.searchsorted(pts,round(sec*12800))
        for k,v in enumerate(row):
            if v is not None:xy[i,k]=v;weight[i,k]=1.
            else:weight[i,k]=0.
    return xy,weight,direct
