"""For every step: the two meshes that meet and the wheel's heights around it."""
import sys; sys.path.insert(0,"tools")
import numpy as np
from trackray import Track
import track_sim as ts
for t in sys.argv[1:]:
    T=Track(t); print("==",t)
    rows=[]
    for name,p,v in ts.lanes(T.dir):
        p,v=ts.resample(p,v)
        k=6; n=len(p); I=np.arange(n)
        d=p[np.minimum(I+k,n-1),:2]-p[np.maximum(I-k,0),:2]; d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        L=np.column_stack([-d[:,1],d[:,0]])
        for wi,(a,s) in enumerate(ts.WHEELS):
            q=np.column_stack([p[:,:2]+d*a+L*s,p[:,2]]); z,tri=T.down(q)
            zi=np.where(np.isnan(z),p[:,2],z); dz=np.diff(zi,prepend=zi[:1])
            med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(dz,6,mode="edge"),13),axis=1)
            for i in np.flatnonzero(abs(dz-med)>ts.STEP):
                w=np.arange(max(i-5,0),min(i+5,n))
                rows.append((abs(dz[i]-med[i]),q[i,0],q[i,1],T.name(tri[i-1]),T.name(tri[i]),name,wi,np.round((zi[w]-zi[i-1])*100).astype(int).tolist(),v[i]*3.6))
    rows.sort(key=lambda r:-r[0]); seen=[]
    for r in rows:
        if any(np.hypot(r[1]-x,r[2]-y)<6 for x,y in seen): continue
        seen.append((r[1],r[2]))
        print(f"{r[0]*100:3.0f}cm ({r[1]:7.1f},{r[2]:7.1f}) {r[3][:30]:30s}->{r[4][:30]:30s} {r[5]:10s} w{r[6]} {r[8]:3.0f}km/h {r[7]}")
