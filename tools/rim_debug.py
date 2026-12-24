import sys,pickle,tempfile; sys.path[:0]=["."]
import numpy as np
from pathlib import Path
from irlmap.scene import ramps, roads as R
from irlmap import native
reg,roads,index=pickle.loads((Path(tempfile.gettempdir())/"irlmap_section"/(sys.argv[1]+".pkl")).read_bytes())
ms=[]; own=[]
for n,r,m in R.ribbons(roads,index=index):
    T=ramps.surface([m]); ms.append(T); own+= [n]*len(T)
T=np.concatenate(ms); own=np.array(own); fl=ramps.flat(T)
for a in sys.argv[2:]:
    x,y=map(float,a.split(",")); near=(abs(T[:,:,0]-x).min(axis=1)<12)&(abs(T[:,:,1]-y).min(axis=1)<12)&fl
    Q=T[near]; o=own[near]; mid=np.array([x,y,0]); b=native.Bvh(Q-mid)
    P,out,s=ramps.rims(Q); print("##",a,len(Q),set(o))
    # all layers at the point and beside it
    for dx in np.arange(-1,1.01,.25):
        z=1e3; L=[]
        for _ in range(6):
            t,i,_ =b.cast([[dx,0,z]],(0,0,-1),3000)
            if i[0]<0: break
            z=z-t[0]; L.append((round(z,3),o[i[0]])); z-=.002
        print("  ",dx,L)
    def D(e):
        u=e[1,:2]-e[0,:2]; t=np.clip((np.array([x,y])-e[0,:2])@u/(u@u),0,1); return np.hypot(*(e[0,:2]+t*u-[x,y]))
    d=[D(e) for e in P]
    for i in np.argsort(d)[:6]:
        for u in (.2,.8):
            p=P[i,0]+(P[i,1]-P[i,0])*u; oo=out[i].mean(axis=0); oo/=np.hypot(*oo)
            f=ramps._foot(b,(p-mid)[None],oo[None],s[i:i+1])
            t,k,_=b.cast(np.column_stack([p[:2]+oo*ramps.REACH[:,None],np.full(10,p[2]+.35)])-mid,(0,0,-1),1.35)
            print(f"   {d[i]:.2f} {p.round(2)} o{oo.round(2)} s{s[i]:.2f} {[round(float((.35-a)*100)) if q>=0 else None for a,q in zip(t,k)]} {f[1]}")
