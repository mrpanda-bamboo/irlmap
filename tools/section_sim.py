import sys; sys.path[:0]=["tools","."]
import track_sim as ts, numpy as np
from trackray import Track
T=Track("sec:"+sys.argv[1]); F=[]
have=set(map(tuple,np.unique(np.floor(T.pos[T.idx[T.flag&1>0]].mean(axis=1)[:,:2]/16).astype(int),axis=0).tolist()))
from pathlib import Path
L=ts.lanes(T.dir if len(sys.argv)<3 else Path(__import__("trackray").TRACKS)/sys.argv[2])
assert L, "no lanes"
for n,p,v in L: ts.drive(T,n,p,v,F)
def inside(x,y): return all((int((x+a)//16),int((y+b)//16)) in have for a in(-20,0,20) for b in(-20,0,20))
F=[f for f in F if inside(f[1],f[2]) and not(f[0] in("thing","low") and any(s in f[4] for s in ts.PAINT))]; ts.hanging(T,F)
print("==",sys.argv[1]); [print("  ",x) for x in ts.group(F)]
