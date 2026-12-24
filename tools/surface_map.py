import sys; sys.path[:0]=["tools"]
import numpy as np
from trackray import Track
T=Track(sys.argv[1]); x,y,r,st=map(float,sys.argv[2].split(",")); g=np.arange(-r,r+.01,st); names={}
for dy in g[::-1]:
    z0=np.full(len(g),900.); t,i,_=T.cast(np.column_stack([x+g,np.full(len(g),y+dy),z0]),(0,0,-1),900,7); L=""
    for a,b in zip(t,i):
        n=T.name(b) if b>=0 else "none"; n="_".join(n.split("_")[:-1]) if n!="none" else n
        c=names.setdefault(n,chr(97+len(names)) if len(names)<26 else chr(39+len(names))); L+=c
    print(f"{y+dy:8.1f} {L}")
print({v:k for k,v in names.items()})
