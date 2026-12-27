"""Builds the tracks one at a time; each only starts when enough memory is free."""
import json,subprocess,sys,time,psutil,ctypes
class M(ctypes.Structure):
    _fields_=[("l",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in "tp ap tpf apf tv av aev".split()]
def free():
    m=M(); m.l=ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return min(m.ap,m.apf)/2**30
RAM={"bern_altstadt":19,"zuerich_west":21,"basel_mitte":21,"glarus_netstal":13}
try: RAM.update(json.load(open("cache/build_ram.json")))      # own tracks: {"request name": GB}
except OSError: pass
jobs=[(a,RAM.get(a,18)) for a in sys.argv[2:]]      # py tools/build_queue.py <how many> <request names ...>
n=0; t0=time.time()
stop=int(sys.argv[1])
while jobs and n<stop:
    f=free(); ac=any(p.info["name"]=="acs.exe" for p in psutil.process_iter(["name"]))
    j=next((j for j in jobs if f>=j[1]),None)
    if j is None or ac:
        if time.time()-t0>6*3600: print("gave up waiting, free",round(f,1),flush=True); break
        time.sleep(20); continue
    jobs.remove(j); n+=1; t=time.time()
    with open(f"cache/rd_{j[0]}.log","w") as o:
        r=subprocess.run([sys.executable,"tools/rebuild_request.py",f"tools/{j[0]}.json"],stdout=o,stderr=subprocess.STDOUT).returncode
    if r: print(open(f"cache/rd_{j[0]}.log").read()[-600:],flush=True)
    print(j[0],"exit",r,round((time.time()-t)/60,1),"min, free before",round(f,1),flush=True); t0=time.time()
print("left:",[j[0] for j in jobs])
