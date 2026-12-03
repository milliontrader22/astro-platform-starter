import sys, glob, zipfile, io, numpy as np, pandas as pd
sym = sys.argv[1]; d = sys.argv[2]
frames=[]
for f in sorted(glob.glob(f"{d}/{sym}-1m-*.zip")):
    z=zipfile.ZipFile(f); raw=z.read(z.namelist()[0]).decode()
    lines=raw.splitlines()
    if lines[0].startswith("open_time"): lines=lines[1:]
    a=np.loadtxt(io.StringIO("\n".join(lines)),delimiter=",",usecols=(0,1,2,3,4,5))
    frames.append(a)
a=np.concatenate(frames); a=a[np.argsort(a[:,0])]
_,idx=np.unique(a[:,0],return_index=True); a=a[idx]
np.savez(f"{d}/{sym}_1m.npz", t=(a[:,0]//1000).astype(np.int64), o=a[:,1],h=a[:,2],l=a[:,3],c=a[:,4],v=a[:,5])
print(sym, len(a), pd.to_datetime(a[0,0],unit='ms'), pd.to_datetime(a[-1,0],unit='ms'))
