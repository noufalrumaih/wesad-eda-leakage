import sys, json, time, os, numpy as np, pandas as pd
from scipy.signal import resample_poly
d,s,size=sys.argv[1],sys.argv[2],int(sys.argv[3])
f=f'{d}/{s}_respiban.txt'
for _ in range(60):
    if os.path.exists(f) and os.path.getsize(f)==size: break
    time.sleep(3)
with open(f) as fh:
    fh.readline(); h=json.loads(fh.readline()[2:])
h=list(h.values())[0]
r=pd.read_csv(f,sep='\t',comment='#',header=None,usecols=[6,7,8],dtype=np.float32).values
r=(r-28000)/(38000-28000)*2-1
rm=np.linalg.norm(r,axis=1)
np.save(f'{s}_rm32.npy',resample_poly(rm,32,700))
json.dump({'date':h['date'],'time':h['time'],'n700':len(rm)},open(f'{s}_chest.json','w'))
print(s,h['date'],h['time'],len(rm)/700)
