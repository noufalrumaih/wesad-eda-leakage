import json,numpy as np,pandas as pd,datetime as dt
from scipy.signal import butter,sosfiltfilt,correlate
import os
D=os.environ.get('WESAD_DIR', 'WESAD')
subs=['S2','S3','S4','S5','S6','S7','S8','S9','S10','S11','S13','S14','S15','S16','S17']
sos=butter(4,2,'hp',fs=32,output='sos')
def env(v): return np.convolve(np.abs(v),np.ones(8)/8,'same')
out={}
for s in subs:
    c=json.load(open(f'{s}_chest.json'))
    y,m,d=map(int,c['date'].split('-')); H,M,S=c['time'].split(':')
    t_local=dt.datetime(y,m,d,int(H),int(M),int(float(S)))
    t_utc=(t_local-dt.timedelta(hours=2)).replace(tzinfo=dt.timezone.utc).timestamp()
    e4t=float(open(f'{D}/{s}/{s}_E4_Data/ACC.csv').readline().split(',')[0])
    clock=t_utc-e4t   # seconds into E4 record where chest starts
    rm=np.load(f'{s}_rm32.npy'); x=env(sosfiltfilt(sos,rm))
    a=pd.read_csv(f'{D}/{s}/{s}_E4_Data/ACC.csv',header=None,skiprows=2).values/64.0
    yv=env(sosfiltfilt(sos,np.linalg.norm(a,axis=1)))
    seg=x[:32*900]; seg=seg-seg.mean()
    lo=max(0,int((clock-120)*32)); hi=int((clock+120)*32)+len(seg)
    yy=yv[lo:hi]-yv[lo:hi].mean()
    cc=correlate(yy,seg,'valid'); w=np.convolve(yy**2,np.ones(len(seg)),'valid')**0.5
    cn=cc/(w*np.linalg.norm(seg)+1e-9); k=int(np.argmax(cn))
    xc=(lo+k)/32
    out[s]={'clock':round(clock,2),'xcorr':round(xc,2),'diff':round(xc-clock,2),'r':round(float(cn[k]),3)}
    print(s,out[s])
json.dump(out,open('offsets.json','w'),indent=1)
