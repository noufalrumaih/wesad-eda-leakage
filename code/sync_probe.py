import sys, json, numpy as np, pandas as pd, datetime as dt
from scipy.signal import butter, sosfiltfilt, resample_poly
d=sys.argv[1]; s=sys.argv[2]
hdr=open(f'{d}/{s}_respiban.txt').readlines()[1]
h=json.loads(hdr[2:]); h=list(h.values())[0]
print(h['date'],h['time'])
e4=open(f'{d}/{s}_E4_Data/ACC.csv').readline().split(',')[0]
e4t=float(e4); print('E4 start UTC', dt.datetime.utcfromtimestamp(e4t))
r=pd.read_csv(f'{d}/{s}_respiban.txt',sep='\t',comment='#',header=None,usecols=[6,7,8]).values.astype(np.float32)
r=(r-28000)/(38000-28000)*2-1
print('respiban dur s', len(r)/700)
rm=np.linalg.norm(r,axis=1)
rm32=resample_poly(rm,32,700)
a=pd.read_csv(f'{d}/{s}_E4_Data/ACC.csv',header=None,skiprows=2).values/64.0
am=np.linalg.norm(a,axis=1); print('e4 dur s',len(am)/32)
sos=butter(4,2,'hp',fs=32,output='sos')
x=sosfiltfilt(sos,rm32); y=sosfiltfilt(sos,am)
np.save(f'{s}_rm32.npy',rm32)
# find lag: E4 index = chest index + lag
from scipy.signal import correlate
n=min(len(x),len(y))
# use first 15 min of chest for tap
seg=x[:32*900]
c=correlate(y[:32*1800],seg,mode='valid')
cn=c/ (np.linalg.norm(seg)+1e-9)
lag=np.argmax(np.abs(cn)); print('lag samples',lag,'= s',lag/32)
top=np.argsort(-np.abs(cn))[:5]; print('top lags s',top/32, np.abs(cn)[top])
