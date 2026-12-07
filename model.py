import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from time import perf_counter
CITIES='Beijing,39.90,116.40;Shanghai,31.23,121.47;Guangzhou,23.13,113.26;Chengdu,30.57,104.07;Wuhan,30.59,114.30;Shenyang,41.80,123.43;Harbin,45.80,126.53;Changchun,43.82,125.32;Dalian,38.91,121.61;Tianjin,39.12,117.20;Jinan,36.65,117.12;Qingdao,36.07,120.38;Zhengzhou,34.75,113.62;Xian,34.34,108.94;Lanzhou,36.06,103.83;Urumqi,43.83,87.62;Kunming,25.04,102.71;Guiyang,26.65,106.63;Nanning,22.82,108.32;Fuzhou,26.08,119.30;Hangzhou,30.27,120.15;Nanjing,32.06,118.80;Suzhou,31.30,120.59;Ningbo,29.87,121.55;Wuxi,31.49,120.31;Hefei,31.82,117.23;Nanchang,28.68,115.86;Changsha,28.23,112.94;Chongqing,29.56,106.55;Shenzhen,22.54,114.06;Dongguan,23.02,113.75;Foshan,23.02,113.12;Zhuhai,22.27,113.58;Haikou,20.04,110.20;Sanya,18.25,109.51;Xiamen,24.48,118.09;Quanzhou,24.87,118.67;Wenzhou,28.00,120.70;Jinhua,29.08,119.65;Shaoxing,30.00,120.58;Yangzhou,32.39,119.41;Nantong,31.98,120.89;Xuzhou,34.20,117.28;Linyi,35.10,118.35;Yantai,37.46,121.45;Weifang,36.71,119.16;Shijiazhuang,38.04,114.51;Tangshan,39.63,118.18;Taiyuan,37.87,112.55;Hohhot,40.84,111.75;Baotou,40.66,109.84;Yinchuan,38.49,106.23;Xining,36.62,101.78;Luoyang,34.62,112.45;Yichang,30.69,111.29;Xiangyang,32.01,112.12;Mianyang,31.47,104.68;Zunyi,27.73,106.93;Guilin,25.27,110.29;Liuzhou,24.33,109.42'
def distance(a,b):
 a=np.radians(a); b=np.radians(b); d=a[:,None,:]-b[None,:,:]; return 6371*2*np.arcsin(np.sqrt(np.clip(np.sin(d[:,:,0]/2)**2+np.cos(a[:,None,0])*np.cos(b[None,:,0])*np.sin(d[:,:,1]/2)**2,0,1)))
def generate(stores=10000,transport=1,capacity=1):
 rng=np.random.default_rng(42); cities=pd.DataFrame([x.split(',') for x in CITIES.split(';')],columns=['city','lat','lon']); cities[['lat','lon']]=cities[['lat','lon']].astype(float); f=cities.iloc[:5].copy(); i=cities.iloc[:20].copy(); w=rng.uniform(.4,1.5,60); w[:5]*=3; counts=np.floor(stores*w/w.sum()).astype(int); counts[:stores-counts.sum()]+=1; cities['restaurants']=counts; cities['demand']=counts*10000; f['capacity']=np.full(5,25e6); i['capacity']=rng.uniform(8e6,14e6,20)*capacity; i['setup']=rng.uniform(.3e6,.7e6,20); i['operating']=rng.uniform(.6e6,1.2e6,20); i['handling']=rng.uniform(.025,.045,20); a=distance(f[['lat','lon']].values,i[['lat','lon']].values); b=distance(i[['lat','lon']].values,cities[['lat','lon']].values); return dict(f=f,i=i,d=cities,a=a,b=b,ci=a*.00012*transport+i.handling.values,co=b*.00025*transport,fix=(i.setup+i.operating).values,fc=f.capacity.values,ic=i.capacity.values,q=cities.demand.values)
def solve(m,overrides={},baseline=False):
 F,I=m['ci'].shape; D=len(m['q']); N=I+F*I+I*D; c=np.r_[m['fix'],m['ci'].ravel(),m['co'].ravel()]; A=lil_matrix((F+2*I+D,N)); lo=np.full(A.shape[0],-np.inf); hi=np.zeros(A.shape[0]); x=lambda f,i:I+f*I+i; y=lambda i,d:I+F*I+i*D+d
 for f in range(F):
  for i in range(I): A[f,x(f,i)]=1
  hi[f]=m['fc'][f]
 for i in range(I):
  for f in range(F): A[F+i,x(f,i)]=1
  for d in range(D): A[F+i,y(i,d)]=-1; A[F+I+i,y(i,d)]=1
  lo[F+i]=0; A[F+I+i,i]=-m['ic'][i]
 for d in range(D):
  for i in range(I): A[F+2*I+d,y(i,d)]=1
  lo[F+2*I+d]=hi[F+2*I+d]=m['q'][d]
 lb=np.zeros(N); ub=np.full(N,np.inf); ub[:I]=1
 for i,v in overrides.items(): lb[i]=ub[i]=v
 if baseline:
  # nearest available center, with capacity-aware overflow; all nonclosed centers available
  available=[i for i in range(I) if overrides.get(i)!=0]; rem=m['ic'].copy(); flows=np.zeros((I,D))
  for d in range(D):
   q=m['q'][d]
   for i in sorted(available,key=lambda i:m['b'][i,d]):
    v=min(q,rem[i]); flows[i,d]=v; rem[i]-=v; q-=v
   if q>1e-5:return None
  lb[:I]=ub[:I]=[(flows[i].sum()>0 or overrides.get(i)==1) for i in range(I)]; lb[I+F*I:]=ub[I+F*I:]=flows.ravel()
 t=perf_counter(); r=milp(c,integrality=np.r_[np.ones(I),np.zeros(N-I)],bounds=Bounds(lb,ub),constraints=LinearConstraint(A.tocsr(),lo,hi),options={'time_limit':30,'mip_rel_gap':.005}); elapsed=perf_counter()-t
 if r.x is None:return None
 z=r.x[:I]; inbound=r.x[I:I+F*I].reshape(F,I); out=r.x[I+F*I:].reshape(I,D); return dict(z=z,inbound=inbound,out=out,cost=float(c@r.x),parts=[float(m['fix']@z),float((m['ci']*inbound).sum()),float((m['co']*out).sum())],long=float((out*(m['b']>300)).sum()/10000),casekm=float((inbound*m['a']).sum()+(out*m['b']).sum()),seconds=elapsed,status=r.message,gap=getattr(r,'mip_gap',None))
def check():
 m=dict(ci=np.array([[1,3,5],[5,3,1]]),co=np.tile([1,1,1,1,1],(3,1)),fix=np.array([10,100,10]),fc=np.array([30,30]),ic=np.array([30,60,30]),q=np.array([10]*5),a=np.zeros((2,3)),b=np.zeros((3,5))); return solve(m)
