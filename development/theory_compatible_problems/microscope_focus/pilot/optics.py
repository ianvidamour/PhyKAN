"""Numerical screen for maintaining a focus. One aggregate two-photon signal only."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.linalg import hadamard
from pathlib import Path
from scipy.stats import poisson
D=8
NSYS=12
REPEATS=32
SEED=310726
CAL=300
LIGHT=(30,300)
BUDGET=(12,24,48)
SD=.85
BETA=.70
H=hadamard(D)[1:].astype(float)
PI=np.pi
def wrap(x):return (x+PI)%(2*PI)-PI
def scale(x):return .5+wrap(x)/(2*PI)
def signal(h,x):
    # Last axes of h are [fluorescent point, SLM segment], those of x are [probe,segment].
    return (np.abs((np.exp(1j*x)/np.sqrt(D)) @ h.swapaxes(-1,-2))**4).sum(-1)
def photons(s,beam,u):
    return np.sqrt((poisson.ppf(u,beam*np.maximum(0,s))+.375)/beam)
def fields(r,k,n):
    z=r.normal(size=(n,k,D))+1j*r.normal(size=(n,k,D))
    # k orthogonal rows can be embedded in a lossless transmission matrix.
    q=np.linalg.qr(z.swapaxes(-1,-2))[0]
    return q.swapaxes(-1,-2)
def csa(h,u,beam,cycles,group=False):
    # Sequential three-step interferometry. Carry an updated phase mask between steps.
    b=len(h)
    x=np.zeros((b,D))
    out={}
    a=np.arange(3)*2*PI/3
    modes=(H+1)/2 if group else np.eye(D)
    for j in range(cycles):
        m=modes[j%len(modes)]
        probes=x[:,None,:]+a[None,:,None]*m
        counts=photons(signal(h,probes),beam,u[:,3*j:3*j+3])
        delta=np.angle(counts@np.exp(1j*a))
        x+=delta[:,None]*m
        if 3*(j+1) in BUDGET: out[3*(j+1)]=x.copy()
    return x,out
def system(i):
    k=1 if i<NSYS else 3
    r=np.random.default_rng([SEED,i,11])
    h=fields(r,k,1)
    old,_=csa(h,r.random((1,48)),CAL,16)
    h0=h[0]*np.exp(1j*old)
    init=signal(h0,np.zeros((1,D)))[0]
    # Fixed pre-drift measurements at aggregate phase settings with local and wider coverage.
    # The reference is the inherited mask. No access to h0 when learning.
    x=wrap(r.normal(size=(320,D))*r.choice([.55,1.05,1.65],size=(320,1)))
    y=photons(signal(h0,x),CAL,r.random(len(x)))
    shift=r.normal(0,SD,(REPEATS,D))
    hh=h0[None]*np.exp(1j*shift[:,None,:])
    if k==3:
        # Mild additional mixing of paths, independent of the shared phase drift.
        alt=fields(r,D,REPEATS)
        # QR can add arbitrary column signs. Remove the artificial signs.
        q,b=np.linalg.qr(np.eye(D)[None]+.22*alt)
        ph=np.diagonal(b,axis1=-2,axis2=-1)
        hh=(h0[None]*np.exp(1j*shift[:,None,:]))@(q*(ph/abs(ph))[:,None,:])
    return dict(i=i,k=k,h0=h0,init=init,h=hh,x=x,y=y)
def latent(n=1024):
    r=np.random.default_rng([SEED,78])
    v=r.normal(0,SD,(n//2,D))
    v-=v.mean(1,keepdims=True)
    return np.r_[v,-v]
def modes(v):
    return wrap(v[:,None,None,:]+BETA*H[None,:,None,:]*np.array([1.,-1.])[None,None,:,None])
def samples():
    return [system(i) for i in range(2*NSYS)]
if __name__=='__main__':
    for s in samples():
        old=s['init']
        print(s['i'],old,signal(s['h'],np.zeros((REPEATS,1,D))).mean())
