"""Correct after each set of 12 probes. Same total number and dose as control.py.
Phase-only DASH follows algorithms 1 and 3 from https://doi.org/10.3389/fphy.2022.884053
with a 2x4 DFT and four phase steps per tested mode. Measured signal is in photon counts.
"""
from control import *
def dash(h,u,beam,gain=1.):
    f=.3
    p=4
    phi=np.exp(2j*PI*np.arange(p)/p)
    # Non-constant plane-wave modes in ascending spatial frequency.
    grid=np.indices((2,4)).reshape(2,-1)
    freq=np.array([(v,w) for v in [0,.5] for w in [0,.25,-.25,.5] if v or w])
    modes=np.exp(2j*PI*(freq[np.argsort((freq**2).sum(1),kind='stable')]@grid))
    assert np.allclose(modes@modes.conj().T,D*np.eye(7))
    c=np.ones((len(h),D),complex)
    out={}
    for j in range(12):
        m=modes[j%7]
        x=np.angle(np.sqrt(1-f)*c[:,None,:]+np.sqrt(f)*phi[None,:,None]*m)
        y=poisson.ppf(u[:,j*p:(j+1)*p],beam*signal(h,x))
        c+=gain*((np.sqrt(y)@phi)/p)[:,None]*m
        c/=np.sqrt(np.mean(abs(c)**2,axis=1,keepdims=True))
        if (j+1)*p in BUDGET: out[(j+1)*p]=np.angle(c)
    return out
def feedback(z,bank,gain=1.,dash_scale=False):
    r=np.random.default_rng([SEED,z['i'],72])
    h=z['h']
    ids=np.concatenate([r.permutation(D-1) for _ in range(4)])[:24]
    u=r.random((len(h),48))
    x=modes(np.zeros((1,D)))[0,ids].reshape(-1,D)
    for beam in LIGHT:
        dm=dash(h,u,beam,gain/np.sqrt(beam) if dash_scale else gain)
        a={key:np.zeros((len(h),D)) for key in [*bank,'gradient']}
        for start in range(0,48,12):
            n=start+12
            used=ids[start//2:n//2]
            for key,mask in a.items():
                probes=x[None,start:n]+mask[:,None,:]
                data=photons(signal(h,probes),beam,u[:,start:n]).reshape(len(h),-1,2)
                dy=data[:,:,0]-data[:,:,1]
                if key=='gradient':
                    m=np.stack([dy[:,used==j].mean(1) if j in used else np.zeros(len(h)) for j in range(D-1)],axis=1)
                    mask+=gain*m@H/(2*np.sin(2*BETA))
                else:
                    mask+=gain*estimate(bank[key],dy,used,beam)
            if n not in BUDGET:continue
            for key,mask in {**a,'DASH':dm[n]}.items():
                vals=signal(h,mask[:,None,:])[:,0]
                assert np.isfinite(vals).all() and np.max(vals)<1.000001
                for j,t in enumerate(vals):
                    yield dict(system=z['i'],points=z['k'],event=j,beam=beam,exposures=n,controller=key,
                               initial=z['init'],signal=t,retention=t/z['init'])
if __name__=='__main__':
    names=['Q0','Q1','Q2','SiLU','sigmoid']
    nets={n:dict(np.load(n+'.npz')) for n in names}
    rows=[]
    for z in samples():
        bank={name:a['joint'][z['i']] for name,a in nets.items()}
        bank['interference'],err=optical(z)
        rows.extend(feedback(z,bank))
    # Keep the same sequential, grouped three-step, and no action comparisons
    with open('results.csv') as file:
        for r in csv.DictReader(file):
            if r['controller'] in ['old','sequential','group']:rows.append(r)
    write('feedback.csv',rows)
    print(len(rows),'scores')
