"""Paired retention tests after one unseen drift. No detector access during final scoring."""
from optics import *
import csv
def features(x):
    i,j=np.triu_indices(D,1)
    d=x[...,i]-x[...,j]
    return np.concatenate([np.ones(d.shape[:-1]+(1,)),np.cos(d),np.sin(d)],-1)
def optical(z):
    x=features(z['x'])
    y=z['y']
    def ridge(l):
        return np.linalg.solve(x[:256].T@x[:256]+l*np.diag([0]+[1]*(x.shape[1]-1)),x[:256].T@y[:256])
    coef=min([ridge(l) for l in (0.,.3,3.,30.)],key=lambda c:np.mean((x[256:]@c-y[256:])**2))
    val=np.mean((x[256:]@coef-y[256:])**2)/np.var(y[:256],ddof=1)
    return features(modes(latent()))@coef,val
def estimate(pred,meas,ids,beam):
    # Exchangeable synthetic phase offsets. Compute the best linear inverse under
    # the common assumed shift prior, with variance-stabilised photon noise.
    # Repeated linear estimates for the same mode are averaged.
    counts=np.bincount(ids,minlength=len(H))
    keep=counts>0
    obs=np.stack([meas[:,ids==i].mean(1) for i in np.flatnonzero(keep)],axis=1)
    design=(pred[:,:,0]-pred[:,:,1])[:,keep].astype(float)
    dx=design-design.mean(0)
    dv=latent()
    reg=np.diag(.5/(beam*counts[keep]))
    w=np.linalg.solve(dx.T@dx/len(dx)+reg,dx.T@dv/len(dx))
    return -(obs-design.mean(0))@w
def after(z,bank):
    i=z['i']
    r=np.random.default_rng([SEED,i,72])
    h=z['h']
    ids=np.concatenate([r.permutation(D-1) for _ in range(4)])[:24]
    x=modes(np.zeros((1,D)))[0,ids].reshape(-1,D)
    s=signal(h,x)
    # Same random uniforms across policies. Inverse CDF sampling for each exposure.
    uniform=r.random((len(h),max(BUDGET)))
    for beam in LIGHT:
        raw=photons(s,beam,uniform).reshape(len(h),-1,2)
        diff=raw[:,:,0]-raw[:,:,1]
        seq=csa(h,uniform,beam,16)[1]
        hseq=csa(h,uniform,beam,16,True)[1]
        for n in BUDGET:
            act={'old':np.zeros((len(h),D)),'sequential':seq[n],'group':hseq[n]}
            for name,model in bank.items():
                act[name]=estimate(model,diff[:,:n//2],ids[:n//2],beam)
            # Simple first-order correction for an equal-amplitude single focus.
            # For small phase d, sqrt(S+) - sqrt(S-) ~ -2 sin(2b) H.d / D.
            used=ids[:n//2]
            grad=np.stack([diff[:,:n//2][:,used==j].mean(1) if j in used else np.zeros(len(h))
                           for j in range(D-1)],axis=1)
            act['gradient']=grad@H/(2*np.sin(2*BETA))
            for name,a in act.items():
                val=signal(h,a[:,None,:])[:,0]
                assert np.isfinite(val).all() and (val<=1.000001).all()
                for j,t in enumerate(val):
                    yield dict(system=i,points=z['k'],event=j,beam=beam,exposures=n,controller=name,
                               initial=z['init'],signal=t,retention=t/z['init'])
def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    names=['Q0','Q1','Q2','SiLU','sigmoid']
    nets={n:dict(np.load(n+'.npz')) for n in names}
    rows=[];diag=[]
    for z in samples():
        i=z['i']
        bank={name:a['joint'][i] for name,a in nets.items()}
        bank['interference'],err=optical(z)
        # Only a diagnostic, on pre-drift synthetic probes unseen by the learner.
        truth=np.sqrt(signal(z['h0'],modes(latent()).reshape(-1,D))).reshape(-1,D-1,2)
        y=truth[:,:,0]-truth[:,:,1]
        for name,p in bank.items():
            test=p[:,:,0]-p[:,:,1]
            nmse=((test-y)**2).mean()/y.var()
            diag.append(dict(system=i,points=z['k'],model=name,val=err if name=='interference' else nets[name]['val'][i],
                             contrast_nmse=nmse))
        rows.extend(after(z,bank))
    write('results.csv',rows)
    write('diagnostics.csv',diag)
    print(len(rows),'paired scores')
