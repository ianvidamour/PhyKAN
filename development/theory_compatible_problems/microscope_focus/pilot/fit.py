"""Use the actual PhyKAN predictors, read-only. Save the simulated paired responses of each fitted model."""
import optics as o
from optics import np,D,Path
import sys,time,torch
from torch.func import vmap
repo=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(repo),str(repo/'fourier')]
from smoothness.networks import Network
torch.set_num_threads(1)
def q(nodes,filters):
    return Network('phykan',D,nodes,filters,filter='q',normalisation='fixed' if nodes else 'none',output_gain=30,output_bias=True)
nets={'Q2':q((2,),(3,3)),'Q1':q((1,),(6,6)),'Q0':q((),(7,)),
      'SiLU':Network('dense',D,(16,),unit='silu',output_bias=True),
      'sigmoid':Network('dense',D,(16,),unit='sigmoid',output_bias=True)}
def fit(name,zs,steps=1600):
    net=nets[name]
    pred=vmap(net.predict)
    x=torch.tensor(o.scale(np.stack([s['x'] for s in zs])),dtype=torch.float32)
    y=torch.tensor(np.stack([s['y'] for s in zs]),dtype=torch.float32)
    mu,sd=y[:,:256].mean(1,keepdims=True),y[:,:256].std(1,keepdims=True)
    y=(y-mu)/sd
    rates=[.003,.01,.03] if name.startswith('Q') else [.01,.03,.1]
    n=len(zs)
    w=torch.stack([net.start(o.SEED+10*s['i']+i) for s in zs for i in range(2)])
    w=w.view(n,2,-1).repeat(1,3,1).reshape(6*n,-1).requires_grad_(True)
    lr=torch.tensor(np.repeat(rates,2),dtype=w.dtype).repeat(n)[:,None]
    x0=x[:,:256]; xx=x0.repeat_interleave(6,0)
    yy=y[:,:256].repeat_interleave(6,0)
    u=x[:,256:].repeat_interleave(6,0)
    v=y[:,256:].repeat_interleave(6,0)
    m=torch.zeros_like(w); a=torch.zeros_like(w)
    best=w.detach().clone(); val=torch.full((6*n,),float('inf'))
    prng=torch.Generator().manual_seed(900+zs[0]['i'])
    for st in range(1,steps+1):
        if (st-1)%4==0:idx=torch.randperm(256,generator=prng).view(4,64)
        ids=idx[(st-1)%4]
        loss=(pred(w,xx[:,ids])-yy[:,ids]).square().mean(1)
        grad,=torch.autograd.grad(loss.sum(),w)
        with torch.no_grad():
            m.lerp_(grad,.1);a.lerp_(grad.square(),.001)
            w.sub_(lr*m/((1-.9**st)*((a/(1-.999**st)).sqrt()+1e-8)))
            if st%80==0:
                er=(pred(w,u,xx)-v).square().mean(1)
                ok=er<val
                val[ok]=er[ok];best[ok]=w[ok]
    with torch.no_grad():
        ids=torch.arange(n)*6+val.view(n,6).argmin(1)
        w=best[ids]
        def evaluate(xinput):
            grid=torch.tensor(o.scale(xinput.reshape(-1,D)),dtype=w.dtype)
            yp=torch.cat([pred(w,chunk.repeat(n,1,1),x0) for chunk in grid.split(1024)],dim=1)
            return (yp*sd+mu).numpy().reshape(n,*xinput.shape[:-1])
        joint=evaluate(o.modes(o.latent()))
        assert np.isfinite(joint).all()
        return dict(w=w.numpy(),val=val[ids].numpy(),rate=lr[ids].numpy(),joint=joint)
if __name__=='__main__':
    zs=o.samples()
    for name in sys.argv[1:] or nets:
        t=time.time()
        fits=[]
        for i in range(0,len(zs),4):
            fits.append(fit(name,zs[i:i+4]))
            print(name,i+4,round(time.time()-t,2),'s',flush=True)
        f={k:np.concatenate([z[k] for z in fits]) for k in fits[0]}
        print(name,nets[name].parameters,'median validation error',np.median(f['val']),flush=True)
        np.savez(name+'.npz',**f)
