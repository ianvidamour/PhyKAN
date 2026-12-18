"""Fused batched magnitude of the robot RC filters, including the stability derivative."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bank(X, P, DY, VX, VP, Y, DX, DP,
          I: tl.constexpr, O: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          MODE: tl.constexpr, B: tl.constexpr, F: tl.constexpr):
    # One input-output edge, B examples and K filters. X and cutoffs are in Hz.
    edge = tl.program_id(0)
    block = tl.program_id(1)
    n = block*B + tl.arange(0,B)
    k = tl.arange(0,F)
    xi = (edge//O)*N + n
    yi = ((edge//(I*O))*O + edge%O)*N + n
    pi = (edge*K+k)*3
    filt = k<K
    x = tl.load(X+xi, n<N, 1.)[:,None]
    g = tl.load(P+pi, filt, 0.)[None,:]
    l = tl.load(P+pi+1, filt, 1.)[None,:]
    h = tl.load(P+pi+2, filt, 1.)[None,:]
    a = (x/l)*(x/l)
    b = (h/x)*(h/x)
    m = 1./tl.sqrt(1.+a)/tl.sqrt(1.+b)
    if MODE == 0:
        tl.store(Y+edge*N+n, tl.sum(g*m,1), n<N)
    else:
        # A,Bh,C are logarithmic derivatives of m wrt low, high and input frequency.
        A = a/(1.+a)
        Bh = -b/(1.+b)
        C = -A-Bh
        dy = tl.load(DY+yi,n<N,0.)[:,None]
        if MODE == 1:
            dg = dy*m
            dl = dg*g*A/l
            dh = dg*g*Bh/h
            dx = dg*g*C/x
        else:
            # Directional derivative of the VJP. This retains the Hessian term
            # when differentiating the L1 norm of the parameter gradients.
            vx = tl.load(VX+xi,n<N,0.)[:,None]/x
            vg = tl.load(VP+pi,filt,0.)[None,:]
            vl = tl.load(VP+pi+1,filt,0.)[None,:]/l
            vh = tl.load(VP+pi+2,filt,0.)[None,:]/h
            dlog = A*vl+Bh*vh+C*vx
            da = 2.*A*(1.-A)*(vx-vl)
            db = 2.*Bh*(1.+Bh)*(vh-vx)
            dv = vg+g*dlog
            tl.store(Y+edge*N+n,tl.sum(m*dv,1),n<N)
            dg = dy*m*dlog
            dl = dy*m*(dv*A+g*(da-A*vl))/l
            dh = dy*m*(dv*Bh+g*(db-Bh*vh))/h
            dx = dy*m*(dv*C+g*(-da-db-C*vx))/x
        tl.store(DX+edge*N+n,tl.sum(dx,1),n<N)
        out = ((edge*tl.cdiv(N,B)+block)*K+k)*3
        tl.store(DP+out,tl.sum(dg,0),filt)
        tl.store(DP+out+1,tl.sum(dl,0),filt)
        tl.store(DP+out+2,tl.sum(dh,0),filt)


def compute(x, p, dy=None, vx=None, vp=None):
    runs, inputs, outputs, k, _ = p.shape
    n = x.shape[-1]
    mode = 0 if dy is None else 1 if vx is None else 2
    block = 128
    blocks = triton.cdiv(n,block)
    shape = (runs,inputs,outputs,n)
    y = x.new_empty(shape) if mode!=1 else None
    dx = x.new_empty(shape) if mode else None
    dp = x.new_empty((runs,inputs,outputs,blocks,k,3)) if mode else None
    args = [v.contiguous() if v is not None else None for v in (x,p,dy,vx,vp)]
    _bank[(runs*inputs*outputs,blocks)](*args,y,dx,dp,inputs,outputs,n,k,mode,
                                       block,triton.next_power_of_2(k))
    if mode==0:
        return y.sum(1)
    grads = (dx.sum(2),dp.sum(3))
    return grads if mode==1 else (*grads,y.sum(1))


class Derivative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, dy):
        ctx.save_for_backward(x,p,dy)
        return compute(x,p,dy)

    @staticmethod
    def backward(ctx, vx, vp):
        return compute(*ctx.saved_tensors,vx,vp)


class Bank(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p):
        ctx.save_for_backward(x,p)
        return compute(x,p)

    @staticmethod
    def backward(ctx,dy):
        return Derivative.apply(*ctx.saved_tensors,dy)
