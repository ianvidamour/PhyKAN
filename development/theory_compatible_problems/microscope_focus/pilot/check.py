"""Numerical checks and statistics for the last comparison."""
import report
from control import *
s=report.stats('tuned.csv')
fb=report.stats('feedback.csv')
one=report.stats()
assert np.allclose(fb[:,:,:-1,0],one[:,:,:,0])
for z in samples():
    h=z['h']
    assert np.allclose(h@h.swapaxes(-1,-2).conj(),np.eye(z['k']))
    x=z['x']
    assert np.allclose(signal(z['h0'],x),signal(z['h0'],x+1.7))
    if z['k']==1:
        f=features(x)
        y=np.sqrt(signal(z['h0'],x))
        assert np.max(abs(f@np.linalg.lstsq(f,y,rcond=None)[0]-y))<1e-10
        # In the bright limit, one noiseless segment sweep can never reduce the single focus.
        before=signal(h,np.zeros((len(h),1,D)))[:,0]
        _,corr=csa(h,np.full((len(h),48),.5),1e5,16)
        assert np.all(signal(h,corr[24][:,None,:])[:,0]>=before-1.e-8)
print('Unique complete scores, identical initial 12 probes for fixed vs iterative learned update, orthonormal fields, global phase symmetry, single-focus harmonic reconstruction and high-count phase stepping passed.')
names=report.models+['DASH']
r=list(csv.DictReader(open('diagnostics.csv')))
for k in [1,3]:
    for m in ['Q0','Q1','Q2','SiLU','sigmoid','interference']:
        print(k,m,'median predicted contrast NMSE %.3f'%np.median([float(t['contrast_nmse']) for t in r if t['model']==m and int(t['points'])==k]))
for beam in LIGHT:
    for j,n in enumerate(BUDGET):
        for ref in ['gradient','interference','sequential','DASH','SiLU']:
            a=s[1,LIGHT.index(beam),:,j]
            d=a[names.index('Q2')]-a[names.index(ref)]
            print('3 spots',beam,n,'Q2 -',ref,'%.2f [%.2f,%.2f], %d wins'%(d.mean(),*report.boot(d),sum(d>0)))
