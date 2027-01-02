import numpy as np,csv
from optics import LIGHT,BUDGET,NSYS,REPEATS
models=['old','sequential','group','gradient','interference','sigmoid','SiLU','Q0','Q1','Q2']
def stats(filename='results.csv'):
    labels=models if filename=="results.csv" else models+["DASH"]
    vals=np.full((2,2,len(labels),3,NSYS,REPEATS),np.nan)
    for r in csv.DictReader(open(filename)):
        idx=(int(r['points'])//2,LIGHT.index(int(r['beam'])),labels.index(r['controller']),BUDGET.index(int(r['exposures'])),int(r['system'])%NSYS,int(r['event']))
        assert np.isnan(vals[idx])
        vals[idx]=100*float(r['retention'])
    assert np.isfinite(vals).all()
    return vals.mean(-1)
def boot(a):
    return np.quantile(np.random.default_rng(1415).choice(a,size=(20000,len(a))).mean(1),[.025,.975])
def show(s):
    for k,pt in enumerate((1,3)):
        print('Fluorescent points',pt,'   dim [12 24 48]       bright [12 24 48]')
        for m,row in zip(models+["DASH"],s[k].mean(-1).transpose(1,0,2)):
            print('%15s'%m,' '.join('%5.1f'%v for v in row.ravel()))
    for k,pt in enumerate((1,3)):
        for b,beam in enumerate(LIGHT):
            for method in ['Q1','Q2']:
                for ref in ['interference','sequential','gradient','sigmoid']:
                    diff=s[k,b,models.index(method)]-s[k,b,models.index(ref)]
                    print(pt,beam,method,'minus',ref,', '.join('%+.2f [%+.2f, %+.2f] %d/12'%(v.mean(),*boot(v),sum(v>0)) for v in diff))
if __name__=='__main__':
    show(stats())
