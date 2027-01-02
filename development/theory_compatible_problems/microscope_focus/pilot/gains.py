"""Leave one optical system out when selecting a scalar gain. Exposures stay fixed."""
from feedback import *
names=['Q0','Q1','Q2','SiLU','sigmoid']
gains=[.5,.75,1.,1.25,1.5,2.,3.,4.]
def tuned():
    nets={n:dict(np.load(n+'.npz')) for n in names}
    rows=[]
    for z in samples():
        bank={name:a['joint'][z['i']] for name,a in nets.items()}
        bank['interference'],_=optical(z)
        for g in gains:
            for r in feedback(z,bank,g,True):
                rows.append(dict(**r,gain=g))
    # Mean performance per system for each controller, gain and condition.
    arr={}
    for r in rows:
        key=(r['points'],r['beam'],r['exposures'],r['controller'])
        if key not in arr:arr[key]=np.zeros((NSYS,len(gains)))
        arr[key][r['system']%NSYS,gains.index(r['gain'])]+=r['retention']/REPEATS
    chosen={k:(v.sum(0)-v).argmax(1) for k,v in arr.items()}
    best=[r for r in rows if chosen[r['points'],r['beam'],r['exposures'],r['controller']][r['system']%NSYS]==gains.index(r['gain'])]
    with open('results.csv') as f:
        for r in csv.DictReader(f):
            if r['controller'] in ['old','sequential','group']:best.append(dict(**r,gain=1.))
    write('tuned.csv',best)
    write('gain_scan.csv',[dict(points=k[0],beam=k[1],exposures=k[2],method=k[3],system=j, gain=g,retention=a[j,l])
                            for k,a in arr.items() for j in range(NSYS) for l,g in enumerate(gains)])
if __name__=='__main__': tuned()
