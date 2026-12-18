"""Check designs, formulae, budget and independent pairing before interpretation."""
from itertools import product
import pandas as pd
import numpy as np
import torch
from experiment import design, target, network, OutputScale, STEPS, GRID, WIDTHS, MLPS
from analyse import read, PAIR

SCREENS = {
    'width': (5, WIDTHS+MLPS, GRID, [0.], [(1,0)]),
    'saturation': (5, ('12/10','10/20','2:5/10'), ('add','0.1:2'), [0.,.2],
                   [(1,0),(2,0),(4,0),(1,2),('learn',0)]),
    'confirm': (5, ('10/20','2:5/10')+MLPS, ('add','0.25:0','0.25:2'), [0.,.2], [(1,0)]),
    'extra_gain': (5, ('2:5/10',), ('0.25:0','0.25:2'), [0.,.2], [(4,0)]),
    'extra_learn': (5, ('12/10',), ('add',), [0.,.2], [('learn',0)]),
    'calibrate': (5, ('12/10',), ('add',), [0.,.2], [(1,0),(2,0),(4,0)]),
    'wide_scale': (5, ('2:5/10',), ('0.25:0','0.25:2'), [0.,.2], [(2,0)]),
    'dim2': (2, ('18/34','2:9/17','10/20','2:5/10'), ('add','0.25:0'), [0.], [(1,0)]),
    'dim8': (8, ('6/22','2:3/11','10/20','2:5/10'), ('add','0.25:0'), [0.], [(1,0)]),
    'double': (5, ('20/40','2:10/20','4:5/10','5:4/8'), ('add','0.25:0','0.25:2'), [0.], [(1,0)])
}


def formula_checks():
    torch.set_num_threads(1)
    for d in [2,5,8]:
        for s in [*range(300,308), *range(400,420)]:
            sets = design(s,'quadrant',256,d)
            for key, points in sets.items():
                assert len(points)==dict(train=256,validation=512,iid=1024,missing=1024)[key]
                both = (points[:,:2]>=.5).all(1)
                assert both.all() if key=='missing' else not both.any()
        x = sets['train']
        a = target(x,s,4,'add').double()
        for kind in GRID[1:]+('0.1:2',):
            rho, first = kind.split(':')
            if int(first)+1>=d:
                continue
            b = target(x,s,4,'1:'+first).double()
            mixture = np.sqrt(1-float(rho))*a + np.sqrt(float(rho))*b
            torch.testing.assert_close(mixture.float(),target(x,s,4,kind),rtol=0,atol=1e-6)
        base = network('10/20',311,d)
        for scale in (1,2,4):
            torch.testing.assert_close(OutputScale(base,scale)(x),base(x)[-1]*scale)
    print('Design and mixture checks passed')


def check(folder):
    dim, names, kinds, levels, variants = SCREENS[folder]
    seeds = range(400,420) if folder in ('confirm','calibrate','wide_scale','extra_gain','extra_learn') else range(300,308)
    df = read(folder)
    assert set(df.model)==set(names)
    assert set(zip(df.scale,df.cap))=={(str(s),cap) for s,cap in variants}
    assert len(df)==len(names)*len(variants)*len(seeds)*len(kinds)*len(levels)*len(STEPS)
    for (name,scale,cap), group in df.groupby(['model','scale','cap']):
        base = network(name,311,dim)
        count = sum(p.numel() for p in base.parameters())+int(scale=='learn')
        assert group.parameters.eq(count).all()
        expected = set(product(seeds,kinds,[0],levels,STEPS))
        assert set(group[PAIR+['steps']].itertuples(index=False,name=None))==expected
        if '/' in name:
            assert np.allclose(group.saturation,(group.gain+2*group.cutoff)/3,atol=1e-6)
            assert group.slope.between(0,1).all()
            if cap:
                assert group.saturation.eq(0).all()
    print(folder, len(df)//len(STEPS), 'fits verified')


if __name__ == '__main__':
    import sys
    formula_checks()
    for folder in sys.argv[1:] or SCREENS:
        check(folder)
