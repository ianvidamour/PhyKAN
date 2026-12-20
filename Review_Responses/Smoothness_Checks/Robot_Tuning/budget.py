"""List dense six-axis PhyKAN layouts under a cap on active filter parameters."""
import argparse


def layouts(budget, filters=(6,), exact=False):
    """Yield (parameters, layer widths, filters per edge) for one or two hidden layers."""
    if budget < 1 or any(f < 1 for f in filters):
        raise ValueError('Budget and filter counts must be positive.')
    for f in filters:
        edges = budget // (3*f)
        for h in range(1, edges//9+1):
            cost = 3*f*9*h
            if not exact or cost == budget:
                yield cost, (6,h,3), f
        # For [6,a,b,3], the edge count is 6a + (a+3)b.
        for a in range(1, (edges-3)//7+1):
            limit = (edges-6*a)//(a+3)
            for b in range(limit if exact else 1, limit+1):
                cost = 3*f*(6*a+(a+3)*b)
                if not exact or cost == budget:
                    yield cost, (6,a,b,3), f


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('budget',type=int)
    parser.add_argument('--filters',type=int,nargs='+',default=[6])
    parser.add_argument('--exact',action='store_true')
    args = parser.parse_args()
    found = False
    for cost,shape,f in layouts(args.budget,args.filters,args.exact):
        found = True
        print(cost, list(shape), f, 'filters per edge')
    if not found:
        print('No matching layouts for the requested filter counts.')
