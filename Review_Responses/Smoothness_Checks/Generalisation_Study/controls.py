"""Exploratory screens on the missing quadrant, distinct from primary confirmation."""
from study import PRIMARY, study, torch

LAYOUTS = ('14','8/30','10/20','12/10','2:4/15','2:5/10','10/10/10',
           '2,1:5/5/10','1,2:10/5/5','9/8/8/9')
MLPS = tuple(act+tail for act in PRIMARY[1:] for tail in ('','-11-11','-8-8-9'))


def screen(folder, names=PRIMARY, **kwargs):
    study(folder, seeds=range(200,208), inits=1, names=names, **kwargs)


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        screen('layouts', LAYOUTS+MLPS+('additive',))
        for folder, kind in [('mixed','0.25:0'),('product','1:0'),('other_pair','0.25:2'),
                             ('exponential','exp'),('coupled','coupled')]:
            screen(folder, PRIMARY+('additive',), kind=kind)
        screen('rough', alpha=2)
        screen('mild', levels=(.05,))
        screen('dense', size=1280)
        screen('decay', decay=1e-4)
        screen('late', late=True)
