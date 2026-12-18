"""Small capacity and dimension screens. Parameter counts are saved per model."""
from controls import screen
from study import torch, PRIMARY


def models(filters, width):
    return (filters, *(f'{name}-{width}' for name in PRIMARY[1:]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        screen('diagnostics', ('8/30','10/20','12/10','10/10/10'), diagnose=True)
        for budget, filters in [(105,'5/10'), (378,'18/36'), (840,'40/80')]:
            screen(f'budget{budget}', models(filters, budget//7))
        # Hold out a middle gap for all dimensions, including 1D.
        for dim, filters in [(1,'23/47'), (2,'17/36'), (3,'14/28'), (5,'10/20'), (8,'7/14')]:
            screen(f'dim{dim}', models(filters, round(210/(dim+2))), split='gap', dim=dim)
