"""Post-hoc structural and regularisation controls on the primary designs."""
from study import study, torch, PRIMARY

if __name__ == '__main__':
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        study('structured', names=('additive',))
        study('regularised', names=PRIMARY[1:], decay=1e-4)
