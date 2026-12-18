"""Replay the completed six-filter PV grid and evaluate held-back actor seeds."""
import json
from pv import HERE, PV_DIR, make_kan, score, pd, np, torch

GRID = PV_DIR/'PV_Local_LR_Heatmap'


def select():
    rates = pd.read_csv(GRID/'heatmap_endpoints.csv')
    assert len(rates)==27 and rates.episodes.eq(2000).all()
    groups = rates.groupby(['actor_lr','critic_lr'])
    assert all(sorted(group.seed)==[0,1,2] for _,group in groups)
    pair = groups.common_power.mean().idxmax()
    trials = pd.read_csv(GRID/'width_endpoints.csv')
    assert len(trials)==120 and trials.episodes.eq(2000).all()
    assert trials.actor_lr.eq(pair[0]).all() and trials.critic_lr.eq(pair[1]).all()
    assert all(sorted(group.seed)==list(range(10,20)) for _,group in trials.groupby('width'))
    means = trials[trials.seed<15].groupby('width').common_power.mean()
    return trials, means.idxmax(), means[means>=means.max()-.01].index.min()


if __name__ == '__main__':
    torch.set_num_threads(1)
    trials, best, compact = select()
    print('Selected', best, compact,flush=True)
    power = np.load(PV_DIR/'power_data.npy')
    current = np.load(PV_DIR/'current_data.npy')
    rows = []
    for row in trials[trials.seed>=15].itertuples():
        directory = GRID/'width_runs'/f'width_{row.width}'/'scaled_critic_action'/f'seed_{row.seed}'
        meta = json.loads((directory/'result.json').read_text())
        assert meta['critic_action_scale']==10 and meta['filters']==6
        for key in ('width','seed','actor_lr','critic_lr','episodes'):
            assert meta[key]==getattr(row,key)
        actor = make_kan([row.width],6,row.actor_lr,row.critic_lr,PV_DIR)[0]
        actor.filter_params[:] = torch.load(directory/'snapshots/2000.pt',map_location='cpu',
                                           weights_only=True)[0]
        original,_ = score(actor,power,current,41000,256)
        np.testing.assert_allclose(original,row.common_power,atol=1e-7)
        fresh,boundary = score(actor,power,current,202704,512)
        rows.append(dict(width=row.width,seed=row.seed,actor_lr=row.actor_lr,critic_lr=row.critic_lr,
                         selected=row.width==best,compact=row.width==compact,
                         power=fresh,boundary=boundary))
    pd.DataFrame(rows).to_csv(HERE/'pv_width.csv',index=False)
