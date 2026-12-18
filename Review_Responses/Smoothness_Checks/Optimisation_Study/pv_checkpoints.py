"""Test checkpoint selection at the validation-selected PV width."""
from pv_width import GRID, select
from pv import HERE, PV_DIR, make_kan, score, pd, np, torch


if __name__=='__main__':
    torch.set_num_threads(1)
    trials, width, _ = select()
    power = np.load(PV_DIR/'power_data.npy')
    current = np.load(PV_DIR/'current_data.npy')
    rows = []
    for row in trials[(trials.width==width)&(trials.seed>=15)].itertuples():
        directory = GRID/'width_runs'/f'width_{width}'/'scaled_critic_action'/f'seed_{row.seed}'/'snapshots'
        actor = make_kan([width],6,row.actor_lr,row.critic_lr,PV_DIR)[0]
        records = []
        for episode in range(100,2001,100):
            path = directory/f'{episode:04d}.pt'
            actor.filter_params[:] = torch.load(path,map_location='cpu',weights_only=True)[0]
            val, boundary = score(actor,power,current,202705,256)
            records.append(dict(seed=row.seed,width=width,episode=episode,validation=val,
                                boundary=boundary))
        winner = max(records,key=lambda r:r['validation'])
        for record in records:
            record['chosen'] = record is winner
            if record is winner or record['episode']==2000:
                path = directory/f"{record['episode']:04d}.pt"
                actor.filter_params[:] = torch.load(path,map_location='cpu',weights_only=True)[0]
                record['test'],_ = score(actor,power,current,202706,1024)
        rows.extend(records)
        print(row.seed,winner,flush=True)
    pd.DataFrame(rows).to_csv(HERE/'pv_checkpoints.csv',index=False)
