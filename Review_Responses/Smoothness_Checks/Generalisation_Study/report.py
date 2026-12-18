"""Generate tables from validation-selected configurations. No test-based selection."""
from matplotlib.figure import Figure
from analyse import HERE, KEY, load, choose, compare, pd, np
from study import PRIMARY


def controls():
    main = load('primary')
    additive = load('structured')
    reg = load('regularised')
    assert set(reg.model)==set(PRIMARY[1:]) and len(reg)==2160
    reg['model'] += ' + L2'
    kan = main[main.family=='KAN']
    panels = []
    for label, group in [('standard', main), ('additive', pd.concat([kan, additive])),
                         ('tuned', pd.concat([main, reg]))]:
        chosen = choose(group.reset_index(drop=True))
        assert len(chosen)==240
        for region in ['iid','missing']:
            panels.append(compare(chosen, region).assign(control=label))
        print(label, chosen.groupby(['noise','model']).size().to_dict())
    scores = pd.concat(panels)
    print(scores.round(5).to_string(index=False))
    scores.to_csv(HERE/'controls_summary.csv',index=False)
    fixed = pd.concat([main, additive, reg])
    fixed[fixed.steps==8000].groupby(['noise','model'])[
        ['label','train','iid','missing','projection']].median().to_csv(HERE/'endpoint.csv')


def screens():
    rows = []
    for folder in ('layouts','mixed','other_pair','product','exponential','coupled','rough',
                   'dense','mild','decay','late','budget105','budget378','budget840',
                   'dim1','dim2','dim3','dim5','dim8'):
        df = load(folder)
        region = 'gap' if folder.startswith('dim') else 'missing'
        each = choose(df,'model')
        assert len(each)==(8 if folder=='mild' else 16)*df.model.nunique()
        if folder=='layouts':
            assert df.model.nunique()==20
            each.groupby(['noise','model'])[['parameters','iid','missing']].median().to_csv(HERE/'layouts_summary.csv')
            subsets = {'all depths':df[df.model!='additive'], 'standard':df[df.model.isin(PRIMARY)]}
        else:
            subsets = {'standard':df[df.model!='additive']}
        if 'additive' in df.model.values:
            subsets['additive'] = df[df.model.isin(['10/20','additive'])]
        for title, group in subsets.items():
            chosen = choose(group)
            assert len(chosen)==(16 if folder=='mild' else 32)
            for n, g in chosen.groupby('noise'):
                p = g.pivot(index='seed', columns='family',values=region)
                assert p.shape==(8,2) and p.notna().all().all()
                ratios = p.MLP/p.KAN
                rows.append(dict(screen=folder,control=title,noise=n,region=region,
                                 kan=p.KAN.median(),mlp=p.MLP.median(),
                                 ratio=np.exp(np.log(ratios).mean()),wins=(ratios>1).sum()))
    scores=pd.DataFrame(rows)
    scores.to_csv(HERE/'screen_summary.csv',index=False)
    print(scores.round(5).to_string(index=False))
    diag = load('diagnostics')
    diag.groupby(['model','noise','steps'])[diag.filter(regex='^(saturated|gain_grad|cutoff_grad|similar_filters|hidden_extreme)').columns].median().to_csv(HERE/'diagnostics_summary.csv')


def figure():
    fig=Figure(figsize=(11,5.3),layout='constrained')
    ax, bx=fig.subplots(1,2,width_ratios=[1.25,1])
    groups = [('primary','iid'),('primary','missing'),('gap','gap'),('edge','left'),('edge','right')]
    labels = ['In support','Unseen combination','Interior gap','Left boundary','Right boundary']
    colors = ['#116e65','#b14516']
    for noise, color, offset, label in zip([0,.2],colors,[.13,-.13],['Clean labels','20% noise']):
        for i,(folder,region) in enumerate(groups):
            df = pd.read_csv(HERE/(folder+'_summary.csv'))
            row = df[(df.region==region)&(df.noise==noise)].iloc[0]
            ax.plot([row.lower,row.upper],[4-i+offset]*2,color=color,lw=2)
            ax.scatter(row.ratio,4-i+offset,color=color,label=label if not i else None)
    ax.set_yticks(range(5),labels[::-1])
    ax.set_xscale('log')
    ax.axvline(1,color='.45',ls='--')
    ax.set_xticks([1,2,4,8,16,32], [1,2,4,8,16,32])
    ax.set_xlabel('MLP MSE / PhyKAN MSE   ·   Higher favours PhyKAN')
    ax.set_title('Fully connected MLP comparison')
    ax.legend(frameon=False, loc='lower right')
    ax.set_ylim(-1.3,4.6)
    df=pd.read_csv(HERE/'controls_summary.csv')
    for i,(name,color) in enumerate(zip(['standard','tuned','additive'],['#596896','#a45523','#116e65'])):
        vals=df[(df.control==name)&(df.region=='missing')].sort_values('noise')
        bx.bar(np.arange(2)+.24*(i-1),vals.mlp_median,width=.22,color=color,
               label=['Dense MLP','Dense MLP with decay option','Additive MLP'][i])
    bx.scatter([0,1],vals.kan_median,marker='_',s=450,color='black',linewidth=3,label='PhyKAN 10/20',zorder=4)
    bx.set_xticks([0,1],['Clean labels','20% noise'])
    bx.set_yscale('log')
    bx.set_ylim(.00025,1.5)
    bx.set_ylabel('Median missing-quadrant MSE')
    bx.set_title('Effect of enforcing additivity')
    bx.legend(frameon=False,fontsize=8,loc='upper left')
    for a in [ax,bx]:
        a.spines[['right','top']].set_visible(False)
    fig.suptitle('Smooth 5D Fourier functions   ·   210 parameters   ·   20 targets × 3 initialisations',fontsize=14)
    fig.savefig(HERE/'generalisation.png',dpi=160)


if __name__ == '__main__':
    controls()
    figure()
    screens()
