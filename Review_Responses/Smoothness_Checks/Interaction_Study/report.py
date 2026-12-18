"""Plot validation-selected errors and report target-paired estimates."""
from matplotlib.figure import Figure
from analyse import HERE, read, summary, select, paired, pd, np


def comparisons():
    runs = select(read('confirm'))
    width = runs[runs.variant!='MLP']
    selected = width.loc[width.groupby(['seed','kind','init','noise']).validation.idxmin()]
    selected.to_csv(HERE/'width_choices.csv',index=False)
    calibrated = pd.concat([select(read('calibrate')), select(read('extra_learn'))],ignore_index=True)
    wide = pd.concat([runs[runs.kind!='add'], select(read('wide_scale')), select(read('extra_gain'))],ignore_index=True)
    pairs = [(runs, '10/20', '2:5/10'), (runs, 'MLP', '2:5/10'),
             (calibrated, '12/10','12/10 x2'),(calibrated,'12/10','12/10 x4'),
             (calibrated, '12/10 x2','12/10 x4'), (wide,'2:5/10','2:5/10 x2')]
    pairs += [(calibrated,'12/10','12/10 xlearn'),(calibrated,'12/10 x4','12/10 xlearn'),
              (wide,'2:5/10','2:5/10 x4'),(wide,'2:5/10 x2','2:5/10 x4')]
    combined = pd.concat([wide[wide.variant.str.startswith('2:')],calibrated])
    combined.groupby(['kind','noise','variant'])[['iid','missing','saturation','gain','cutoff','steps']].median().to_csv(HERE/'scale_summary.csv')
    results = pd.concat([paired(df, base, candidate, metric) for df,base,candidate in pairs
                         for metric in ['iid','missing']])
    assert results.targets.eq(20).all()
    results.to_csv(HERE/'paired.csv',index=False)
    print(results[results.metric=='missing'].round(3).to_string(index=False))


def plot_screen():
    table = summary('width').missing.unstack()
    fig = Figure(figsize=(11,4.6),layout='constrained')
    ax, bx = fig.subplots(1,2)
    colors = ['#9c3a18','#00796c','#5569ac','#b98826','#555555']
    for name, label, color in zip(['10/20','2:5/10','5:2/4','10:1/2','MLP'],
                                 ['1 node','2 nodes','5 nodes','10 nodes','Dense MLP'],colors):
        curve = table[name].droplevel('noise').loc[['add','0.01:0','0.05:0','0.1:0','0.25:0']]
        ax.plot(range(5), curve, marker='o',color=color, label=label,
                lw=2.8 if name=='2:5/10' else 1.5,ls='--' if name=='MLP' else '-')
    ax.set_xticks(range(5),['0','1','5','10','25'])
    ax.set_xlabel('Interaction share of full-domain variance (%)')
    ax.set_yscale('log')
    ax.set_ylabel('Median missing-quadrant MSE')
    ax.set_title('Interaction between coordinates 1 and 2')
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    data = summary('saturation').loc[('add',0.)]
    variants = ['12/10','12/10 cap','12/10 x2','12/10 x4','12/10 xlearn']
    for name,label,color,offset in zip(variants,['Original','Clip','Fixed ×2','Fixed ×4','Learned'],
                                       [colors[0],colors[4],colors[1],colors[2],colors[3]],
                                       [(-52,4),(8,-2),(9,2),(-23,10),(8,-4)]):
        x,y = data.loc[name,['saturation','missing']]
        bx.scatter(x*100,y*1000,s=62,color=color)
        bx.annotate(label,(x*100,y*1000),xytext=offset,textcoords='offset points',fontsize=9)
    bx.set_ylim(.27,2.4)
    bx.set_xlim(-4,68)
    bx.set_ylabel('Median missing-quadrant MSE (×10⁻³)')
    bx.set_xlabel('Median saturated output parameters (%)')
    bx.set_title('Additive target, 1 node and 12/10 filters')
    for axis in (ax,bx):
        axis.spines[['right','top']].set_visible(False)
        axis.grid(axis='y',alpha=.2)
    fig.suptitle('Exploratory study   ·   Eight clean 5D functions   ·   Validation-selected checkpoints')
    fig.savefig(HERE/'width_and_saturation.png',dpi=160)


def plot_confirm():
    ratios = pd.read_csv(HERE/'paired.csv')
    fig = Figure(figsize=(10,4.6),layout='constrained')
    axes = fig.subplots(1,2,sharey=True)
    for ax, baseline, title in zip(axes,['10/20','MLP'],['One-node PhyKAN / two-node PhyKAN',
                                                         'Dense MLP / two-node PhyKAN']):
        for level, color, offset in [(0.,'#006f62',.13),(.2,'#a1441b',-.13)]:
            subset = ratios[(ratios.baseline==baseline)&(ratios.noise==level)&(ratios.metric=='missing')]
            subset = subset.set_index('kind').loc[['0.25:2','0.25:0','add']]
            y = np.arange(3)+offset
            ax.hlines(y,subset.lo,subset.hi,color=color,lw=2)
            ax.scatter(subset.ratio,y,color=color,label='Clean' if level==0 else '20% noise')
        ax.axvline(1,color='#444444',ls='--',lw=1)
        ax.set_xscale('log')
        ax.set_title(title,fontsize=11)
        ax.set_ylim(-.8,2.5)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('MSE ratio   ·   Above 1 favours two nodes')
        ax.legend(frameon=False,ncol=2,loc='lower center',fontsize=9)
    axes[0].set_yticks(range(3),['25% on x₃, x₄','25% on x₁, x₂','Additive'])
    fig.suptitle('Missing-quadrant prediction   ·   20 new functions   ·   Paired ratios and 95% intervals')
    fig.savefig(HERE/'confirmation.png',dpi=160)


if __name__ == '__main__':
    for name in ['confirm','calibrate','wide_scale','dim2','dim8','double','extra_gain','extra_learn']:
        summary(name)
    comparisons()
    plot_screen()
    plot_confirm()
