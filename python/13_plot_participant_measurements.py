"""Generate 61 development-only figures from trial_features_train.csv, the MOD-09 split and TMTB_Data.xlsx."""
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

MEASURES = {
 'correct_products_collected_percent':'Shopping performance (%)',
 'self_reported_mental_demand':'Mental demand rating',
 'median_time_between_grabs_seconds':'Time between grabs (s)',
 'shopping_list_recheck_count':'Shopping list rechecks (count)',
 'shopping_list_recheck_total_seconds':'Time spent rechecking the list (s)',
 'median_product_search_duration_seconds':'Time to locate a product (s)',
 'median_non_task_focus_seconds':'Focus on other objects (s)',
 'median_head_rotation_during_search_degrees':'Head rotation (°)',
 'median_reach_start_to_grab_seconds':'Reach duration (s)',
 'median_hand_travel_to_straight_distance_ratio':'Reach path ratio'}
CONDITIONS=['Visual','Auditory','Cognitive']
AGES={'Young':'#0072B2','Old':'#CC5500'}

def load(features, split, workbook):
    if sha256(Path(split).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != "5b66b403520532922a211016deaab0d61933233ef8364505219c4c026ff6eaa6":
        raise ValueError("Use the original MOD-09 participant_holdout_split.csv")
    p=pd.read_csv(split).rename(columns={'participant_id':'Participant'})
    t=pd.read_excel(workbook,sheet_name='TMT_Plot',usecols=['Participant','Group','TMTB'])
    if len(p)!=32 or p.split.value_counts().to_dict()!={'train':26,'test':6}:
        raise ValueError('Expected the frozen 26/6 split')
    p=p.merge(t,on='Participant',validate='one_to_one')
    if len(p)!=32 or not p.Group.eq(p.participant_group).all():
        raise ValueError('Participant IDs or age groups disagree')
    p=p[p.split=='train']
    if p.Group.value_counts().to_dict()!={'Young':13,'Old':13}:
        raise ValueError('Expected 13 participants per age group')
    d=pd.read_csv(features).rename(columns={'participant_id':'Participant'})
    keys=['Participant','condition_name','difficulty_level']
    expected=pd.MultiIndex.from_product([p.Participant,CONDITIONS,range(4)])
    if len(d)!=312 or len(expected.difference(pd.MultiIndex.from_frame(d[keys]))):
        raise ValueError('Expected exactly one training session per participant, condition and level')
    d=d.merge(p,on='Participant',validate='many_to_one').sort_values(keys)
    if not np.isfinite(d[[*MEASURES,'TMTB']]).all().all() or (d.TMTB<=0).any():
        raise ValueError('Invalid measurements or TMT-B times')
    return d

def plot(d, out):
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#8693a0','axes.linewidth':.6})
    rng=np.random.default_rng(42)
    with PdfPages(out/'overview.pdf') as pdf:
        for i,(field,label) in enumerate(MEASURES.items(),1):
            lo,hi=d[field].min(),d[field].max()
            if i==1: lo,hi=0,100
            if i==2: lo,hi=0,10
            pad=max(hi-lo,.01)*.07
            for condition in CONDITIONS:
                g=d[d.condition_name==condition]
                for kind in ['age','tmtb']:
                    if kind=='age':
                        fig,ax=plt.subplots(figsize=(7,3.8))
                        fig.subplots_adjust(left=.15,right=.965,top=.81,bottom=.165)
                        fig.text(.15,.915,condition,weight='bold',size=13)
                        ax.grid(axis='y',color='#dfe6ed',linewidth=.65)
                        ax.set_axisbelow(True)
                        ax.set(ylabel=label,ylim=(lo-pad,hi+pad))
                        ax.yaxis.set_major_locator(MaxNLocator(6,integer=i in [1,2,4]))
                        for j,(group,color) in enumerate(AGES.items()):
                            for level in range(4):
                                y=g.loc[(g.Group==group)&(g.difficulty_level==level),field]
                                x=level+(j-.5)*.37
                                ax.boxplot(y,positions=[x],widths=.31,patch_artist=True,
                                    manage_ticks=False,showfliers=False,
                                    boxprops=dict(facecolor=color+'20',edgecolor=color),
                                    capprops=dict(color=color),whiskerprops=dict(color=color),
                                    medianprops=dict(color='#172232',linewidth=1.6))
                                ax.scatter(x+rng.permutation(np.linspace(-.124,.124,len(y))),y,
                                    s=17,color=color,alpha=.72,zorder=3,linewidths=0)
                        ax.set(xticks=range(4),xlim=(-.48,3.48),xlabel='Difficulty level')
                        ax.legend(handles=[Patch(color=c,label=a+' (n = 13)') for c,a in
                                  zip(AGES.values(),['Younger','Older'])],ncol=2,
                                  loc='lower right',bbox_to_anchor=(1,1.005),frameon=False)
                    else:
                        fig,axes=plt.subplots(2,2,sharex=True,sharey=True,figsize=(7.4,5.6))
                        fig.subplots_adjust(left=.135,right=.975,bottom=.14,top=.835,
                                            hspace=.36,wspace=.10)
                        fig.text(.075,.935,condition,weight='bold',size=14,va='center')
                        fig.text(.03,.49,label,rotation=90,ha='center',va='center',size=11)
                        fig.text(.55,.035,'TMT-B completion time (s)',ha='center',size=11)
                        for level,ax in enumerate(axes.flat):
                            ax.set_title(f'({chr(97+level)}) Level {level}',loc='left',
                                         size=11,weight='bold',pad=6)
                            ax.grid(axis='y',color='#dfe6ed',linewidth=.65)
                            ax.set_axisbelow(True)
                            for (group,color),marker,name in zip(AGES.items(),['o','^'],['Younger','Older']):
                                z=g[(g.difficulty_level==level)&(g.Group==group)]
                                ax.scatter(z.TMTB,z[field],s=32,c=color,marker=marker,
                                           alpha=.78,edgecolors='white',linewidths=.45,
                                           label=name+' (n = 13)')
                            ax.set(xlim=(0,d.TMTB.max()*1.05),ylim=(lo-pad,hi+pad))
                            ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
                            ax.yaxis.set_major_locator(MaxNLocator(5,integer=i in [1,2,4]))
                        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center right',
                                   bbox_to_anchor=(.98,.935),ncol=2,frameon=False,
                                   handletextpad=.25,columnspacing=1.1)
                    folder=out/condition/kind
                    folder.mkdir(parents=True,exist_ok=True)
                    fig.savefig(folder/f'{i:02}_{field}.pdf')
                    pdf.savefig(fig)
                    plt.close(fig)
        plot_tmt_age(d, out, pdf)

def plot_tmt_age(d, out, pdf):
    people=d.drop_duplicates('Participant')
    fig,ax=plt.subplots(figsize=(5.4,4.2))
    fig.subplots_adjust(left=.16,right=.96,top=.95,bottom=.13)
    ax.grid(axis='y',color='#dfe6ed',linewidth=.65)
    ax.set_axisbelow(True)
    for i,((group,color),marker) in enumerate(zip(AGES.items(),['o','^'])):
        y=np.sort(people.loc[people.Group==group,'TMTB'].to_numpy())
        if len(y)!=13:
            raise ValueError('Expected 13 unique participants per age group')
        ax.boxplot(y,positions=[i],widths=.46,patch_artist=True,manage_ticks=False,
                   showfliers=False,boxprops=dict(facecolor=color+'18',edgecolor=color),
                   capprops=dict(color=color),whiskerprops=dict(color=color),
                   medianprops=dict(color='#172232',linewidth=1.6))
        offsets=((np.arange(len(y))*5)%13-6)*.026
        ax.scatter(i+offsets,y,s=40,marker=marker,color=color,edgecolor='white',
                   linewidth=.6,zorder=3)
    ax.set(xlim=(-.5,1.5),ylim=(0,people.TMTB.max()*1.08),xticks=[0,1],
           xticklabels=['Younger (n = 13)','Older (n = 13)'],ylabel='TMT-B completion time (s)')
    fig.savefig(out/'tmt_b_by_age_group.pdf')
    pdf.savefig(fig)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['features','split','workbook','out']:
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    plot(load(args.features,args.split,args.workbook),args.out)
