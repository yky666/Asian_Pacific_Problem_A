import csv
from pathlib import Path
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
r=root/'runs/a5_adaptive_c_v1'
with (r/'scenario_results.csv').open(newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3.25),layout='constrained')
for plan,label,color in [('fixed','Fixed 134','#a24e37'),('adaptive','Capacity-based split','#197152'),('fallback','A/B 250 each','#415675')]:
    for loss,ls in [('0','-'),('5','--')]:
        sub=[x for x in rows if x['plan']==plan and x['late_loss']==loss and x['x474']=='closed']
        caps=sorted({int(x['verified_C_cap']) for x in sub})
        vals=[max(float(x['gap']) for x in sub if int(x['verified_C_cap'])==q and x['AB_state']!='AB_ready') for q in caps]
        if plan!='fallback' or loss=='0': ax.plot(caps,vals,ls,color=color,label=label if loss=='0' else None)
        ready=[float(next(x['gap'] for x in sub if int(x['verified_C_cap'])==q and x['AB_state']=='AB_ready' and x['scenario']=='broad')) for q in caps]
        if plan!='fallback' or loss=='0': bx.plot(caps,ready,ls,color=color)
for p,title in [(ax,'A | Worst gap after A or B loss'),(bx,'B | Broad flood, both A and B usable')]:
    p.axvline(67,color='#777',ls=':',lw=1)
    p.set(xlabel='Verified C receipt limit (rations)',title=title)
    p.grid(axis='y',alpha=.25)
ax.set_ylabel('Unmet ration equivalents')
ax.legend(frameon=False,fontsize=8,title='Dashed: 5 trapped at C',title_fontsize=8)
fig.savefig(root/'paper/figures/a5_adaptive_c.png',dpi=240)
