"""Render supplementary sensitivity figures from the archived A2, Q4 and A5 comparisons."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from audit_q4_handoff import CASES, TEAM, replay_scenarios
from plot_submission_decisions import paired_error_arrays
from plot_sensitivity_comparison import BLUE, INK, MUTE, ORANGE, PURPLE, TEAL, WIDTH, records, save, style


def paired_boxplots():
    control, pretrained = paired_error_arrays()
    delta = pretrained - control
    assert (sum(delta < -1e-12), sum(delta > 1e-12)) == (90, 74)
    np.testing.assert_allclose([control.mean(), pretrained.mean()], [.0729, .0623], atol=.00005)
    fig = plt.figure(figsize=(WIDTH, 2.17), facecolor="white")
    absolute = fig.add_axes([.218, .28, .31, .51])
    change = fig.add_axes([.623, .28, .347, .51])
    fig.text(.013, .933, "A   Absolute area errors", weight="bold", fontsize=9.8)
    fig.text(.621, .933, "B   Change on the same tile", weight="bold", fontsize=9.8)
    kwargs = dict(orientation="horizontal", patch_artist=True, widths=.46,
                  medianprops={"color":INK,"linewidth":1.2},
                  flierprops={"marker":"o","markersize":2.3,"markeredgecolor":"#71858e","alpha":.74})
    boxes = absolute.boxplot([control, pretrained], tick_labels=["Attachment only","Pretrained"], **kwargs)
    for patch, color in zip(boxes["boxes"], ("#deebf4","#c3e3dc"), strict=True):
        patch.set(facecolor=color,edgecolor=MUTE)
    absolute.invert_yaxis()
    absolute.set_xlabel("km² per tile")
    box = change.boxplot(delta, showfliers=True, **kwargs)["boxes"][0]
    box.set(facecolor="#c3e3dc",edgecolor=TEAL)
    change.set(yticks=[],xlabel="Pretrained minus attachment-only (km²)")
    change.axvline(0,linestyle="--",color=MUTE,lw=.8)
    change.scatter(delta.mean(),1,marker="D",s=16,color=ORANGE,zorder=4)
    change.tick_params(labelsize=8)
    for ax in (absolute, change):
        style(ax,"x")
    fig.text(.013,.046,"164 paired tiles  ·  90 lower errors, 74 higher  ·  Diamond marks mean change",
             fontsize=8,color=MUTE)
    save(fig,"sensitivity_paired_boxes.pdf")
    print("Paired change median, quartiles and mean:", np.median(delta), np.quantile(delta,[.25,.75]), delta.mean())


def replay_q4():
    """Replay the team scripts unchanged apart from archived input paths and output capture."""
    anchor = 'OUT=r"E:\APMCM\q4run"'
    source = (TEAM/"model13.py").read_text(encoding="utf8")
    assert source.count(anchor) == 1
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        for name in ("q4_model_withE6.csv","e6_scenarios.csv"):
            (tmp/name).write_bytes((TEAM/name).read_bytes())
        capture = '''
with open(os.path.join(OUT, "draws.json"), "w", encoding="utf-8") as stream:
    json.dump({"rho": [float(x) for x in dr], "top": [int(x) for x in do]}, stream)
'''
        script = tmp/"model13.py"
        script.write_text(source.replace(anchor,"OUT="+repr(folder))+capture, encoding="utf8")
        subprocess.run([sys.executable,str(script)],check=True,capture_output=True)
        draws = json.loads((tmp/"draws.json").read_bytes())
        replay_scenarios(tmp)
        scores = json.loads((tmp/"scenario_scores.json").read_bytes())
    archived = json.loads((TEAM/"model13_stats.json").read_bytes())
    audit = json.loads((TEAM/"handoff_audit.json").read_bytes())
    assert len(draws["rho"]) == len(draws["top"]) == 50
    np.testing.assert_allclose([min(draws["rho"]),np.median(draws["rho"])],
                               [archived["dir_min"],archived["dir_med"]],atol=1e-10,rtol=0)
    assert min(draws["top"]) == audit["weight_draws"]["dir_top_min"]
    top = {case: sorted(scores[case],key=scores[case].get,reverse=True)[:10] for case in CASES}
    assert [len(set(top["central"]).intersection(top[case])) for case in CASES] == [8,10,7]
    return draws, top


def monte_carlo(draws):
    rho = np.sort(draws["rho"])
    counts = np.bincount(draws["top"], minlength=11)
    fig = plt.figure(figsize=(WIDTH, 2.24), facecolor="white")
    ecdf = fig.add_axes([.104,.25,.398,.55])
    retained = fig.add_axes([.620,.25,.352,.55])
    fig.text(.013,.940,"A   Rank correlation across draws",weight="bold",fontsize=9.8)
    fig.text(.603,.940,"B   Central top ten retained",weight="bold",fontsize=9.8)
    ecdf.step(np.r_[rho[0],rho],np.arange(len(rho)+1)/len(rho),where="post",color=TEAL,lw=1.7)
    ecdf.axvline(np.median(rho),ls="--",color=PURPLE,lw=1)
    ecdf.set(xlim=(.886,1.006),ylim=(0,1.04),xlabel="Spearman correlation",
             ylabel="Cumulative share",xticks=[.90,.95,1],yticks=[0,.5,1])
    style(ecdf,"y")
    for label, n in enumerate(counts):
        if n:
            retained.bar(label,n,width=.57,color=TEAL)
            retained.text(label,n+.8,str(n),ha="center",va="bottom",fontsize=8,color=INK)
    retained.set(xlim=(7.5,10.5),ylim=(0,max(counts)*1.19),xticks=[8,9,10],
                 xlabel="Grids retained out of ten",ylabel="Draws")
    style(retained,"y")
    fig.text(.013,.041,"50 Dirichlet draws  ·  Median correlation 0.9895  ·  Minimum 0.8972",
             fontsize=8,color=MUTE)
    save(fig,"sensitivity_monte_carlo.pdf")
    print("Monte Carlo counts for retaining 8, 9, 10:", counts[8:].tolist())


def rank_stability(top):
    core = top["central"]
    ids = list(dict.fromkeys([*core,*top["strict"],*top["broad"]]))
    fig = plt.figure(figsize=(WIDTH, 2.80),facecolor="white")
    ax = fig.add_axes([.27,.11,.69,.77])
    colors = ("#756091",TEAL,BLUE)
    for col,(case,color) in enumerate(zip(CASES,colors,strict=True)):
        for row,uid in enumerate(ids):
            rank = top[case].index(uid)+1 if uid in top[case] else None
            ax.add_patch(Rectangle((col-.47,row-.42),.94,.84,fc=color if rank else "#e9eff1",ec="none"))
            if rank:
                ax.text(col,row,str(rank),ha="center",va="center",color="white",fontsize=8,weight="bold")
    ax.set(xlim=(-.5,2.5),ylim=(len(ids)-.52,-.49),xticks=range(3),
           xticklabels=["Strict","Central","Broad"],yticks=range(len(ids)),
           yticklabels=[uid.removeprefix("utm49_1000_") for uid in ids])
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.014,.95,"Top-ten stability across flood scenarios",weight="bold",fontsize=10)
    fig.text(.014,.027,"Cell text is priority rank. Gray means outside that scenario’s top ten.",fontsize=8,color=MUTE)
    save(fig,"sensitivity_rank_stability.pdf")


def pareto_tradeoff():
    rows = records("a5_expanded_preposition_sweep_v1","worst_cases.csv")
    roads = {r["network"] for r in rows}
    assert roads == {"wet_closure","unknown_closed"}

    def envelope(cases):
        assert len(cases)==2 and {r["network"] for r in cases}==roads
        return max(float(r["worst_gap"]) for r in cases), min(100*float(r["worst_top10"]) for r in cases)

    baseline = envelope([r for r in rows if r["planned_east"]=="0"])
    doses = list(range(0,151,25))
    values = [baseline]
    for dose in doses[1:]:
        values.append(envelope([r for r in rows if r["state"]=="trapped" and
                                r["loss_pct"]=="50" and int(r["planned_east"])==dose]))
    gap, coverage = np.array(values).T
    gap -= baseline[0]
    frontier = []
    for i,(x,y) in enumerate(zip(gap,coverage,strict=True)):
        dominates = (gap<=x+1e-7) & (coverage>=y-1e-7) & ((gap<x-1e-7)|(coverage>y+1e-7))
        if not dominates.any():
            frontier.append(i)
    assert frontier == list(range(len(doses)))
    np.testing.assert_allclose([gap[-1],coverage[0],coverage[-1]],[75,5.70,8.61],atol=.005)

    fig = plt.figure(figsize=(WIDTH, 2.55),facecolor="white")
    ax = fig.add_axes([.114,.24,.832,.60])
    fig.text(.014,.938,"Pareto trade-off under 50% stock loss",weight="bold",fontsize=10)
    ax.plot(gap[frontier],coverage[frontier],color=TEAL,lw=1.55)
    ax.scatter(gap,coverage,color=TEAL,s=25,zorder=3)
    for qty,x,y in zip(doses,gap,coverage,strict=True):
        ax.annotate("Fallback" if qty==0 else str(qty),(x,y),xytext=(3,6),textcoords="offset points",
                    color=INK,fontsize=8,weight="bold")
    ax.set(xlim=(-4,85),ylim=(5.42,9.14),xticks=[0,15,30,45,60,75],
           xlabel="Additional worst shortfall (rations)",ylabel="Worst top-ten coverage (%)")
    style(ax,"y")
    fig.text(.014,.041,"Labels are planned eastern batches. Both outcomes use all flood and road scenarios.",
             fontsize=8,color=MUTE)
    save(fig,"sensitivity_pareto.pdf")


if __name__ == "__main__":
    paired_boxplots()
    draws, top = replay_q4()
    monte_carlo(draws)
    rank_stability(top)
    pareto_tradeoff()
