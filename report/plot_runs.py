"""Offline plots of observed WSL, engine, and quality outcomes."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .quality_for_plots import comparable_quality, observed_quality
else:
    from quality_for_plots import comparable_quality, observed_quality

ROOT=Path(__file__).resolve().parents[1]


def finish(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=170,bbox_inches="tight")
    plt.close(fig)


def plot_wire(out):
    entries=[]
    for mode in ("C0","C1","C2","C3","C4"):
        data=ROOT/f"runs/wire-{mode}-fixed-vs-S1-static/summary.json"
        if data.is_file():
            entries.append((mode,json.loads(data.read_text(encoding="utf8"))))
    if not entries:
        return
    names=["Native",*(mode for mode,_ in entries)]
    fig,axes=plt.subplots(2,2,figsize=(10,6.4))
    for ax,suite,title in [(axes[0,0],"mixed","Mixed arrivals · 24 requests"),
                           (axes[0,1],"decode","2.5 requests/s · 150 measured arrivals")]:
        groups=[entries[0][1][suite]["measured_parent"]]+[d[suite]["measured_candidate"] for _,d in entries]
        for x,g in enumerate(groups):
            n=sum(r["requests"] for r in g.values())
            passes=sum(r["passes"] for r in g.values())
            ax.bar(x,100*passes/n,color="#28778c")
            ax.text(x,100*passes/n+2,f"{passes}/{n}",ha="center",fontsize=8)
        if suite=="mixed":
            for x,(mode,_) in enumerate(entries,1):
                detail=ROOT/f"runs/{mode}-fixed-reconnect-01-mixed/score.json"
                if detail.is_file():
                    s=json.loads(detail.read_text(encoding="utf8"))
                    ax.scatter(x,100*s["pass_ratio"],marker="D",s=32,facecolors="none",edgecolors="#9c5423",
                               label="Single reconnect diagnostic" if not ax.collections else None)
            if ax.collections:
                ax.legend(fontsize=8,loc="lower left")
        ax.set(xticks=range(len(names)),xticklabels=names,ylim=(0,114),ylabel="Scheduled requests meeting SLO (%)",title=title)
        ax.axhline(95,color=".5",ls="--",lw=.8)
    for ax,key,metric,threshold,label in [(axes[1,0],"delta_f1_points","f1",-1,"Difference in document F1 (points)"),
                                          (axes[1,1],"delta_nll_nat_per_token","nll_nats_per_token",.01,"Difference in reference NLL (nat/token)")]:
        for name,shift,color,longset in [("Aux 12 documents",-.09,"#28778c","quality-aux"),("Long-reference 6",.09,"#a45f36","quality-aux-long")]:
            x=[]; y=[]; lo=[]; hi=[]
            for i,(_,d) in enumerate(entries,1):
                s=d[longset]
                v=s[key]
                if v is not None:
                    lower,upper=s["paired_delta_95pct_document_bootstrap"][metric]
                    x.append(i+shift); y.append(v); lo.append(lower); hi.append(upper)
            ax.vlines(x,lo,hi,color=color,lw=1.5)
            ax.scatter(x,y,s=26,color=color,label=name)
        ax.set(xticks=range(1,len(names)),xticklabels=names[1:],ylabel=label,title="Paired with native W4 · document bootstrap 95%")
        ax.axhline(threshold,color=".5",ls="--",lw=.8)
        ax.axhline(0,color=".5",lw=.6)
        ax.legend(fontsize=8)
    fig.suptitle("Static six-GPU main + two-GPU PP replica · development runs")
    finish(fig,out/"pp-fixed-policy-comparison.png")


def plot_formal(out, all_runs):
    headers={"primary":"Primary paired comparison","challenge":"High-rate challenges"}
    for phase,title in headers.items():
        batches={}
        for row in all_runs:
            if row.get("phase")==phase:
                batches.setdefault(row["contract_sha256"],{}).setdefault(row["variant"],[]).append(row)
        for digest, variants in batches.items():
            fig,axes=plt.subplots(2,2,figsize=(10,6.6))
            rates=sorted({(int(r["round"]),float(r["offered_rps"]))
                          for rows in variants.values() for r in rows})
            ticks=[num for num,rate in rates]
            if len(ticks)!=len(set(ticks)):
                raise ValueError("inconsistent rates within a registered round")
            labels=[f"R{num} · {rate:g}" for num,rate in rates]
            for label,rows in sorted(variants.items()):
                for ax,key,caption,factor in zip(axes.flat,("pass_ratio","output_tokens_s","p95_of_request_chunk_p95_us",
                            "p95_of_request_itl_p95_us"),("Requests meeting SLO (%)","Committed output tokens/s",
                            "P95 of request P95 visible gaps (ms)","P95 of request P95 engine ITL (ms)"),(100,1,.001,.001)):
                    valid=sorted((r for r in rows if r[key] and r["selected"]=="True"),
                                 key=lambda r:int(r["round"]))
                    values={int(r["round"]):float(r[key])*factor for r in valid}
                    line,=ax.plot(ticks,[values.get(t,float("nan")) for t in ticks],marker="o",label=label)
                    invalid=[r for r in rows if r[key] and r["measurement_valid"]=="False"]
                    for r in invalid:
                        ax.scatter(int(r["round"]),float(r[key])*factor,
                                   marker="x",color=line.get_color())
                    ax.set(xlabel="Round · offered requests/s",ylabel=caption)
                    ax.set_xticks(ticks,labels)
            axes[0,0].axhline(95,color=".5",ls="--",lw=.8)
            axes[1,0].axhline(100,color=".5",ls="--",lw=.8)
            axes[0,0].legend(fontsize=8)
            incomplete=any(r["measurement_valid"]=="False" for rows in variants.values() for r in rows)
            note=" · × invalid timing or incomplete engine matching" if incomplete else ""
            fig.suptitle(f"{title} · frozen contract {digest[:8]}{note}")
            finish(fig,out/f"{phase}-{digest[:8]}.png")
            if not any(r.get("mean_progressing") and r["selected"]=="True"
                       for rows in variants.values() for r in rows):
                continue
            fig,axes=plt.subplots(2,3,figsize=(12,6.5))
            for label,rows in sorted(variants.items()):
                selected={int(r["round"]):r for r in rows if r["selected"]=="True"}
                def values(key,factor=1):
                    return [float(selected[t][key])*factor if selected.get(t,{}).get(key)
                            else float("nan") for t in ticks]
                for ax,key,caption in zip(axes[0],("peak_progressing","mean_progressing","progressing_k90_estimate"),
                        ("Peak progressing streams","Time-weighted mean streams","Streams reached for ≥90% of time")):
                    ax.plot(ticks,values(key),marker="o",label=label)
                    ax.set(title=caption)
                for ax,k in zip(axes[1],(64,128,256)):
                    line,=ax.plot(ticks,values(f"coverage_k{k}",100),marker="o",label=label)
                    ax.plot(ticks,values(f"coverage_lower_k{k}",100),ls="--",marker=".",
                            lw=1,color=line.get_color())
                    ax.set(title=f"Time with ≥{k} progressing streams (%)",ylim=(-4,104))
            for ax in axes.flat:
                ax.set_xticks(ticks,labels)
                ax.tick_params(labelsize=8)
                ax.grid(axis="y",alpha=.15)
            for ax in axes[0]:
                ax.set_ylim(bottom=0)
            for ax in axes[1]:
                ax.axhline(90,ls=":",color=".5",lw=1)
                ax.set_xlabel("Round · offered requests/s")
            fig.suptitle(f"{title} · active decode over the preceding 100 ms · {digest[:8]}")
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=len(variants),frameon=False)
            fig.text(.5,.072,"Solid lines use estimated window edges. Dashed lines show conservative lower bounds. "
                     "The 90% line marks the coverage criterion.",ha="center",fontsize=9)
            fig.tight_layout(rect=(0,.115,1,1))
            fig.savefig(out/f"{phase}-{digest[:8]}-progress.png",dpi=170,bbox_inches="tight")
            plt.close(fig)
    digests={r["contract_sha256"] for r in all_runs if r.get("phase")=="supplementary"}
    for digest in digests:
        batch=[r for r in all_runs if r.get("phase")=="supplementary" and r["contract_sha256"]==digest]
        names=sorted({r["variant"] for r in batch})
        fig,axes=plt.subplots(1,3,figsize=(11,4.1),sharey=True)
        for ax,profile,caption in zip(axes,("low","mixed","burst"),("Low arrival rate","Mixed arrivals","Long-input burst")):
            for row in batch:
                if row["profile"]!=profile:
                    continue
                x=names.index(row["variant"])
                height=100*float(row["pass_ratio"])
                if row["selected"]=="True":
                    ax.bar(x,height,width=.62,color="#247580")
                    ax.text(x,height+2,f"{row['passes']}/{row['planned']}",ha="center",fontsize=7,rotation=30)
                elif row["measurement_valid"]=="False":
                    ax.scatter(x,height,marker="x",color="#ba4723",zorder=3)
            ax.set(xticks=range(len(names)),xticklabels=names,ylim=(-2,118),title=caption)
            ax.axhline(95,color=".45",lw=.8,ls="--")
        axes[0].set_ylabel("Scheduled requests meeting both SLOs (%)")
        fig.suptitle(f"Supplementary workloads · {digest[:8]} · first valid attempt per suite · × invalid attempt")
        finish(fig,out/f"supplementary-{digest[:8]}.png")


def pressure_panels(out,pressure):
    """Keep single-load ablations out of multi-load curves and show the measured points."""
    sweeps=[name for name,rows in sorted(pressure.items()) if len({r for r,_ in rows})>1]
    if not sweeps:
        return
    for page in range(0,len(sweeps),6):
        fig,axes=plt.subplots(2,2,figsize=(10,6.4))
        labels=sweeps[page:page+6]
        for i,layout in enumerate(labels):
            values=sorted(pressure[layout],key=lambda x:x[0])
            x=[rate for rate,row in values]
            series=(("output_tokens_s","Engine output tokens/s",1),
                    ("goodput_rps","Requests/s meeting both SLOs",1),
                    ("p95_of_request_chunk_p95_us","P95 of request P95 visible gaps (ms)",.001),
                    ("coverage_k128","Time with ≥128 progressing streams (%)",100))
            for ax,(key,title,scale) in zip(axes.flat,series):
                y=[float(row[key])*scale if row[key] and not (key in ("output_tokens_s","coverage_k128") and
                   row["engine_window_lower_s"] and float(row["engine_window_lower_s"])<=0) else float("nan") for rate,row in values]
                ax.plot(x,y,marker="o^svdP"[i],ms=5,lw=1.3,label=layout)
                ax.set(xlabel="Offered requests/s",ylabel=title)
                ax.set_xticks(sorted({rate for label in labels for rate,_ in pressure[label]}))
                ax.grid(axis="y",alpha=.2)
        axes[1,0].axhline(100,color=".4",ls="--",lw=1)
        axes[1,1].axhline(90,color=".4",ls="--",lw=1)
        axes[1,1].set_ylim(-3,103)
        fig.suptitle("Development pressure sweeps · 60-second scoring windows")
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,fontsize=8,frameon=False)
        fig.tight_layout(rect=(0,.085,1,1))
        suffix="" if page==0 else f"-{1+page//6}"
        fig.savefig(out/f"pressure-speed-and-capacity{suffix}.png",dpi=170,bbox_inches="tight")
        plt.close(fig)


def kv_comparison(out):
    source=ROOT/"report/kv-pressure.csv"
    if not source.is_file():
        return
    with source.open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["attention"]=="TRITON_ATTN"]
    if len({r["kv_dtype"] for r in rows})<2:
        return
    if len({r["fixed_kv_bytes_per_device"] for r in rows})!=1 or any(
            len({r["plan"] for r in rows if int(r["planned"])==n})!=1 for n in (8,32)):
        raise ValueError("unexpected mismatch in KV cache experiment")
    rows.sort(key=lambda r:(int(r["planned"]),r["kv_dtype"],r["scope"]=="diagnostic",r["run_id"]))
    labels=[]
    for r in rows:
        name="BF16" if r["kv_dtype"]=="auto" else "FP8"
        attempt=re.search(r"-reconnect-(\d+)-",r["run_id"])
        if attempt:
            name+=f" diagnostic {int(attempt[1])}"
        labels.append(f'{name}  ·  n={r["planned"]}')
    fig,axes=plt.subplots(1,5,figsize=(12.5,4.1),sharey=True)
    series=(("complete","WSL complete",1),("kv_peak_fraction","KV peak (%)",100),
            ("recorded_preemptions","Preemptions",1),("p95_ttft_us","P95 TTFT (s)",1e-6),
            ("p95_of_request_itl_p95_us","P95 of P95 ITL (ms)",.001))
    for ax,(key,title,scale) in zip(axes,series):
        for i,r in enumerate(rows):
            valid=(r["complete"]==r["planned"]==r["routed"] and r["send_valid"]==r["matched_engine"]=="True")
            if key!="complete" and not valid:
                ax.text(.04,i,"excluded",color=".45",fontsize=9,va="center",transform=ax.get_yaxis_transform())
                continue
            value=float(r[key])*scale
            color="#246771" if r["kv_dtype"]=="auto" else "#b46536"
            bars=ax.barh(i,value,height=.59,color=color if valid else "#9a9fa6",
                         hatch="///" if r["scope"]=="diagnostic" else None,edgecolor="white")
            ax.bar_label(bars,fmt="%.3g",padding=3,fontsize=9)
        ax.set(title=title,xlim=(0,max(.5,ax.get_xlim()[1]*1.29)))
        ax.set_yticks(range(len(rows)),labels)
        ax.tick_params(labelsize=9,axis="both",length=0)
        ax.grid(axis="x",alpha=.16)
        ax.spines[["top","right","left"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Auxiliary PP2 with Triton attention · matched KV memory per device")
    fig.text(.5,.02,"Hatched rows are independent diagnostic runs. Partial runs retain WSL counts only. "
             "ITL uses engine token timestamps.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(out/"kv-cache-pressure.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


def plot_gateway_delivery(out):
    source=ROOT/"report/gateway-delivery.csv"
    if not source.is_file():
        return
    batches={}
    with source.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if (row["phase"] and row["selected"]!="True") or row["matched_engine"]!=row["send_valid"] or row["send_valid"]!="True":
                continue
            name=(row["phase"]+"-"+row["run_id"].split("-")[1] if row["phase"] else row["run_id"].split("-")[0])
            batches.setdefault(name,[]).append(row)
    categories=[("both_within_100ms","Within 100 ms at both","#28796e"),
                ("wsl_only_over_100ms","Only WSL over","#d4863c"),
                ("gateway_only_over_100ms","Only gateway over","#517ba1"),
                ("both_over_100ms","Both over","#a74850"),("unpaired","No matched gap","#d6dce2")]
    for name,rows in batches.items():
        if not any(int(r["paired"]) for r in rows):
            continue
        rows.sort(key=lambda r:(int(r["round"] or 0),r["profile"],float(r["offered_rps"] or 0),r["run_id"]))
        fig,axes=plt.subplots(1,2,figsize=(11,3.1+.36*len(rows)),sharey=True)
        labels=[]
        for i,r in enumerate(rows):
            planned,paired=int(r["planned"]),int(r["paired"])
            tag=r["variant"] if r["phase"] else r["run_id"].split("-raw-")[0].split("-validation-")[0]
            workload=(f'{float(r["offered_rps"]):g}/s' if r["offered_rps"] else
                      r["profile"] or ("validation" if "validation" in r["run_id"] else r["run_id"].rsplit("-",1)[1]))
            prefix=f'R{r["round"]} · ' if r["round"] else ""
            labels.append(f"{prefix}{tag} · {workload} · {paired}/{planned}")
            left=0
            for code,caption,color in categories:
                amount=(planned-paired if code=="unpaired" else int(r[code]))*100/planned
                axes[0].barh(i,amount,left=left,color=color,height=.68,label=caption if i==0 else None)
                left+=amount
            if paired:
                gate,wsl=(float(r[k])/1000 for k in ("gateway_p95_of_p95_us","wsl_p95_of_p95_us"))
                axes[1].plot([gate,wsl],[i,i],color=".65",lw=1.2)
                for value,marker,color,label in ((gate,"o","#37668e","Gateway"),(wsl,"x","#a74850","WSL")):
                    axes[1].scatter(value,i,marker=marker,color=color,
                                    label=label if label not in axes[1].get_legend_handles_labels()[1] else None)
        axes[0].set(yticks=range(len(rows)),yticklabels=labels,xlim=(0,100),xlabel="Share of scheduled requests (%)")
        axes[0].tick_params(axis="y",labelsize=8)
        axes[0].invert_yaxis()
        axes[1].set(xlim=(0,None),xlabel="P95 of paired request P95 gaps (ms)")
        axes[1].axvline(100,ls="--",lw=.8,color=".45")
        for ax in axes:
            ax.grid(axis="x",alpha=.15)
        fig.suptitle(f"{name} · identical SSE block boundaries · paired / scheduled")
        handles,legend=zip(*(ax.get_legend_handles_labels() for ax in axes))
        fig.legend(sum(handles,[]),sum(legend,[]),loc="lower center",frameon=False,ncol=4,fontsize=8)
        fig.tight_layout(rect=(0,.68/fig.get_figheight(),1,1))
        fig.savefig(out/f"gateway-delivery-{name}.png",dpi=170,bbox_inches="tight")
        plt.close(fig)


def plot_quality_pairs(out):
    for kind in ("bf16","frozen"):
        source=ROOT/f"report/{kind}-quality-pairs.csv"
        if not source.is_file():
            continue
        with source.open(encoding="utf-8-sig") as f:
            rows=[r for r in csv.DictReader(f) if comparable_quality(r) and
                  (kind=="bf16" or r.get("primary")=="True")]
        batches={}
        for r in rows:
            group=r["contract_sha256"][:8] if kind=="frozen" else r["split"]
            batches.setdefault(group,[]).append(r)
        for group,batch in batches.items():
            batch.sort(key=lambda r:(r["baseline"],r["candidate"]))
            fig,axes=plt.subplots(1,2,figsize=(12,2.25+.33*len(batch)),sharey=True)
            names=[]
            for i,r in enumerate(batch):
                if kind=="bf16":
                    label=r["candidate"]
                else:
                    label=" vs ".join(re.sub(r"^heldout-[a-f0-9]{8}-|[-]t1-quality$","",r[k])
                                       for k in ("candidate","baseline"))
                names.append(f'{label} · {r["complete_pairs"]}/{r["questions"]}')
                for ax,key,ci in zip(axes,("delta_f1","delta_nll"),("f1_ci","nll_ci")):
                    if not r[key]:
                        continue
                    value=float(r[key])
                    ok=value>=-1 if key=="delta_f1" else value<=.01
                    color="#287a66" if ok else "#af522f"
                    if r[ci]:
                        lo,hi=json.loads(r[ci])
                        if lo is not None and hi is not None:
                            ax.plot([lo,hi],[i,i],color=color,lw=1.25,zorder=1)
                    ax.scatter(value,i,s=24,facecolor=color,edgecolor=color,zorder=2)
            for ax,limit,caption in zip(axes,(-1,.01),("F1 change (points)","NLL change (nat/token)")):
                ax.axvline(0,color=".6",lw=.7)
                ax.axvline(limit,color="#99472c",lw=1,ls="--")
                ax.set(xlabel=caption)
                ax.grid(axis="y",color=".9",lw=.6)
                ax.set_axisbelow(True)
            axes[0].set_yticks(range(len(batch)),names,fontsize=8)
            axes[0].invert_yaxis()
            label=(f"Frozen holdout · {group}" if kind=="frozen" else f"Compared with original BF16 · {group}")
            fig.suptitle(f"{label} · complete pairs / scheduled questions")
            fig.text(.5,.02,"Candidate minus baseline. Lines show document bootstrap 95% intervals. "
                     "Dashed limits are −1 F1 point and +0.01 nat/token.",fontsize=9,ha="center")
            fig.tight_layout(rect=(0,.35/fig.get_figheight(),1,1))
            fig.savefig(out/f"{kind}-quality-pairs-{group}.png",dpi=170,bbox_inches="tight")
            plt.close(fig)


def plot_relative(out):
    source=ROOT/"report/relative-capacity.csv"
    if not source.is_file():
        return
    with source.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    buckets={}
    for row in rows:
        buckets.setdefault(row["calibration_sha256"],[]).append(row)
    for digest,tests in buckets.items():
        fig,axes=plt.subplots(2,2,figsize=(10.8,7.1))
        factors=sorted({float(r["factor"]) for r in tests})
        base=float(tests[0]["lambda0"])
        for j,name in enumerate(sorted({r["tag"] for r in tests})):
            cohort=[r for r in tests if r["tag"]==name]
            valid={float(r["factor"]):r for r in cohort if r["status"]!="invalid"}
            for ax,key,title,scale in zip(axes.flat,("pass_ratio","goodput_rps","output_tokens_s","mean_progressing"),
                    ("Requests meeting both SLOs (%)","SLO goodput (requests/s)","Output tokens/s","Mean progressing streams"),
                    (100,1,1,1)):
                series=[float(valid[x][key])*scale if valid.get(x,{}).get(key) else float("nan") for x in factors]
                line,=ax.plot(factors,series,marker="o^svdP*"[j%7],label=name,lw=1.2)
                for row in cohort:
                    if row[key] and row["status"]=="invalid":
                        ax.scatter(float(row["factor"]),float(row[key])*scale,marker="x",color=line.get_color())
                ax.set_xticks(factors,[f"{v:.2g}×\n{v*base:g}/s" for v in factors])
                ax.set_ylabel(title)
                ax.grid(axis="y",alpha=.18)
        axes[0,0].axhline(95,ls="--",lw=.7,color=".4")
        axes[0,0].set_ylim(-3,105)
        fig.suptitle(f"A1 calibration = {base:g} requests/s · development windows · × marks invalid timing or matching")
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=4,fontsize=9)
        fig.tight_layout(rect=(0,.09,1,1))
        fig.savefig(out/f"relative-capacity-{digest[:8]}.png",dpi=170,bbox_inches="tight")
        plt.close(fig)


def main(out,summary_only=False):
    out.mkdir(parents=True,exist_ok=True)
    plot_wire(out)
    kv_comparison(out)
    plot_gateway_delivery(out)
    plot_quality_pairs(out)
    plot_relative(out)
    with (ROOT/"report/overall.csv").open(encoding="utf-8-sig") as f:
        all_runs=list(csv.DictReader(f))
    plot_formal(out,all_runs)
    series={}
    for r in all_runs:
        m=re.fullmatch(r"(.+)-decode-r(\d+(?:p\d+)?)",r["run_id"])
        if m and r["send_valid"]=="True":
            series.setdefault(m[1],[]).append((float(m[2].replace("p",".")),r))
    if series:
        fig,axs=plt.subplots(1,3,figsize=(12,3.5))
        for tag, rows in series.items():
            rows.sort(key=lambda e:e[0])
            for ax,column,unit,scale in zip(axs,["goodput_rps","pass_ratio","p95_of_request_chunk_p95_us"],
                                            ["SLO goodput (requests/s)","SLO pass (%)","P95 of request P95 gap (ms)"],[1,100,.001]):
                ax.plot([x for x,_ in rows],[float(r[column])*scale if r[column] else float("nan") for _,r in rows],
                        marker="o",label=tag)
                ax.set(xlabel="Offered requests/s",ylabel=unit)
        axs[1].axhline(95,color=".4",ls="--",lw=1)
        axs[2].axhline(100,color=".4",ls="--",lw=1)
        axs[0].legend(fontsize=7)
        finish(fig,out/"decode-sweep.png")
    pressure={}
    for row in all_runs:
        source=ROOT/row["source"]
        schedule=source.parent.parent/"schedule.json"
        if (row["workload"]!="development" or row["matched_engine"]!="True" or row["send_valid"]!="True" or
                row.get("profile")=="pressure-reconnect" or not schedule.exists()):
            continue
        info=json.loads(schedule.read_text(encoding="utf8"))
        if info["window_duration_s"]!=60:
            continue
        layout=re.split(r"-(?:raw|clean|k\d+|capacity)(?:-|$)",row["run_id"],maxsplit=1)[0]
        rate=info["offered_rate"]
        pressure.setdefault(layout,[]).append((rate,row))
    pressure_panels(out,pressure)
    with (ROOT/"report/capacity.csv").open(encoding="utf-8-sig") as f:
        long_runs=[r for r in csv.DictReader(f) if not r.get("phase") and int(r["planned"])>=24 and float(r["window_duration_s"])>=180]
    if long_runs:
        fig,axes=plt.subplots(1,2,figsize=(11,max(2.8,len(long_runs)*.45+1.1)),sharey=True)
        labels=[r["run_id"] for r in long_runs]
        for i,r in enumerate(long_runs):
            color={"True":"#287a58","False":"#ad5a46"}.get(r["sustainable_rps_supported"],"#73838c")
            axes[0].barh(i,float(r["pass_ratio"])*100,color=color)
            inside=float(r["pass_ratio"])>=.20
            axes[0].text(2 if inside else 100*float(r["pass_ratio"])+1,i,f"{r['passes']}/{r['planned']}",
                         va="center",fontsize=8,color="white" if inside else "#273440")
            axes[1].scatter(float(r["offered_rps"]),i,facecolor="none",edgecolor="black",s=65,zorder=2)
            axes[1].scatter(float(r["goodput_rps"]),i,color=color,s=25,zorder=3)
        axes[0].set(yticks=range(len(labels)),yticklabels=labels,xlabel="Requests meeting both SLOs (%)",xlim=(0,102))
        axes[0].axvline(95,color=".35",ls="--",lw=.8)
        axes[1].set(xlabel="Offered rate (ring) and SLO goodput (dot), requests/s",xlim=(0,None))
        axes[0].tick_params(axis="y",labelsize=8)
        fig.suptitle("Extended development windows · green meets latency, queue and timing criteria")
        finish(fig,out/"extended-capacity.png")
    policies={"static":"Static 3:1","backlog":"Least backlog","deadline":"Deadline","guard":"Guarded backlog"}
    regimes={"mixed":"Azure mixed prefix","burst":"Long-input burst","k64-pressure-01":"2.5 requests/s"}
    measurements={}
    for r in all_runs:
        tag=re.fullmatch(r"S1-(static|backlog|deadline|guard)-raw-(?:01-)?(mixed|burst|k64-pressure-01)",r["run_id"])
        if tag and r["matched_engine"]==r["send_valid"]=="True":
            measurements[(tag[1],tag[2])]=r
    if measurements:
        fig,axes=plt.subplots(1,3,figsize=(11,3.5),sharey=True)
        for ax,(suite,title) in zip(axes,regimes.items()):
            for i,(policy,label) in enumerate(policies.items()):
                row=measurements.get((policy,suite))
                if row:
                    value=100*float(row["pass_ratio"])
                    ax.bar(i,value,color=["#687b87","#287a58","#cb7731","#4578a0"][i])
                    ax.text(i,value+1.5,f"{row['passes']}/{row['planned']}",ha="center",fontsize=8)
            ax.set(xticks=range(len(policies)),xticklabels=list(policies.values()),title=title,ylim=(0,111))
            ax.tick_params(axis="x",labelrotation=22,labelsize=8)
            ax.axhline(95,color=".45",ls="--",lw=.8)
        axes[0].set_ylabel("Scheduled requests meeting both SLOs (%)")
        fig.suptitle("Gateway-only comparison · same two model processes · one development run per policy")
        finish(fig,out/"s1-admission-policies.png")
    quality=[]
    with (ROOT/"report/quality.csv").open(encoding="utf-8-sig") as f:
        quality=list(csv.DictReader(f))
    if quality:
        cohorts={}
        for r in quality:
            cohorts.setdefault(r["sha256"],[]).append(r)
        heights=[max(2.1,len(rows)*.32+1.1) for rows in cohorts.values()]
        fig,axes=plt.subplots(len(cohorts),2,squeeze=False,figsize=(11,sum(heights)),
                              gridspec_kw={"height_ratios":heights})
        for axs,rows in zip(axes,cohorts.values()):
            first=rows[0]
            title=f"{first['split']} · {Path(first['manifest']).stem} · {first['questions']} questions"
            for ax,key,label in zip(axs,["f1","nll_nats_per_token"],["Document-macro F1 (0–100)","Reference NLL (nat/token)"]):
                values=[observed_quality(r,key) for r in rows]
                ax.barh([r["run_id"] for r in rows],values)
                for i,value in enumerate(values):
                    if value!=value:
                        ax.text(.02,i,"Incomplete",transform=ax.get_yaxis_transform(),va="center",
                                fontsize=7,color="#865425")
                ax.set(xlabel=label,title=title)
                ax.tick_params(axis="y",labelsize=7)
        finish(fig,out/"quality.png")
    if summary_only:
        return
    for r in all_runs:
        score=json.loads((ROOT/r["source"]).read_text(encoding="utf8"))
        if score["workload"]=="smoke" or re.search(r"-decode-r\d",r["run_id"]):
            continue
        parent=(ROOT/r["source"]).parent
        rowsfile=next((parent/s for s in ("request-scores.jsonl","per-request.jsonl") if (parent/s).exists()),None)
        if rowsfile:
            rows=[json.loads(l) for l in rowsfile.read_text(encoding="utf8").splitlines()]
            fig,axs=plt.subplots(1,2,figsize=(8,3.2))
            for ax,key,title in zip(axs,["ttft_us","client_chunk_p95_us"],["TTFT (ms)","Within-request P95 visible gap (ms)"]):
                vals=sorted(r[key]/1000 for r in rows if r[key] is not None)
                if vals:
                    ax.step(vals,[(i+1)/len(vals) for i in range(len(vals))],where="post")
                ax.set(xlabel=title,ylabel="Cumulative fraction",ylim=(0,1.03))
            axs[1].axvline(100,color=".4",ls="--",lw=1)
            fig.suptitle(r["run_id"])
            finish(fig,out/(r["run_id"]+"-latency.png"))
        if score.get("progress"):
            durations=score["progress"]["duration_us_by_progressing_count"]
            fig,axs=plt.subplots(1,2,figsize=(8,3.2))
            axs[0].bar([int(k) for k in durations],[v/score["progress"]["window_us"] for v in durations.values()])
            axs[0].set(xlabel="Distinct streams with decode progress",ylabel="Time fraction")
            if (parent/"steps.jsonl").exists():
                dist=Counter()
                for line in (parent/"steps.jsonl").open(encoding="utf8"):
                    step=json.loads(line)
                    if score["server_start_us"]<=step["server_us"]<score["server_start_us"]+score["progress"]["window_us"]:
                        dist[step["decode_rows"]]+=1
                axs[1].bar(dist.keys(),dist.values())
            axs[1].set(xlabel="Decode token rows per logical microbatch",ylabel="Steps")
            fig.suptitle(r["run_id"])
            finish(fig,out/(r["run_id"]+"-progress.png"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"report/figures")
    p.add_argument("--summary-only",action="store_true")
    args=p.parse_args()
    main(args.out,args.summary_only)
