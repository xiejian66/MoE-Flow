"""Render both complete primary windows and the source of the tail in a single figure."""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent


def render(folder):
    stats=json.loads((HERE/"round2-summary.json").read_bytes())
    if hashlib.sha256((HERE/"round2-requests.csv").read_bytes()).hexdigest()!=stats["requests_sha256"]:
        raise ValueError("recompute paired request rows and summary together")
    with (HERE/"round2-requests.csv").open(encoding="utf-8-sig",newline="") as src:
        rows=list(csv.DictReader(src))
    summary=stats["all"]
    tail=stats["B_tail"]
    ticks=[float(r["offset_s"]) for r in rows]
    quantities={k:[int(r[k+"_us"])/1e6 for r in rows]
                for k in ("A2_total","B_total","B_server","B_other")}
    if (len(rows)!=summary["count"] or len(rows)!=len(set(ticks)) or ticks!=sorted(ticks)
            or any(int(r["B_server_us"])+int(r["B_other_us"])!=int(r["B_total_us"]) for r in rows)):
        raise ValueError("wrong paired inputs")
    for label in ("A2","B"):
        if sorted(quantities[label+"_total"])[math.ceil(.95*len(rows))-1] != summary["total"][label]["p95"]/1e6:
            raise ValueError("chart P95 disagrees with report")
    fonts={f.name for f in fm.fontManager.ttflist}
    font=next((x for x in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","SimHei") if x in fonts),None)
    def lang(cn,en):
        return cn if font else en
    ink="#163746"
    gray="#496373"
    control="#6677a1"
    chosen="#007a69"
    outside="#cb7533"
    with plt.rc_context({"font.family":font or "DejaVu Sans","text.color":ink,"axes.labelcolor":gray,
                         "ytick.color":gray,"xtick.color":gray,"axes.unicode_minus":False,"font.size":10}):
        fig=plt.figure(figsize=(12,7.75),facecolor="white")
        g=fig.add_gridspec(2,2,left=.07,right=.964,top=.82,bottom=.123,hspace=.60,wspace=.19,
                           width_ratios=[1.32,1],height_ratios=[1.07,1])
        whole=fig.add_subplot(g[0,:])
        zoom=fig.add_subplot(g[1,0])
        ranks=fig.add_subplot(g[1,1])
        for ax in (whole,zoom,ranks):
            for edge in ax.spines.values():
                edge.set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6,labelsize=9)
        fig.text(.033,.95,lang("正式长窗  /  第 2 轮     ·     每秒 2.5 条     ·     双方各收全 1,550 条",
                                "ROUND 2    /    2.5 requests per second    /    1,550 of 1,550 completed on both sides"),
                 color=chosen,fontsize=10,weight="bold")
        fig.text(.033,.891,lang("六加二有 1,328 条更早答完，最慢的 78 条集中在约 33 秒内",
                                "1,328 faster responses with 6+2, but the slowest 78 arrived within 33 seconds"),
                 fontsize=17.5,weight="bold")
        for ax in (whole,zoom):
            ax.set_ylim(0,40)
            ax.yaxis.set_major_locator(MultipleLocator(10))
            ax.grid(axis="y",color="#dce5e8",lw=.65)
            ax.set_ylabel(lang("完整回答用时（秒）","End-to-end time (s)"),labelpad=6)
        whole.set_xlim(0,620)
        whole.axvspan(tail["begin_s"],tail["last_s"],color="#f8e8d7",zorder=0)
        for label,c,text in (("A2",control,lang("七卡","EP7")),("B",chosen,lang("六加二","6+2"))):
            whole.scatter(ticks,quantities[label+"_total"],s=5,color=c,alpha=.79,linewidth=0,label=text)
        whole.legend(ncols=2,loc="upper right",markerscale=3,frameon=False)
        whole.annotate(lang("第 178.4 至 211.2 秒发出的请求","Scheduled at 178.4 to 211.2 s"),
                       xy=(211.2,31),xytext=(250,31),va="center",color="#914713",fontsize=10,
                       arrowprops=dict(arrowstyle="-",color=outside,lw=1.1))
        whole.set_xticks([0,100,200,300,400,500,600])
        whole.set_xlabel(lang("计划到达时刻，距计分开始（秒）","Scheduled arrival from the start of scoring (s)"))
        zoom.set_title(lang("六加二慢请求的用时拆分","6+2 elapsed time near the stall"),loc="left",pad=13,weight="bold",fontsize=12)
        pick=[i for i,t in enumerate(ticks) if 168<=t<=228]
        t=[ticks[i] for i in pick]
        core=[quantities["B_server"][i] for i in pick]
        extra=[quantities["B_other"][i] for i in pick]
        zoom.bar(t,core,width=.38,color=chosen,linewidth=0,label=lang("选组至末 token","Selection to last token"))
        zoom.bar(t,extra,width=.38,bottom=core,color=outside,linewidth=0,label=lang("其余环节","Other time"))
        zoom.set_xlim(168,228)
        zoom.legend(frameon=False,fontsize=8.4,loc="upper right",handlelength=.95,borderpad=.3)
        zoom.set_xlabel(lang("计划到达时刻（秒）","Scheduled arrival (s)"))
        ranks.set_title(lang("整窗各分位的完整回答用时","Full-window completion times"),loc="left",pad=13,weight="bold",fontsize=12)
        ranks.set_xlim(0,39)
        ranks.set_ylim(-.60,3.6)
        ranks.set_xticks([0,10,20,30])
        ranks.set_yticks([0,1,2,3],["P99","P95","P90","P50"])
        ranks.grid(axis="x",color="#e3e9ec",lw=.7)
        for i,k in enumerate(("p99","p95","p90","median")):
            a,b=[summary["total"][label][k]/1e6 for label in ("A2","B")]
            ranks.plot([a,b],[i,i],color="#bfcdcf",lw=2.5,zorder=1)
            for val,c,sign in ((a,control,-1 if a<b else 1),(b,chosen,1 if a<b else -1)):
                ranks.scatter([val],[i],s=48,c=c,zorder=2,linewidth=0)
                ranks.text(val+sign*.98,i,f"{val:.2f}",color=c,ha="right" if sign<0 else "left",va="center",
                           fontsize=9.2,weight="bold")
        ranks.set_xlabel(lang("完整回答用时（秒）","End-to-end time (s)"))
        fig.text(.033,.025,lang("横轴按原计划到达排序。其余环节含发出至选组、末 token 至收全和计时误差。全部慢请求保留在整窗成绩中。",
                               "All requests retained. Other time includes pre-selection delay, final delivery and measurement error."),
                 color=gray,fontsize=9)
        folder.mkdir(exist_ok=True,parents=True)
        fig.savefig(folder/"round2-tail.png",dpi=150)
        plt.close(fig)


if __name__=="__main__":
    render(HERE/"figures")
