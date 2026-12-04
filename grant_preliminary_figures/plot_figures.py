"""Render exactly two two-panel figures from calculate_figures.py outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

OUT=Path(__file__).resolve().parent
BLUE="#0072B2"
ORANGE="#D55E00"
GREEN="#009E73"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.5, "axes.titlesize":10,
    "axes.labelsize":9, "xtick.labelsize":8, "ytick.labelsize":8, "legend.fontsize":8,
    "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":.7,
    "lines.linewidth":1.6, "pdf.fonttype":42, "ps.fonttype":42, "savefig.dpi":600,
    "axes.titlelocation":"left", "figure.facecolor":"white"})


def save(fig,name):
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"{name}.{ext}",facecolor="white")
    plt.close(fig)


def main():
    m=json.loads((OUT/"metrics.json").read_text())
    sv=pd.read_csv(OUT/"singular_values.csv")
    tr=pd.read_csv(OUT/"transient_curve.csv")
    fig,axs=plt.subplots(2,1,figsize=(3.4,4.9))
    fig.subplots_adjust(left=.18,right=.96,top=.94,bottom=.16,hspace=.64)
    ax=axs[0]
    ax.set_title("A  Connectivity compressibility",pad=8,fontweight="bold")
    ax.plot(sv["rank"],100*sv.cumulative_squared_fraction,color=BLUE)
    for k in [2,3,5]:
        ax.plot(k,100*m["compressibility"][str(k)],"o",color=ORANGE,ms=3.7)
    ax.set_xscale("log")
    ax.set_xticks([1,2,5,10,20,85])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.set(xlim=(.95,90),ylim=(0,105),xlabel="Number of singular components",ylabel="Squared singular values (%)")
    ax.set_yticks([0,25,50,75,100])
    ax.text(.97,.13,"2: 93.25%\n3: 97.19%\n5: 99.85%",ha="right",va="bottom",transform=ax.transAxes,linespacing=1.4)
    ax.text(.03,.1,"85 cell types\nWithin-type retained",transform=ax.transAxes,fontsize=7.7,linespacing=1.4)
    ax=axs[1]
    ax.set_title("B  Transient amplification",pad=8,fontweight="bold")
    ax.plot(tr.time_over_tau,tr.operator_norm,color=BLUE,label="Connectome-derived J")
    ax.plot(tr.time_over_tau,tr.normal_control,color=ORANGE,ls="--",label="Normal, same spectrum")
    ax.axhline(1,color="#999999",lw=.7,zorder=0)
    t=m["transient"]["refined_peak_time"]; g=m["transient"]["refined_peak_gain"]
    ax.plot(t,g,"o",color=BLUE,ms=3.5)
    ax.annotate(f"Peak {g:.2f}× at {t:.3f}τ",xy=(t,g),xytext=(9,17),fontsize=7.8,
                arrowprops={"arrowstyle":"-","color":"#555555","lw":.7})
    ax.set_yscale("log")
    ax.set(xlim=(0,40),ylim=(.1,45),xlabel=r"Time, $t/\tau$",ylabel=r"$G(t)=\|\exp(Jt)\|_2$")
    ax.set_yticks([.1,1,10]); ax.yaxis.set_major_formatter(ScalarFormatter()); ax.minorticks_off()
    ax.legend(loc="center left",bbox_to_anchor=(0,.53),frameon=False,fontsize=7.2,handlelength=2.0)
    fig.text(.18,.032,r"$W=M^T/\rho(M)$; $J=(0.95W-I)/\tau$.",fontsize=7.3)
    fig.text(.18,.009,r"Receiver × sender; $\alpha(J)=-0.05/\tau$; unrescaled state.",fontsize=6.9)
    save(fig,"figure1_connectivity_transient")

    sweep=pd.read_csv(OUT/"gain_sweep.csv")
    fig,axs=plt.subplots(2,1,figsize=(3.4,4.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.19,right=.96,top=.94,bottom=.21,hspace=.42)
    for ax,variant,panel in zip(axs,["retained","removed"],["A","B"]):
        v=m["variants"][variant]; data=sweep[sweep.variant==variant]
        ax.set_title(f"{panel}  Within-type connections {variant}",fontweight="bold",fontsize=9.0,pad=8)
        ax.axvspan(v["isn_lower"],v["isn_upper"],color=GREEN,alpha=.16,zorder=0)
        ax.axhline(0,color="#333333",lw=.8,zorder=1)
        ax.plot(data.gain,data.alpha_J_per_tau,color=BLUE,label="Full network")
        ax.plot(data.gain,data.alpha_JEE_per_tau,color=ORANGE,ls="--",label="Excitatory only")
        ax.axvline(.95,color="#666666",ls=":",lw=1)
        ax.plot(.95,v["alpha_J_g095"],"o",color=BLUE,ms=3)
        ax.plot(.95,v["alpha_JEE_g095"],"s",color=ORANGE,ms=3)
        ax.set(xlim=(.75,1.05),ylim=(-.28,.25),ylabel=r"Spectral abscissa ($1/\tau$)")
        ax.set_yticks([-.2,0,.2])
        ax.text(.975,.035,f"At g = 0.95\nFull: {v['alpha_J_g095']:+.4f}; E only: {v['alpha_JEE_g095']:+.4f}",
                transform=ax.transAxes,ha="right",fontsize=7.2,linespacing=1.4,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.9,"pad":1.2})
        ax.text((v["isn_lower"]+1)/2,.235,"ISN",color="#006B50",ha="center",va="top",fontsize=7.1)
        ax.text(.025,.7,f"ISN: {v['isn_lower']:.4f} < g < 1",transform=ax.transAxes,fontsize=7.7)
    axs[1].set_xlabel("Gain, g")
    axs[1].set_xticks([.75,.85,.95,1.05])
    handles, labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.55,.065),frameon=False,
               fontsize=7.3,ncol=2,columnspacing=1.,handlelength=1.8)
    fig.text(.19,.042,r"$J_v=(gW_v-I)/\tau$; each variant has $\rho(W_v)=1$.",fontsize=7.1)
    fig.text(.19,.014,"Shading: stable full network, unstable E subsystem.",fontsize=7.0)
    save(fig,"figure2_inhibitory_stability")
    print("Rendered two figures as PNG and vector PDF at 3.4 x 4.9 inches.")


if __name__=="__main__":
    main()
