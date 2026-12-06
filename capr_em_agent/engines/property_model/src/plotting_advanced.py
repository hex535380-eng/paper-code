"""Expanded NC-style figures and reusable interval/statistics tables."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.stats import spearmanr
from config import ROOT, OOF_DIR, TEST_DIR, UQ_DIR, OOD_DIR, FIG_DIR, TAB_DIR, TARGETS, BOOTSTRAP_N, SEEDS

OUT=ROOT/"figures"/"advanced"
SI=OUT/"supplementary"; TABLES=ROOT/"tables"/"advanced"
for p in [OUT,SI,TABLES]: p.mkdir(parents=True,exist_ok=True)
C={"Dv":"#62BDB2","Td":"#E58A75","cqr":"#168F89","sym":"#D9A441",
   "ink":"#293B49","grid":"#E8EDEF","ref":"#A6B1B7","train":"#83C8BD"}
METHODS=[("cross_cqr","Cross-CQR-style",C["cqr"],"o"),
         ("symmetric","Symmetric-score",C["sym"],"s")]
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.labelsize":10,"axes.titlesize":11,
 "xtick.labelsize":8.5,"ytick.labelsize":8.5,"legend.fontsize":8,
 "axes.linewidth":.85,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
 "axes.unicode_minus":False})

def export(fig,name,folder):
    for ext,kw in [("pdf",{}),("svg",{}),("png",{"dpi":600}),("tiff",{"dpi":600,"pil_kwargs":{"compression":"tiff_lzw"}})]:
        fig.savefig(folder/f"{name}.{ext}",bbox_inches="tight",facecolor="white",**kw)

def style(ax,grid=False):
    for s in ["left","right","top","bottom"]:
        ax.spines[s].set_visible(True); ax.spines[s].set_color(C["ink"]); ax.spines[s].set_linewidth(.85)
    ax.tick_params(top=False,right=False,direction="out",length=3,width=.75,pad=4)
    if grid: ax.grid(axis="y",color=C["grid"],lw=.6); ax.set_axisbelow(True)

def interval_stats(d):
    y=d.y.to_numpy(float); lo=d.lower.to_numpy(float); hi=d.upper.to_numpy(float)
    lev=float(d.level.iloc[0]); alpha=1-lev
    w=np.maximum(hi-lo,0.0); inside=(y>=lo)&(y<=hi)&(lo<=hi); score=w.copy()
    below=y<lo; above=y>hi
    score[below]+=2/alpha*(lo[below]-y[below])
    score[above]+=2/alpha*(y[above]-hi[above])
    return {"n":len(d),"PICP":inside.mean(),"MPIW":w.mean(),"Median_width":np.median(w),
            "Q25_width":np.quantile(w,.25),"Q75_width":np.quantile(w,.75),
            "Interval_score":score.mean()}

def bootstrap(d,seed):
    rng=np.random.default_rng(seed); n=len(d)
    y=d.y.to_numpy(float); lo=d.lower.to_numpy(float); hi=d.upper.to_numpy(float)
    level=float(d.level.iloc[0]); alpha=1-level
    ix=rng.integers(0,n,size=(BOOTSTRAP_N,n))
    yy=y[ix]; ll=lo[ix]; hh=hi[ix]
    width=np.maximum(hh-ll,0.0)
    covered=(yy>=ll)&(yy<=hh)&(ll<=hh)
    score=width.copy()
    below=yy<ll; above=yy>hh
    score += (2/alpha)*np.where(below,ll-yy,0.0)
    score += (2/alpha)*np.where(above,yy-hh,0.0)
    vals={"PICP":covered.mean(axis=1),"MPIW":width.mean(axis=1),
          "Interval_score":score.mean(axis=1)}
    return {k+"_CI_low":float(np.quantile(v,.025)) for k,v in vals.items()} | {
            k+"_CI_high":float(np.quantile(v,.975)) for k,v in vals.items()}

def load(t):
    tr=pd.read_csv(OOF_DIR/f"oof_predictions_{t}.csv")
    te=pd.read_csv(TEST_DIR/f"test_predictions_{t}.csv")
    it=pd.read_csv(UQ_DIR/f"interval_predictions_{t}.csv")
    for d in [tr,te]:
        if not {"idx","y","pred"}.issubset(d.columns): raise ValueError(f"{t}: invalid point prediction schema")
    if not {"idx","method","level","y","lower","upper"}.issubset(it.columns):
        raise ValueError(f"{t}: invalid interval schema")
    return tr,te,it

def main_figure(data):
    fig,axs=plt.subplots(2,3,figsize=(12.4,8.1))
    metrics=[]; interval_metrics=[]; boot_rows=[]; cal_rows=[]; paired_rows=[]
    for i,t in enumerate(["Dv","Td"]):
        tr,te,it=data[t]; taskcol=C[t]
        for split,d in [("Training OOF",tr),("Held-out test",te)]:
            y=d.y.to_numpy(float); p=d.pred.to_numpy(float); ss=((y-y.mean())**2).sum()
            metrics.append({"target":t,"split":split,"n":len(d),
                "R2":1-((y-p)**2).sum()/ss if ss else np.nan,
                "MAE":np.mean(np.abs(y-p)),"RMSE":np.sqrt(np.mean((y-p)**2))})
        # parity
        ax=axs[i,0]
        ax.scatter(tr.y,tr.pred,s=14,c=taskcol,alpha=.30,edgecolors="none",label="Training OOF",rasterized=True)
        testcol=C["Td"] if t=="Dv" else C["Dv"]
        ax.scatter(te.y,te.pred,s=24,c=testcol,alpha=.84,edgecolors="white",linewidths=.4,label="Held-out test",rasterized=True,zorder=3)
        z=np.r_[tr.y,tr.pred,te.y,te.pred]; lo=np.nanmin(z); hi=np.nanmax(z); pad=.05*(hi-lo)
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],color=C["ink"],lw=1.05)
        ax.set_xlim(lo-pad,hi+pad); ax.set_ylim(lo-pad,hi+pad)
        unit="m s$^{-1}$" if t=="Dv" else "°C"
        ax.set_xlabel(f"Observed ({unit})"); ax.set_ylabel(f"Predicted ({unit})")
        mt=metrics[-2]; me=metrics[-1]
        ax.text(.035,.965,f"OOF  R²={mt['R2']:.3f} | MAE={mt['MAE']:.1f} | n={mt['n']}\\n"
                          f"Test  R²={me['R2']:.3f} | MAE={me['MAE']:.1f} | RMSE={me['RMSE']:.1f} | n={me['n']}",
                transform=ax.transAxes,va="top",fontsize=7.3,
                bbox=dict(boxstyle="round,pad=.35",fc="white",ec="#DCE3E8",alpha=.96))
        ax.legend(frameon=False,loc="lower right",fontsize=7.2); style(ax)
        # calibration
        ax=axs[i,1]; levels=sorted(it[it.method.isin(["cross_cqr","symmetric"])].level.unique())
        ax.plot([min(levels),max(levels)],[min(levels),max(levels)],ls=(0,(4,3)),color=C["ref"],lw=1)
        for m,label,col,mk in METHODS:
            g=it[it.method==m]
            xs=[]; ys=[]; lows=[]; highs=[]
            for lev,d in g.groupby("level"):
                st=interval_stats(d); ci=bootstrap(d,SEEDS[0]+int(lev*10000))
                xs.append(float(lev)); ys.append(st["PICP"]); lows.append(ci["PICP_CI_low"]); highs.append(ci["PICP_CI_high"])
                interval_metrics.append({"target":t,"method":m,"level":lev,**st,**ci})
                boot_rows.append({"target":t,"method":m,"level":lev,**ci})
                cal_rows.append({"target":t,"method":m,"level":lev,"coverage_error":st["PICP"]-lev})
            order=np.argsort(xs); xs=np.array(xs)[order]; ys=np.array(ys)[order]; lows=np.array(lows)[order]; highs=np.array(highs)[order]
            ax.plot(xs,ys,color=col,marker=mk,ms=5,lw=1.7,label=label)
            ax.fill_between(xs,lows,highs,color=col,alpha=.14,lw=0)
            err=[abs(y-x) for x,y in zip(xs,ys)]
            cal_rows.append({"target":t,"method":m,"level":"ALL","ACE":np.mean(err),"MaxCE":np.max(err)})
        ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage (PICP)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:.0%}")); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:.0%}"))
        ax.set_ylim(0,1.02); ax.set_xlim(max(0,min(levels)-.04),min(1,max(levels)+.04))
        ax.legend(frameon=False,fontsize=7.2,loc="lower right"); style(ax,True)
        # interval width distribution
        ax=axs[i,2]; vals=[]; poss=[]; cols=[]; labs=[]; pos=0
        for lev in levels:
            for m,label,col,mk in METHODS:
                d=it[(it.level==lev)&(it.method==m)]
                if d.empty: continue
                vals.append(np.maximum((d.upper-d.lower).to_numpy(float),0.0)); poss.append(pos); cols.append(col)
                labs.append(f"{lev:.0%}\\n{label.replace('-style','').replace('Symmetric-score','Symmetric')}"); pos+=1
            pos+=.55
        vp=ax.violinplot(vals,positions=poss,showmeans=False,showmedians=False,showextrema=False,widths=.8)
        for body,col in zip(vp["bodies"],cols):
            body.set_facecolor(col); body.set_edgecolor(col); body.set_alpha(.22)
        bp=ax.boxplot(vals,positions=poss,widths=.22,patch_artist=True,showfliers=False,
                      medianprops={"color":C["ink"],"lw":1.0},whiskerprops={"color":C["ink"],"lw":.8},
                      capprops={"color":C["ink"],"lw":.8})
        for patch,col in zip(bp["boxes"],cols): patch.set_facecolor(col); patch.set_edgecolor(col); patch.set_alpha(.55)
        ax.scatter(poss,[np.mean(v) for v in vals],marker="D",s=18,c=cols,edgecolors="white",linewidths=.5,zorder=4)
        ax.set_xticks(poss,labs,fontsize=6.7); ax.set_ylabel(f"Interval width ({'m s$^{-1}$' if t=='Dv' else '°C'})"); style(ax,True)
        # paired comparison
        for lev in levels:
            a=it[(it.method=="cross_cqr")&(it.level==lev)].set_index("idx")
            b=it[(it.method=="symmetric")&(it.level==lev)].set_index("idx")
            ids=a.index.intersection(b.index)
            if len(ids):
                wa=np.maximum(a.loc[ids].upper-a.loc[ids].lower,0.0); wb=np.maximum(b.loc[ids].upper-b.loc[ids].lower,0.0)
                paired_rows.append({"target":t,"level":lev,"n_paired":len(ids),
                    "mean_width_diff_CQR_minus_symmetric":(wa-wb).mean(),
                    "median_width_diff_CQR_minus_symmetric":(wa-wb).median(),
                    "fraction_CQR_narrower":(wa<wb).mean()})
        fig.text(.015,.735 if i==0 else .285,t,rotation=90,ha="center",va="center",fontsize=14,fontweight="bold",color=taskcol)
    for j,title in enumerate(["Prediction performance","Uncertainty calibration","Prediction interval distribution"]):
        axs[0,j].set_title(title,fontweight="bold",pad=11)
    fig.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=C["cqr"],label="Cross-CQR-style",markersize=6),
                        Line2D([0],[0],marker="s",color="none",markerfacecolor=C["sym"],label="Symmetric-score",markersize=6),
                        Line2D([0],[0],color=C["ref"],ls="--",label="Ideal calibration")],
               loc="upper center",bbox_to_anchor=(.53,.995),ncol=3,frameon=False)
    fig.subplots_adjust(left=.075,right=.99,bottom=.09,top=.91,wspace=.48,hspace=.52)
    export(fig,"Main_Dv_Tdec_2x3",OUT)
    pd.DataFrame(metrics).to_csv(TABLES/"prediction_metrics.csv",index=False)
    pd.DataFrame(interval_metrics).to_csv(TABLES/"interval_metrics_bootstrap.csv",index=False)
    pd.DataFrame(boot_rows).to_csv(TABLES/"bootstrap_CI.csv",index=False)
    pd.DataFrame(cal_rows).to_csv(TABLES/"calibration_summary.csv",index=False)
    pd.DataFrame(paired_rows).to_csv(TABLES/"paired_method_comparison.csv",index=False)
    plt.close(fig)

def make_si(t,tr,te,it):
    # SI 1 residual diagnostics: OOF and held-out test
    fig,axs=plt.subplots(2,2,figsize=(9,7))
    for j,(name,d,col) in enumerate([("Training OOF",tr,C[t]),("Held-out test",te,C["Td"] if t=="Dv" else C["Dv"])]):
        e=d.pred.to_numpy()-d.y.to_numpy()
        axs[0,j].hist(e,bins="auto",color=col,alpha=.76,edgecolor="white")
        axs[0,j].axvline(0,color=C["ink"],lw=1); axs[0,j].set_title(f"{name} residual distribution")
        axs[0,j].set_xlabel("Residual (predicted − observed)"); axs[0,j].set_ylabel("Count"); style(axs[0,j],True)
        axs[1,j].scatter(d.pred,e,s=15,color=col,alpha=.58,edgecolors="none",rasterized=True)
        axs[1,j].axhline(0,color=C["ink"],lw=1); axs[1,j].set_xlabel("Predicted"); axs[1,j].set_ylabel("Residual"); style(axs[1,j],True)
    fig.tight_layout(); export(fig,f"SI01_Residuals_{t}",SI); plt.close(fig)
    # SI 2 absolute error vs interval width (90% if available)
    fig,axs=plt.subplots(1,2,figsize=(9,4)); err=te[["idx","y","pred"]].copy(); err["abs_error"]=abs(err.pred-err.y)
    for ax,(m,label,col,mk) in zip(axs,METHODS):
        d=it[(it.method==m)&(it.level==.90)].merge(err[["idx","abs_error"]],on="idx",how="inner")
        w=np.maximum(d.upper-d.lower,0.0); rho,p=spearmanr(w,d.abs_error) if len(d)>2 else (np.nan,np.nan)
        ax.scatter(w,d.abs_error,s=18,color=col,alpha=.65,edgecolors="white",linewidths=.3)
        ax.text(.04,.96,f"Spearman ρ={rho:.3f}\\np={p:.3g}\\nn={len(d)}",transform=ax.transAxes,va="top",
                bbox=dict(boxstyle="round",fc="white",ec="#ddd",alpha=.9))
        ax.set_title(label+" · 90%"); ax.set_xlabel("Interval width"); ax.set_ylabel("Absolute prediction error"); style(ax,True)
    fig.tight_layout(); export(fig,f"SI02_Error_Uncertainty_{t}",SI); plt.close(fig)
    # SI 3 scaffold-wise test performance
    if "scaffold" in te.columns:
        d=te.copy(); d["abs_error"]=abs(d.pred-d.y)
        g=d.groupby("scaffold").agg(n=("idx","size"),MAE=("abs_error","mean")).reset_index()
        g=g[g.n>=3].sort_values("MAE")
        if len(g):
            fig,ax=plt.subplots(figsize=(8,max(4,min(10,.22*len(g)+1.5))))
            ax.barh(np.arange(len(g)),g.MAE,color=C[t],alpha=.83)
            ax.set_yticks(np.arange(len(g)),[str(x)[:25] for x in g.scaffold],fontsize=6.5)
            ax.set_xlabel("Scaffold-wise MAE"); ax.set_ylabel("Scaffold"); style(ax,True); fig.tight_layout()
            export(fig,f"SI03_Scaffold_MAE_{t}",SI); plt.close(fig)
    # SI 4 calibration-sharpness trade-off
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    for m,label,col,mk in METHODS:
        g=it[it.method==m]; xx=[]; yy=[]
        for lev,d in g.groupby("level"):
            width=np.maximum(d.upper-d.lower,0.0).mean(); cov=np.mean((d.y>=d.lower)&(d.y<=d.upper))
            xx.append(width); yy.append(cov); ax.annotate(f"{lev:.0%}",(width,cov),xytext=(5,5),textcoords="offset points",fontsize=7,color=col)
        ax.plot(xx,yy,color=col,marker=mk,lw=1.6,label=label)
    ax.set_xlabel("Mean interval width"); ax.set_ylabel("Empirical coverage"); ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:.0%}"))
    ax.legend(frameon=False); ax.set_title(f"{t} calibration–sharpness trade-off"); style(ax,True); fig.tight_layout()
    export(fig,f"SI04_Calibration_Sharpness_{t}",SI); plt.close(fig)
    # SI 5 genuine scaffold-aware learning curve (optional extra model fits)
    lp=OOF_DIR/f"learning_curve_{t}.csv"
    if lp.exists():
        lc=pd.read_csv(lp)
        if {"fraction","n_train","MAE","RMSE","R2"}.issubset(lc.columns):
            fig,axs=plt.subplots(1,3,figsize=(10,3.5))
            for ax,key in zip(axs,["MAE","RMSE","R2"]):
                g=lc.groupby("fraction")[key].agg(["mean","std"]).reset_index()
                xx=lc.groupby("fraction").n_train.mean().to_numpy()
                col=C[t]
                ax.plot(xx,g["mean"],"-o",color=col,lw=1.7,ms=5)
                if g["std"].notna().any():
                    ax.fill_between(xx,g["mean"]-g["std"],g["mean"]+g["std"],color=col,alpha=.16)
                ax.set_xlabel("Training sample size"); ax.set_ylabel(key); ax.set_title(key); style(ax,True)
            fig.tight_layout(); export(fig,f"SI05_Learning_Curve_{t}",SI); plt.close(fig)
    # SI 6 ensemble-size sensitivity (real repeated-OOF model-selection output)
    ep=TAB_DIR/f"ensemble_select_{t}.csv"
    if ep.exists():
        e=pd.read_csv(ep)
        if {"n_estimators","R2","MAE"}.issubset(e.columns):
            fig,axs=plt.subplots(1,2,figsize=(8,3.5))
            for ax,key in zip(axs,["R2","MAE"]):
                ax.plot(e.n_estimators,e[key],"-o",color=C[t],lw=1.7,ms=5)
                ax.set_xlabel("Ensemble size"); ax.set_ylabel(key); ax.set_title(f"{t} OOF {key}"); style(ax,True)
            fig.tight_layout(); export(fig,f"SI06_Ensemble_Sensitivity_{t}",SI); plt.close(fig)

def main():
    data={t:load(t) for t in ["Dv","Td"]}
    main_figure(data)
    for t,(tr,te,it) in data.items(): make_si(t,tr,te,it)
    print("Advanced figures and tables saved to",OUT)
if __name__=="__main__": main()
