import csv, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
runs=[("20261209_150247_stanley_k1.0_v0.3_R2b_stanley","Stanley k=1","#1f77b4"),
      ("20261209_151653_rl_k1.0_v0.3_R2_caps_s5","PPO-L CAPS s5","#d62728"),
      ("20261209_151809_rl_k1.0_v0.3_R2_opt_a_s2","PPO-L opt_a s2 (tanpa CAPS)","#2ca02c")]
fig,ax=plt.subplots(4,1,figsize=(9,9),sharex=False)
for d,lab,c in runs:
    r=[x for x in csv.DictReader(open(d+"/log.csv")) if x["armed"]=="1"]
    t0=float(r[0]["t"]); r=[x for x in r if float(x["t"])-t0<=9.5]
    t=np.array([float(x["t"])-t0 for x in r]); lk=np.array([x["has_lock"]=="1" for x in r])
    g=lambda k: np.array([float(x[k]) for x in r])
    ax[0].plot(t[lk],100*g("cte_m")[lk],c=c,lw=1,label=lab)
    ax[1].plot(t[lk],np.degrees(g("he_rad"))[lk],c=c,lw=1)
    ax[2].plot(t,np.degrees(g("delta_sent_rad")),c=c,lw=1)
    ds=np.degrees(g("delta_sent_rad")); dt=np.median(g("dt"))
    x=ds-ds.mean(); f=np.fft.rfftfreq(len(x),dt); A=2*np.abs(np.fft.rfft(x*np.hanning(len(x))))/np.hanning(len(x)).sum()
    ax[3].semilogy(f[1:],A[1:],c=c,lw=1)
ax[0].set_ylabel("CTE [cm]"); ax[1].set_ylabel("HE [deg]"); ax[2].set_ylabel("δ terkirim [deg]"); ax[2].set_xlabel("t sejak start [s]")
ax[3].set_ylabel("amplitudo δ [deg]"); ax[3].set_xlabel("frekuensi [Hz]"); ax[3].axvline(1,ls="--",c="k",lw=.8)
ax[0].legend(fontsize=8,loc="upper left")
for a in ax: a.grid(alpha=.3)
fig.suptitle("Mobil nyata 9 Des 2026, 0–9.5 s pertama (lurus + belokan pertama)")
fig.tight_layout(); fig.savefig("/mnt/user-data/outputs/analisis_car_runs/perbandingan_R2.png",dpi=130)
