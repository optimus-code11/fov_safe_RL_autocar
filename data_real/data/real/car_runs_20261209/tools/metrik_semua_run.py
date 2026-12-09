import csv, glob, math, numpy as np, sys
def load(d):
    r=list(csv.DictReader(open(d+"/log.csv")))
    return r
def stanley(cte,he,v,k=1.0,ks=0.1,hg=1.0):
    return hg*he+np.arctan2(k*cte,ks+v)
out=[]
for d in sorted(glob.glob("*_R*")):
    r=load(d)
    a=[x for x in r if x["armed"]=="1"]
    if len(a)<20: continue
    mv=[i for i,x in enumerate(a) if float(x["v_cmd_mps"])>0]
    if not mv: print(d,"no motion"); continue
    a=a[:mv[-1]+1]
    g=lambda k: np.array([float(x[k]) if x[k]!='' else np.nan for x in a])
    lock=g("has_lock")==1; cte=g("cte_m"); he=g("he_rad"); dc=g("delta_cmd_rad"); ds=g("delta_sent_rad"); dt=g("dt"); v=g("v_cmd_mps"); nd=g("n_dashes")
    T=dt.sum()
    fs=1/np.median(dt)
    x=np.degrees(ds-ds.mean()); w=np.hanning(len(x)); amp=2*np.abs(np.fft.rfft(x*w))/w.sum(); f=np.fft.rfftfreq(len(x),1/fs)
    m=f>1; osc=amp[m].max(); fo=f[m][amp[m].argmax()]
    # power fraction above 1 Hz
    P=np.abs(np.fft.rfft(x))**2; hf=P[f>1].sum()/P[f>0].sum()
    rate=np.degrees(np.abs(np.diff(ds))/dt[1:])
    # direction reversals of steering per second (|step|>0.5deg)
    st=np.diff(np.degrees(ds)); st=st[np.abs(st)>0.5]; rev=(np.sign(st[1:])!=np.sign(st[:-1])).sum()/T
    # input noise: frame-to-frame jitter of HE and CTE when locked consecutively
    L=lock[1:]&lock[:-1]
    dhe=np.degrees(np.diff(he))[L]; dcte=100*np.diff(cte)[L]
    # stanley-equivalent on same inputs
    sd=np.degrees(stanley(cte,he,0.11))[lock]
    dcl=np.degrees(dc)[lock]
    gain=np.polyfit(sd,dcl,1)[0] if lock.sum()>10 else np.nan
    corr=np.corrcoef(sd,dcl)[0,1]
    lat=g("latency_ms"); 
    out.append(d)
    print(f"{d[:15]} {d.split('_v0.3_')[-1]:13s} T{T:5.1f} lock{100*lock.mean():5.1f} CTErms{100*np.sqrt(np.mean(cte[lock]**2)):4.1f} max{100*np.abs(cte[lock]).max():4.1f} HErms{np.degrees(np.sqrt(np.mean(he[lock]**2))):5.1f} |d|max{np.degrees(np.abs(ds).max()):5.1f} osc{osc:4.1f}@{fo:3.1f} HF{100*hf:4.1f}% rate{rate.mean():5.1f} rev/s{rev:4.1f} dHEstd{dhe.std():4.1f} dCTEstd{dcte.std():4.2f} gain_vs_st{gain:4.2f} r{corr:4.2f} dt95 {1000*np.percentile(dt,95):4.0f}ms")
