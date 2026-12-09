import csv, glob, numpy as np
T0,T1=0.5,9.0
res={}
for d in sorted(glob.glob("*_R*")):
    r=[x for x in csv.DictReader(open(d+"/log.csv")) if x["armed"]=="1"]
    if not any(float(x["v_cmd_mps"])>0 for x in r): continue
    t0=float(r[0]["t"]); w=[x for x in r if T0<=float(x["t"])-t0<=T1]
    g=lambda k: np.array([float(x[k]) for x in w])
    lk=g("has_lock")==1; cte=g("cte_m"); he=g("he_rad"); dc=np.degrees(g("delta_cmd_rad")); ds=np.degrees(g("delta_sent_rad")); dt=g("dt")
    if lk.mean()<0.9: continue
    L=lk[1:]&lk[:-1]
    ddc=np.diff(dc)[L]; dhe=np.degrees(np.diff(he))[L]; dcte=100*np.diff(cte)[L]
    X=np.c_[dhe,dcte]; coef,*_=np.linalg.lstsq(X,ddc,rcond=None)
    pred=X@coef; r2=1-((ddc-pred)**2).sum()/((ddc-ddc.mean())**2).sum()
    rate=np.abs(np.diff(ds))/dt[1:]
    st=np.diff(ds); st=st[np.abs(st)>0.3]; rev=(np.sign(st[1:])!=np.sign(st[:-1])).sum()/(T1-T0)
    x=ds-ds.mean(); f=np.fft.rfftfreq(len(x),np.median(dt)); P=np.abs(np.fft.rfft(x))**2; hf=P[f>1].sum()/P[f>0].sum()
    name=d.split('_v0.3_')[-1]
    res.setdefault(name.split('_',1)[1],[]).append((d[:15],lk.mean(),100*np.sqrt(np.mean(cte[lk]**2)),np.degrees(np.sqrt(np.mean(he[lk]**2))),np.sqrt(np.mean(ds**2)),rate.mean(),rev,100*hf,np.std(dhe),np.std(dcte),coef[0],coef[1],np.std(ddc),r2))
print("window 0.5-9 s after start (lurus + belokan pertama), hanya run lock>=90%")
print("run              lock  CTErms HErms  drms  rate  rev/s HF%  sd_dHE sd_dCTE | dd/dHE dd/dCTE[deg/cm] sd_ddelta R2")
for k,v in res.items():
    print("--",k)
    for z in v: print(f"{z[0]} {100*z[1]:5.1f} {z[2]:5.1f} {z[3]:5.1f} {z[4]:5.1f} {z[5]:5.1f} {z[6]:5.1f} {z[7]:4.1f} {z[8]:5.2f} {z[9]:5.2f} | {z[10]:5.2f} {z[11]:5.2f} {z[12]:5.2f} {z[13]:4.2f}")
