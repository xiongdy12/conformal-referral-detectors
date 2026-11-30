"""Patient-level referral (any view >= grade): fixed vs naive vs conformal vs PAC.
Usage: python analysis_patient.py results ~/icdas_patient_split/patients.csv results/extra"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, glob, os, re, csv, math
from scipy.stats import beta
NAME=re.compile(r"^(?P<v>.+)_(?P<h>flat|ordinal)_(?P<l>hard|soft)_s\d+$")
stem=lambda s: os.path.splitext(os.path.basename(str(s)))[0]
pmap={stem(r["image"]):r["patient"] for r in csv.DictReader(open(sys.argv[2]))}
def kconf(n,a): return math.floor(a*(n+1))
def kpac(n,a,d):
    ks=np.arange(1,n+1); ok=beta.sf(a,ks,n-ks+1)<=d
    return int(ks[ok].max()) if ok.any() else 0
def lam(pos,k): return -np.inf if k<1 else np.sort(pos)[k-1]
G={}
for f in sorted(glob.glob(os.path.join(sys.argv[1],"*","cache.npz"))):
    m=NAME.match(os.path.basename(os.path.dirname(f)))
    if m: G.setdefault((m["v"],m["h"],m["l"]),[]).append(dict(np.load(f)))
a=0.1; d=0.1; R=500; rng=np.random.default_rng(0)
first=next(iter(G.values()))[0]
pats=np.unique([pmap[stem(n)] for n in first["img_name"]]); P=len(pats)
splits=[rng.permutation(P)[:P//2] for _ in range(R)]
print("patients",P)
rows=[]
for g,(col,grade) in {"D5":(2,5),"D3":(1,3)}.items():
  for key,cs in sorted(G.items()):
    acc={m:{"se":[],"sp":[]} for m in ("fixed","naive","conformal","pac")}
    for c in cs:
        ip=np.array([np.searchsorted(pats,pmap[stem(n)]) for n in c["img_name"]])
        s=np.full(P,0.0); np.maximum.at(s,ip,c["img_score"][:,col])
        lab=np.zeros(P,bool); np.logical_or.at(lab,ip,c["img_maxgt"]>=grade)
        fx=np.zeros(P,bool); np.logical_or.at(fx,ip,c["img_fixed"]>=grade)
        for sp in splits:
            cal=np.zeros(P,bool); cal[sp]=True
            pos=s[cal&lab]; n=len(pos)
            L={"naive":np.quantile(pos,a) if n else -np.inf,"conformal":lam(pos,kconf(n,a)),"pac":lam(pos,kpac(n,a,d))}
            t=~cal
            for mth,l in L.items():
                pr=s[t]>=l; acc[mth]["se"].append(pr[lab[t]].mean()); acc[mth]["sp"].append((~pr[~lab[t]]).mean())
            pr=fx[t]; acc["fixed"]["se"].append(pr[lab[t]].mean()); acc["fixed"]["sp"].append((~pr[~lab[t]]).mean())
    for mth,v in acc.items():
        se=np.array(v["se"]); rows.append([g,*key,mth,f"{se.mean():.3f}",f"{(se<1-a).mean():.3f}",f"{np.nanmean(v['sp']):.3f}"])
    if g=="D5": npos=lab.sum()
print("positive patients D5:",npos)
with open(os.path.join(sys.argv[3],"patient_level.csv"),"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["target","variant","head","labels","method","sens","P(sens<0.9)","spec"]); w.writerows(rows)
for r in rows:
    if r[1]=="effb0" and r[2]=="ordinal" and r[3]=="soft" or (r[1]=="relan" and r[2]=="flat" and r[3]=="hard"): print(r)
