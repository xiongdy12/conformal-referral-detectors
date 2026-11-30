"""Per-grade coverage of ordinal grade sets with and without temperature scaling.
Usage: python analysis_ts_sets.py RESULTS PATIENTS"""
import sys,types,importlib.util,glob,os,re,csv,numpy as np
spec=importlib.util.spec_from_file_location("c",os.path.join(os.path.dirname(os.path.abspath(__file__)),"ordinal_icdas","conformal.py")); c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
from scipy.optimize import minimize_scalar
stem=lambda s: os.path.splitext(os.path.basename(str(s)))[0]
pmap={stem(r["image"]):r["patient"] for r in csv.DictReader(open(sys.argv[2]))}
def temper(d,T):
    z=np.log(np.clip(d,1e-12,1))/T; z-=z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def nll(d,y): return -np.mean(np.log(np.clip(d[np.arange(len(y)),y],1e-12,1)))
rng=np.random.default_rng(0); out={}
for cfg in ["effb0_flat_hard","effb0_ordinal_soft","relan_flat_hard","relan_ordinal_soft","effb0_flat_soft","relan_flat_soft"]:
    res={"raw":[], "ts":[]}
    for f in sorted(glob.glob(os.path.join(sys.argv[1], f"{cfg}_s?", "cache.npz"))):
        C=dict(np.load(f)); P=C["les_p"].astype(float); d=P/P.sum(1,keepdims=True); y=C["les_gt"].astype(int)
        pats=np.unique([pmap[stem(n)] for n in C["img_name"]]); ip=np.array([np.searchsorted(pats,pmap[stem(n)]) for n in C["img_name"]]); lp=ip[C["les_img"].astype(int)]
        for _ in range(200):
            m=np.zeros(len(pats),bool); m[rng.permutation(len(pats))[:len(pats)//2]]=True; cal=m[lp]
            T=np.exp(minimize_scalar(lambda lt: nll(temper(d[cal],np.exp(lt)),y[cal]),bounds=(np.log(.1),np.log(10)),method="bounded").x)
            for k,dd in (("raw",d),("ts",temper(d,T))):
                S=c.all_scores(dd,"ordinal"); q=c.calibrate_sets(S[cal],y[cal],0.1,"ordinal",7); sets=c.predict_sets(S[~cal],q)
                yt=y[~cal]; cov=sets[np.arange(len(yt)),yt]
                res[k].append([cov[yt==g].mean() for g in range(7)]+[sets.sum(1).mean()])
    for k,v in res.items():
        v=np.array(v).mean(0); print(f"{cfg:20s} {k:3s} perclass={np.round(v[:7],3)} worst={v[:7].min():.3f} size={v[7]:.2f}")
