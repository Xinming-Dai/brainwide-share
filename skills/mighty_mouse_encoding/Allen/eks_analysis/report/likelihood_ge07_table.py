import sys, pandas as pd, numpy as np, pyarrow.parquet as pq
L="/Users/dai/Documents/Phd/Research/brainwide_project/code/data"
eids=open(f"{L}/allen_vbn_mm_preds/eids.txt").read().split()
rows=[]
for cam in ["side-crop","face"]:
    for e in eids:
        eks=pd.read_parquet(f"{L}/allen_vbn_mm_eks/eks_default/{cam}/{e}.pqt", columns=[c for c in pq.ParquetFile(f"{L}/allen_vbn_mm_eks/eks_default/{cam}/{e}.pqt").schema_arrow.names if c.endswith("_likelihood")])
        kps=[c[:-11] for c in eks.columns]
        raw=pd.read_parquet(f"{L}/allen_vbn_mm_preds/merged/{cam}/draw0/{e}.pqt", columns=[f"{k}_likelihood" for k in kps])
        for k in kps:
            r=raw[f"{k}_likelihood"].to_numpy(); m=eks[f"{k}_likelihood"].to_numpy()
            rows.append(dict(camera=cam,session=e,keypoint=k,ge07_draw0=(r>=0.7).mean(),ge07_seedmean=(m>=0.7).mean(),lik_mean=m.mean(),
                             never_draw0=not (r>=0.7).any(), never_seedmean=not (m>=0.7).any()))
df=pd.DataFrame(rows); df.to_csv("skills/mighty_mouse_encoding/Allen/eks_analysis/report/likelihood_ge07_by_keypoint.csv",index=False)
pd.set_option("display.width",220); pd.set_option("display.max_rows",200)
for cam,g in df.groupby("camera"):
    a=g.groupby("keypoint",sort=False).agg(ge07_draw0_med=("ge07_draw0","median"),ge07_draw0_min=("ge07_draw0","min"),ge07_seedmean_med=("ge07_seedmean","median"),ge07_seedmean_min=("ge07_seedmean","min"),lik_mean_med=("lik_mean","median"),n_never_draw0=("never_draw0","sum"),n_never_seedmean=("never_seedmean","sum"))
    print("==",cam); print(a[(a.ge07_draw0_med<0.9)|(a.ge07_seedmean_med<0.9)|(a.n_never_draw0>0)|(a.n_never_seedmean>0)].round(3).to_string())
    print("overall: median over kp-sessions of (frac>=0.7 draw0 - seedmean) =", (g.ge07_draw0-g.ge07_seedmean).median().round(4), " mean", (g.ge07_draw0-g.ge07_seedmean).mean().round(4))
