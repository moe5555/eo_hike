"""e17 curious against Null: per-walk readout for predictions 211-215. Usage: python -m analysis.e17.compare RUN [RUN ...] (run names under runs/landsat1/)."""
import pandas as pd, numpy as np, sys
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d)); return 6371*2*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
def stripe(df): return (df[[k for k in df.columns if k.startswith('stripe_') or k.startswith('q_stripe_')]].max(axis=1)>0.05)
for run in sys.argv[1:]:
    s=pd.read_parquet(f'runs/landsat1/{run}/steps.parquet'); c=pd.read_parquet(f'runs/landsat1/{run}/candidates.parquet')
    s=s.sort_values('step')
    quirky=(s.q_fill>0.5)|(s.q_cloud>0.5)|(s.q_night.astype(bool))
    q10=int(quirky.iloc[:10].sum())
    ch=c[c.chosen]; late=c[c.step>=s.step.iloc[10]]
    cl=late[late.chosen].cloud.mean()-late.cloud.mean()
    st=stripe(late[late.chosen]).mean()-stripe(late).mean()
    fi=late[late.chosen].fill.mean()-late.fill.mean()
    # dwelling: consecutive area centres within 600 km
    d=hav(s.area_lat.values[:-1],s.area_lon.values[:-1],s.area_lat.values[1:],s.area_lon.values[1:])
    near=(d<600); share=near.mean()
    run_,best=1,1
    for x in near:
        run_=run_+1 if x else 1; best=max(best,run_)
    ant=int((s.area_lat<-60).sum())
    boxes=len(set(zip((s.area_lat//30).astype(int),(s.area_lon//30).astype(int))))
    nov=s.area_novelty.values; drop=nov[40:50].mean()-nov[:10].mean()
    tq=quirky.mean(); oq=((c.fill>0.5)|(c.cloud>0.5)|c.night.astype(bool)).mean()
    print(f'{run:32s} quirky1-10 {q10:2d}  quirky taken {tq:.2f} offered {oq:.2f}  cloud T-O(11+) {cl:+.3f}  stripe T-O {st:+.3f}  fill T-O {fi:+.3f}  near600 {share:.2f} longest {best:2d}  medjump {np.median(d):5.0f}km  ant {ant:2d}  boxes {boxes:2d}  nov {nov.mean():+.2f} drop {drop:+.2f}  Irank med {(s.I_rank.median() if 'I_rank' in s else float('nan')):.0f}')
