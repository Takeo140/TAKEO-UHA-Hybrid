"""Final best configs (tuned): physical 2L/dc64 long training;
generative 3L/dc96 lr3e-3 long training. Inference MACs unchanged by
training length. Updates metrics.json 'final' section + weights."""
import json, time
import numpy as np, torch
from model import DCEPhysical, DCEGenerative, count_params
from train import windows, train_physical, rmse, load_corpus, train_language, val_loss, bench

m = json.load(open("metrics.json")); final = {}
Xtr,Ytr,_=windows(42,1200); Xte,Yte,_=windows(999,250)
mu,sd=Xtr.reshape(-1,4).mean(0),Xtr.reshape(-1,4).std(0)+1e-6
model=DCEPhysical(); t0=time.time()
train_physical(model,(Xtr-mu)/sd,(Ytr-mu)/sd,steps=3600)
model.eval(); xb=torch.tensor(((Xte-mu)/sd)[:32])
with torch.no_grad(): lat=bench(lambda: model(xb))
final["physical"]={"config":"2 layers, d_complex=64","params":count_params(model),
  "macs_per_token_ctx16":int(model.macs_per_window_token()),
  "test_rmse":rmse(model,(Xte-mu)/sd,(Yte-mu)/sd),
  "train_steps":3600,"train_sec":round(time.time()-t0,1),
  "latency_ms_batch32":round(lat,3)}
torch.save(model.state_dict(),"physical_dce.pt"); print(final["physical"],flush=True)

chars,tr,va=load_corpus()
model=DCEGenerative(len(chars),layers=3,d_complex=96); t0=time.time()
train_language(model,tr,steps=6000,lr=3e-3)
model.eval(); xb=torch.randint(len(chars),(32,64))
with torch.no_grad(): lat=bench(lambda: model(xb))
final["generative"]={"config":"3 layers, d_complex=96, lr=3e-3","params":count_params(model),
  "macs_per_token_ctx64":int(model.macs_per_token()),
  "val_loss":round(val_loss(model,va),4),
  "train_steps":6000,"train_sec":round(time.time()-t0,1),
  "latency_ms_batch32_seq64":round(lat,3)}
torch.save(model.state_dict(),"generative_dce.pt")
stoi={c:i for i,c in enumerate(chars)}
ids=model.generate([stoi[c] for c in "The music"],length=200,temperature=0.7,seed=1)
final["generative"]["sample"]="".join(chars[i] for i in ids)
print(final["generative"],flush=True)
m["final"]=final
json.dump(m,open("metrics.json","w"),indent=2)
