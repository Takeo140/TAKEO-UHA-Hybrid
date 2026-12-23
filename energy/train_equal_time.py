"""Equal wall-clock training budget: DCE trains ~3-4x more steps in the
time the Transformer baseline took. Updates metrics.json."""
import json, time
import numpy as np, torch
from model import DCEPhysical, DCEGenerative, count_params
from train import windows, train_physical, rmse, load_corpus, train_language, val_loss

m = json.load(open("metrics.json"))
Xtr, Ytr, _ = windows(42, 1200); Xte, Yte, _ = windows(999, 250)
mu, sd = Xtr.reshape(-1,4).mean(0), Xtr.reshape(-1,4).std(0)+1e-6
model = DCEPhysical(); t0=time.time()
train_physical(model, (Xtr-mu)/sd, (Ytr-mu)/sd, steps=1800)
m["physical"]["dce_equal_time"] = {
    "steps": 1800, "train_sec": round(time.time()-t0,1),
    "test_rmse": rmse(model, (Xte-mu)/sd, (Yte-mu)/sd)}
torch.save(model.state_dict(), "physical_dce.pt")
print(m["physical"]["dce_equal_time"], flush=True)

chars, tr, va = load_corpus()
model = DCEGenerative(len(chars)); t0=time.time()
train_language(model, tr, steps=3200)
m["generative"]["dce_equal_time"] = {
    "steps": 3200, "train_sec": round(time.time()-t0,1),
    "val_loss": round(val_loss(model, va),4)}
torch.save(model.state_dict(), "generative_dce.pt")
stoi={c:i for i,c in enumerate(chars)}
ids = model.generate([stoi[c] for c in "The music"], length=200, temperature=0.7, seed=1)
m["generative"]["dce_sample"] = "".join(chars[i] for i in ids)
print(m["generative"]["dce_equal_time"]); print(m["generative"]["dce_sample"])
json.dump(m, open("metrics.json","w"), indent=2)
