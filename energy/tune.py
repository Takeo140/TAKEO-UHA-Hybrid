import time, torch
from model import DCEGenerative, DCEPhysical, count_params
from train import load_corpus, train_language, val_loss, windows, train_physical, rmse
import numpy as np

chars, tr, va = load_corpus()
for name, kw, lr in [("3L_dc64", dict(layers=3), 2e-3),
                     ("3L_dc96", dict(layers=3, d_complex=96), 2e-3),
                     ("3L_dc96_lr3", dict(layers=3, d_complex=96), 3e-3)]:
    m = DCEGenerative(len(chars), **kw); t0=time.time()
    train_language(m, tr, steps=1200, lr=lr)
    print(name, "params", count_params(m), "macs", m.macs_per_token(),
          "val", round(val_loss(m, va),4), "sec", round(time.time()-t0), flush=True)

Xtr,Ytr,_=windows(42,1200); Xte,Yte,_=windows(999,250)
mu,sd=Xtr.reshape(-1,4).mean(0),Xtr.reshape(-1,4).std(0)+1e-6
for name, kw in [("phys_3L_dc96", dict(layers=3, d_complex=96)),
                 ("phys_4L_dc96", dict(layers=4, d_complex=96))]:
    m=DCEPhysical(**kw); t0=time.time()
    train_physical(m,(Xtr-mu)/sd,(Ytr-mu)/sd,steps=900)
    print(name,"params",count_params(m),"macs",m.macs_per_window_token(),
          "rmse",round(rmse(m,(Xte-mu)/sd,(Yte-mu)/sd),6),"sec",round(time.time()-t0),flush=True)
