"""Open-loop rollout. The same observed-window readout is used for all modes in a family."""
import json
from pathlib import Path
import torch
from base import emit, digest
from common import load_state
from forecast import make_data, rmse
from previous import score
from experiments.physical.main import models, ridge
from study import MODES, head_for, single, states, next_z

ROOT = "/runs/019-021/run-019-021-GOifN299"


def fixed_head(seed, name, mode, sha):
    state = load_state(f"{ROOT}/{seed}-{name}-{mode}.pt", sha)
    assert (state["seed"],state["name"],state["mode"]) == (seed,name,mode)
    head = head_for(mode).eval()
    head.load_state_dict(state["head"])
    return head,state["mu"].cuda(),state["scale"].cuda(),state["step_scale"]


def decoder(net, data, separate):
    x,y,p,q,_ = data
    a,b = states(net,x,y,separate)
    return ridge(torch.cat((a[:,:32],b[:,:32])),torch.cat((p,q)))


def predict(x, net, decode, mode, settings):
    head,mu,scale,step_scale = settings
    if mode in ("split","masked"):
        now = single(net,x[:,1])
        z = torch.cat((now,now-single(net,x[:,0])),1)
    else:
        z = net(x)
    hold = decode(z[:,:32])
    a = (z-mu)/scale
    out = []
    for _ in range(3):
        a = next_z(head,a,mode,step_scale)
        out.append(decode((a*scale+mu)[:,:32]))
    return hold, out


def metrics(hold, preds, future):
    result = {}
    for k,(pred,truth) in enumerate(zip(preds,future),1):
        a,b = pred.chunk(2)
        l,r = truth.chunk(2)
        result[f"pred{k}"] = rmse(pred,truth)
        result[f"hold{k}"] = rmse(hold,truth)
        mid = ((a+b)-(l+r))/2
        motion = ((a-b)-(l-r))/2
        center_mse = mid.square().sum(1).mean()
        motion_mse = motion.square().sum(1).mean()
        torch.testing.assert_close(center_mse+motion_mse, (pred-truth).square().sum(1).mean())
        result[f"center{k}"] = float(center_mse)
        result[f"motion{k}"] = float(motion_mse)
        result[f"branch{k}"] = score((a-b)/2,(l-r)/2)
    return result


def constant(seed, split=91):
    x,_,p,_,v = make_data(seed,split)
    return {"constant":(x,[p+k*v for k in (1,2,3)])}


@torch.no_grad()
def run(stage):
    manifest = { (r["seed"],r["name"],r["mode"]):r["sha256"] for r in
                 map(json.loads,Path("experiments/motion/019-021.jsonl").read_text().splitlines())
                 if r["status"] == "done"}
    assert len(manifest) == 150
    for seed,name,net,_ in models():
        fit = make_data(seed,93 if stage == "022b" else 90)
        if stage in ("022","022b"):
            tests = constant(seed,94 if stage == "022b" else 91)
        else:
            from physics import scenarios
            tests = scenarios(seed)
        fit_hash = digest(fit[0])
        for separate in (False,True):
            decode = decoder(net,fit,separate)
            for mode in (MODES[4:] if separate else MODES[:4]):
                settings = fixed_head(seed,name,mode,manifest[seed,name,mode])
                for env,(x,future) in tests.items():
                    hold, preds = predict(x,net,decode,mode,settings)
                    if mode == "masked":
                        for pred in preds:
                            torch.testing.assert_close(*pred.chunk(2))
                    emit(status="done",seed=seed,name=name,mode=mode,env=env,
                         fit=fit_hash,test=digest(x),**metrics(hold,preds,future))
