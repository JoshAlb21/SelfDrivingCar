"""Freeze development-selected checkpoints; evaluate on previously unseen start seeds."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from rl_sd_car.benchmark import ALGORITHMS, DEV_SEEDS, TEST_SEEDS, evaluate_policy, rank, atomic_json
from rl_sd_car.envs.sd_car_env import reference_action

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(args):
    torch.set_num_threads(1)
    runs = Path(args.runs)
    out = Path(args.out); out.mkdir(exist_ok=True,parents=True)
    records = []
    for p in sorted(runs.rglob("done.json")):
        d=p.parent
        if not (d/"best_dev.json").exists():continue
        cfg=json.loads((d/"config.json").read_text())
        best=json.loads((d/"best_dev.json").read_text())
        record={"run":str(d.relative_to(runs)), "algo":cfg["algo"],"seed":cfg["seed"],
                "budget":json.loads(p.read_text())["total_steps"],"selected_step":best["step"],
                "dev":{k:v for k,v in best.items() if k not in ("rows","trajectories")},
                "checkpoint":str(d/"best.zip"),"sha256":sha(d/"best.zip")}
        records.append(record)
    assert records
    # Declare all candidates and the ranking before examining any held-out result.
    champ=max(records,key=lambda r:rank(r["dev"]))
    discrete=max((r for r in records if r["algo"] in ("dqn","qrdqn")),key=lambda r:rank(r["dev"]))
    continuous=max((r for r in records if r["algo"] not in ("dqn","qrdqn")),key=lambda r:rank(r["dev"]))
    selection={"criterion":"dev success rate, then dev mean lap fraction, then dev return",
               "champion":champ["run"], "best_discrete":discrete["run"],"best_continuous":continuous["run"],
               "records":records, "dev_seeds":DEV_SEEDS,"test_seeds":TEST_SEEDS}
    atomic_json(out/"selection.json",selection)
    print("FROZEN SELECTION",champ["run"],discrete["run"],continuous["run"],flush=True)
    rows=[]
    for r in records:
        checkpoint=Path(r["checkpoint"])
        assert sha(checkpoint)==r["sha256"]
        model=ALGORITHMS[r["algo"]].load(checkpoint,device="cpu")
        assert int(model.num_timesteps)==r["selected_step"]
        policy=lambda obs,_:model.predict(obs,deterministic=True)[0]
        replay=evaluate_policy(policy,r["algo"],DEV_SEEDS)
        for k in ("success_rate","mean_lap_fraction","mean_return"):
            assert np.isclose(replay[k],r["dev"][k],atol=1e-6),(r["run"],k,replay[k],r["dev"][k])
        test=evaluate_policy(policy,r["algo"],TEST_SEEDS,trace=r["run"] in [champ["run"],continuous["run"],discrete["run"]])
        row={**r,"test":test}
        rows.append(row)
        f=out/(r["run"].replace("/","__")+".json")
        atomic_json(f,row)
        print(r["run"],"dev",r["dev"]["success_rate"],"test",test["success_rate"],"progress",test["mean_lap_fraction"],"return",test["mean_return"],flush=True)
    baselines={}
    for mode,algo in [("discrete","dqn"),("continuous","sac")]:
        random=evaluate_policy(lambda obs,env:env.action_space.sample(),algo,TEST_SEEDS)
        expert=evaluate_policy(lambda obs,env:reference_action(env),algo,TEST_SEEDS)
        baselines["random_"+mode]=random
        baselines["pure_pursuit_"+mode]=expert
        print("baseline",mode,"random",random["success_rate"],"pure pursuit",expert["success_rate"],flush=True)
    atomic_json(out/"results.json",{"selection":selection,"runs":rows,"baselines":baselines})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runs",default="runs");p.add_argument("--out",default="runs/evaluation");run(p.parse_args())
