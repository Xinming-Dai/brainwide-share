"""Model-level leakage test: with lfp_exclude_target, perturbing the target's
withheld LFP channels must not change that target's prediction (eval, LOO)."""
import sys, torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from torch.utils.data import DataLoader, Subset
from src.utils.build import build_model, read_regions, register_calibration_from_train, register_input_stats_from_train
from src.data.dataset import BaseDataset
from src.data.collate import custom_collate_fn, prepare_model_input, to_device

eid = "4a45c8ba-db6f-4f11-9403-56e06a33dfa4"
streams = ["spikes", "lfp_voltage_probe0", "lfp_voltage_probe1"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with initialize_config_dir(config_dir="/u/yzhang39/brainwide/configs", version_base=None):
    cfg = compose("config", overrides=[
        f"session_id={eid}", "data_path=/work/hdd/bfsx/yzhang39/brainwide",
        f"data_streams=[{','.join(streams)}]", "model=single_session",
        "model.region_target_max=4", "model.spike_context=false",
        "model.lfp_tokens=region", "model.lfp_exclude_target=true",
        "model.lfp_exclude_buffer_um=200",
        # zero-init would make every output constant and the test vacuous
        "model.region_tokenizer.zero_init_readout=false",
    ])
with open_dict(cfg):
    cfg.trainer.data.streams = streams
m = build_model(cfg, streams, dev, region_list=read_regions())
register_calibration_from_train(model=m, data_path=cfg.data_path, session_ids=[eid],
                                calib_batch_size=8, max_time_len=60)
register_input_stats_from_train(m, cfg, [eid], max_trials=64)
m.to(dev).eval()
ds = BaseDataset(cfg.data_path, [f"train_{eid}"], streams, cfg.trainer.data)
dl = DataLoader(Subset(ds, list(range(0, len(ds), 300))[:4]), batch_size=4,
                collate_fn=lambda b: custom_collate_fn(b, 60, 2048, -1.0))
batch = to_device(next(iter(dl)), dev)
regions = sorted(set(batch["cluster_regions"][0]) & set(m.region_embedding.region_list))
tok = m.lfp_tokenizer
inp = ["lfp_voltage_probe0", "lfp_voltage_probe1"]
fail = 0
with torch.no_grad():
    for r in regions:
        ctx = [x for x in regions if x != r]
        ex = tok.exclusion_mask(eid, [r]).to(dev)
        o1 = m(prepare_model_input(batch), input_mods=inp, target_mods=[r], context_mods=ctx).mod_preds[r]
        b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        b2["lfp_voltage_probe0"][..., ex[:96]] += 50.0
        b2["lfp_voltage_probe1"][..., ex[96:]] += 50.0
        o2 = m(prepare_model_input(b2), input_mods=inp, target_mods=[r], context_mods=ctx).mod_preds[r]
        # control: perturbing a KEPT channel must change the prediction
        b3 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        kept = (~ex).nonzero().flatten()
        c = int(kept[0]); key = "lfp_voltage_probe0" if c < 96 else "lfp_voltage_probe1"
        b3[key][..., c % 96] += 50.0
        o3 = m(prepare_model_input(b3), input_mods=inp, target_mods=[r], context_mods=ctx).mod_preds[r]
        same, ctrl = torch.equal(o1, o2), not torch.equal(o1, o3)
        fail += (not same) or (not ctrl)
        print(f"{r:6s} withheld {int(ex.sum()):3d} ch | perturb withheld -> identical: {same} | perturb kept -> changes: {ctrl}")
print("RESULT:", "PASS" if fail == 0 else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
