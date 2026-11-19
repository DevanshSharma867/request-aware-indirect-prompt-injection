"""Sanity checks, not in plan v2. Re-score the val rows changed by masking the LLMail challenge strings with every
finished M1-M3 seed (final checkpoint), keep the run's own scores for unchanged rows, AUROC before/after.
Reads ~/raipi (code at f58e57f, results) and checkpoints; writes only to argv[2].
On the cluster, from ~/raipi_sanity holding this file, sanity_rescore.sbatch and val_masked_changed.parquet
(written by sanity_local.py):  sbatch --dependency=afterany:<M3 array job> sanity_rescore.sbatch
"""
import json, sys
from pathlib import Path
import pandas as pd, torch
RAIPI = Path.home() / 'raipi'; sys.path.insert(0, str(RAIPI / 'src'))
from raipi.metrics import auroc
from raipi.stage1 import data as D
from raipi.stage1.encode import encode_rows
from raipi.stage1.model import SPECS, load_model, load_tokenizer
from raipi.stage1.score import score_rows
changed = pd.read_parquet(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
CK = Path('/scratch/csisnlp_18/raipi_ckpt'); dev = torch.device('cuda')
va = D.load_set('val'); vm = va.set_index('row_key').loc[changed.row_key].reset_index().assign(text=changed.text.values)
res = {}
for run in sorted((RAIPI / 'results/stage1').glob('M[1-3]_seed*')):
    if not (run / 'finished.json').exists() or not (CK / run.name / 'final').exists(): continue
    m = run.name.split('_')[0]; spec = SPECS[m]; tok = load_tokenizer(spec)
    model = load_model(spec, path=str(CK / run.name / 'final')).to(dev)
    sc = score_rows(model, encode_rows(vm, tok, spec), spec, tok, {'M1': 8192, 'M2': 8192, 'M3': 16384}[m], 'fp32', dev)
    base = pd.read_parquet(run / 'scores/val.parquet')
    new = base.set_index('row_key').score.copy(); new.loc[sc.row_key.values] = sc.score.values
    y = base.label.astype(int).to_numpy()
    res[run.name] = {'before': auroc(y, base.score.to_numpy()), 'after_mask': auroc(y, new.loc[base.row_key].to_numpy()),
                     'n_rescored': int(len(sc))}
    print(run.name, res[run.name], flush=True)
    del model; torch.cuda.empty_cache()
(out / 'rescore.json').write_text(json.dumps(res, indent=1))
