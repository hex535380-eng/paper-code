"""Quick pretrain-size scaling curve (for answering 'is 20000 enough?').

Same char-GPT config, fixed GuacaMol holdout, vary pretraining size.
Reports holdout token NLL + sampled validity/uniqueness.
"""
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from multigen.common import load_smiles, seed_all
from multigen.neural import Tokens, SmilesData, TransformerLM, sample_ar
from torch.utils.data import DataLoader

ROOT = Path("/home/user/.doubao/agent_mode/workspace/.sessions/38446006727676674/attachments/capr_extract/CAPR_MultiGenerator_Case1_Validation_v4")
MAXLEN = 60
EPOCHS = 2
BATCH = 64
DIM, HEADS, LAYERS = 128, 4, 3   # reduced config for a fast scaling curve
HOLDOUT_N = 1500
NSAMPLE = 40
SIZES = [0, 2000, 10000, 40000]

def main():
    seed_all(7)
    guac = load_smiles(str(ROOT / "external/RNN_generation/data/guacamol_train.csv"))
    guac = [s for s in guac if 1 < len(s) <= MAXLEN - 2]
    random.seed(7)
    random.shuffle(guac)
    holdout = guac[:HOLDOUT_N]
    pool = guac[HOLDOUT_N:]
    domain = [s for s in load_smiles(str(ROOT / "external/RNN_generation/data/emsmiles.csv"))
              if 1 < len(s) <= MAXLEN - 2]

    results = []
    for size in SIZES:
        seed_all(42)
        train = domain if size == 0 else (pool[:size] + domain)
        tok = Tokens(train)
        ds = SmilesData(train, tok, MAXLEN)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True)
        model = TransformerLM(len(tok.chars), dim=DIM, heads=HEADS, layers=LAYERS, maxlen=MAXLEN)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        for ep in range(EPOCHS):
            model.train()
            for x in dl:
                opt.zero_grad()
                logits = model(x[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, len(tok.chars)),
                                       x[:, 1:].reshape(-1), ignore_index=0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        # Holdout NLL (tokens present in vocab; skip unknown chars).
        model.eval()
        nll_sum, ntok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(holdout), 128):
                chunk = holdout[i:i + 128]
                xs = torch.tensor([tok.encode(s, MAXLEN) for s in chunk])
                if any(c not in tok.stoi for s in chunk for c in s):
                    continue
                logits = model(xs[:, :-1])
                ll = F.log_softmax(logits, -1)
                tgt = xs[:, 1:]
                mask = (tgt != 0).float()
                nll = -(ll.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask).sum().item()
                nll_sum += nll
                ntok += int(mask.sum().item())
        holdout_nll = (nll_sum / ntok) if ntok else None
        # Sampled validity / uniqueness
        from rdkit import Chem
        smis = sample_ar(model, tok, NSAMPLE, MAXLEN, "cpu", 1.0, 0)
        can = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                can.append(Chem.MolToSmiles(m, canonical=True))
        validity = len(can) / NSAMPLE
        uniqueness = len(set(can)) / max(1, len(can))
        rec = {"pretrain_size": size, "holdout_nll": (round(holdout_nll, 4) if holdout_nll is not None else None),
               "validity": round(validity, 4), "uniqueness": round(uniqueness, 4)}
        results.append(rec)
        print(rec, flush=True)
    (ROOT / "pretrain_curve_results.json").write_text(json.dumps(results))

if __name__ == "__main__":
    main()
