import numpy as np
from multigen.benchmark import evaluate_generated, internal_diversity
from multigen.neural import SeqVAE
import torch


def test_generation_metric_denominator_and_duplicates():
    m=evaluate_generated(["CCO","CCO","not_a_smiles",""],train_smiles=["CCO"],pretraining_smiles=["CCN"])
    assert m["n_generated"]==4
    assert m["n_valid"]==2
    assert m["n_unique"]==1
    assert m["validity"]==0.5
    assert m["uniqueness"]==0.5
    assert m["novelty"]==0.0
    assert m["novelty_domain"]==0.0
    assert m["novelty_pretraining"]==1.0
    assert m["novelty_union"]==0.0


def test_intdiv2_definition(monkeypatch):
    # Force pairwise Tanimoto values [0.2, 0.8, 0.5] to distinguish
    # IntDiv2 from the standard deviation of pairwise distances.
    import multigen.benchmark as bm
    values=iter([0.2,0.8,0.5])
    monkeypatch.setattr(bm,"tanimoto",lambda a,b: next(values))
    out=bm.internal_diversity(["CCO","CCN","CCC"])
    assert np.isclose(out["int_div1"],0.5)
    assert np.isclose(out["int_div2"],1-np.sqrt((0.2**2+0.8**2+0.5**2)/3),atol=1e-5)


def test_vae_encoder_ignores_pad_suffix():
    model=SeqVAE(v=8,dim=16,zdim=4,layers=1,dropout=0.0)
    model.eval()
    a=torch.tensor([[1,3,4,2]])
    b=torch.tensor([[1,3,4,2,0,0]])
    mu_a,lv_a=model.encode(a)
    mu_b,lv_b=model.encode(b)
    assert mu_a.shape==(1,4) and lv_a.shape==(1,4)
    torch.testing.assert_close(mu_a,mu_b,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(lv_a,lv_b,rtol=1e-5,atol=1e-6)
