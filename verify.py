import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import r2_score
from features import FEATURES, calculate
import model

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COLS = list(FEATURES)

EXPECTED_R2 = {
    "LOCO": 0.819520,
    "LOAO": 0.811267,
    "LOFO-C": 0.406273,
    "LOFO-A": 0.795911,
}


def main():
    df = pd.read_csv(DATA / "dataset_41.csv")
    assert len(df) == 41
    x_stored = df[COLS].to_numpy(float)
    x_calc = np.stack([calculate(c, a) for c, a in zip(df["cation_smiles"], df["anion_smiles"])])
    assert np.max(np.abs(x_calc - x_stored)) < 1e-8

    for row, ref in zip(df.itertuples(index=False), x_calc):
        c_kek = Chem.MolToSmiles(Chem.MolFromSmiles(row.cation_smiles), canonical=False, kekuleSmiles=True)
        a_kek = Chem.MolToSmiles(Chem.MolFromSmiles(row.anion_smiles), canonical=False, kekuleSmiles=True)
        assert np.max(np.abs(calculate(c_kek, a_kek) - ref)) == 0.0

    est = pickle.loads((HERE / "model.pkl").read_bytes())
    refit = model.fit_full(df)
    p_ckpt = est.predict(x_stored)
    p_refit = refit.predict(x_stored)
    assert np.max(np.abs(p_ckpt - p_refit)) < 1e-10

    tuning = pd.read_csv(DATA / "nested_cv_tuning.csv")
    oof = pd.read_csv(DATA / "nested_cv_oof.csv")
    assert len(tuning) == 49 and len(oof) == 164
    for row in tuning.itertuples(index=False):
        col = model.GROUP_COLS[row.protocol]
        te_idx = np.flatnonzero((df[col] == row.held_out_group).to_numpy())
        tr_idx = np.flatnonzero((df[col] != row.held_out_group).to_numpy())
        assert len(te_idx) == int(row.n_test) and len(te_idx) + len(tr_idx) == 41
        pred = model.fit_predict_fold(df, tr_idx, te_idx, model.PARAM_GRID[int(row.grid_id)])
        sub = oof[(oof["protocol"] == row.protocol) & (oof["fold"] == row.fold)].set_index("sample_id")
        expected = sub.loc[df.iloc[te_idx]["sample_id"], "predicted_ift"].to_numpy(float)
        assert np.max(np.abs(pred - expected)) < 1e-8

    for proto, exp_r2 in EXPECTED_R2.items():
        sub = oof[oof["protocol"] == proto]
        assert len(sub) == 41 and sub["sample_id"].nunique() == 41
        r2 = float(r2_score(sub["measured_ift"], sub["predicted_ift"]))
        assert abs(r2 - exp_r2) < 1e-5, (proto, r2, exp_r2)

    vl = pd.read_csv(DATA / "virtual_library.csv")
    assert len(vl) == 13140 and int(vl["in_ad"].sum()) == 5645
    x_vl = vl[COLS].to_numpy(float)
    assert np.max(np.abs(est.predict(x_vl) - vl["predicted_ift"].to_numpy(float))) < 1e-8
    d3, cutoff, in3, in_rng, in_ad = model.applicability_domain(x_vl, x_stored)
    assert abs(cutoff - 2.8401602687) < 1e-7
    assert np.max(np.abs(d3 - vl["d_3nn"].to_numpy(float))) < 1e-8
    assert np.array_equal(in3, vl["within_3nn_cutoff"].to_numpy(bool))
    assert np.array_equal(in_rng, vl["within_feature_range"].to_numpy(bool))
    assert np.array_equal(in_ad, vl["in_ad"].to_numpy(bool))

    sample_idx = np.linspace(0, len(vl) - 1, 50, dtype=int)
    for idx in sample_idx:
        r = vl.iloc[idx]
        assert np.max(np.abs(calculate(r["cation_smiles"], r["anion_smiles"]) - x_vl[idx])) < 1e-8

    edits = pd.read_csv(DATA / "molecular_edits.csv")
    assert len(edits) == 15624 and int(edits["in_ad"].sum()) == 5849
    counts = edits["audit_outcome"].value_counts().to_dict()
    assert counts.get("increase", 0) == 2012
    assert counts.get("decrease", 0) == 1289
    assert counts.get("uncertain", 0) == 2548
    assert counts.get("out_of_ad", 0) == 9775

    print("PASS: 41 measured ILs, 49 nested CV folds, 13,140 virtual pairs, 15,624 audited molecular edits")
    for proto in EXPECTED_R2:
        sub = oof[oof["protocol"] == proto]
        print(f"  {proto:6s}: R2 = {r2_score(sub['measured_ift'], sub['predicted_ift']):.6f}")


if __name__ == "__main__":
    main()
