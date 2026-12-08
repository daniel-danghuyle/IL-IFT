import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import boxcox, inv_boxcox
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from features import FEATURES, calculate

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
COLS = list(FEATURES)

FULL_FIT_PARAMS = {
    "C": 2.0 ** 6.5,
    "gamma": 2.0 ** -4.5,
    "epsilon": 2.0 ** -3.5,
    "lam": -0.5,
}

PARAM_GRID = [
    {"C": 2.0 ** (c / 2), "gamma": 2.0 ** (g / 2), "epsilon": 2.0 ** (e / 2), "lam": lam}
    for c in range(0, 17)
    for g in range(-12, -1)
    for e in range(-12, -3)
    for lam in (-0.5, 0.0)
]

GROUP_COLS = {
    "LOCO": "cation_name",
    "LOAO": "anion_name",
    "LOFO-C": "cation_family",
    "LOFO-A": "anion_family",
}


def boxcox_transform(y, lam):
    y = np.asarray(y, dtype=float)
    if not np.all(y > 0):
        raise ValueError("IFT values must be strictly positive")
    return boxcox(y, lam)


def inv_boxcox_transform(z, lam):
    return inv_boxcox(np.asarray(z, dtype=float), lam)


def build_model(params=None):
    p = FULL_FIT_PARAMS if params is None else params
    reg = Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("scale", StandardScaler()),
        ("svr", SVR(kernel="rbf", C=float(p["C"]), gamma=float(p["gamma"]),
                    epsilon=float(p["epsilon"]), tol=0.001)),
    ])
    target = Pipeline([
        ("boxcox", FunctionTransformer(
            func=boxcox_transform,
            inverse_func=inv_boxcox_transform,
            kw_args={"lam": float(p["lam"])},
            inv_kw_args={"lam": float(p["lam"])},
            check_inverse=False,
        )),
        ("scale_target", StandardScaler()),
    ])
    return TransformedTargetRegressor(regressor=reg, transformer=target, check_inverse=False)


def fit_full(df=None, params=None):
    if df is None:
        df = pd.read_csv(DATA_DIR / "dataset_41.csv")
    est = build_model(params)
    est.fit(df[COLS].to_numpy(float), df["ift_mNm"].to_numpy(float))
    return est


def fit_predict_fold(df, train_idx, test_idx, params):
    x = df[COLS].to_numpy(float)
    y = df["ift_mNm"].to_numpy(float)
    vt = VarianceThreshold(threshold=0.0)
    x_tr, x_te = vt.fit_transform(x[train_idx]), vt.transform(x[test_idx])
    sc = StandardScaler()
    x_tr = np.ascontiguousarray(sc.fit_transform(x_tr))
    x_te = np.ascontiguousarray(sc.transform(x_te))
    t_tr = boxcox(y[train_idx], float(params["lam"])).reshape(-1, 1)
    t_sc = StandardScaler().fit(t_tr)
    svr = SVR(kernel="rbf", C=float(params["C"]), gamma=float(params["gamma"]),
              epsilon=float(params["epsilon"]), tol=0.001)
    svr.fit(x_tr, t_sc.transform(t_tr).ravel())
    return inv_boxcox(svr.predict(x_te) * t_sc.scale_[0] + t_sc.mean_[0], float(params["lam"]))


def nested_tune(df, train_idx):
    train_idx = np.asarray(train_idx, dtype=int)
    x = df[COLS].to_numpy(float)
    y = df["ift_mNm"].to_numpy(float)
    axis_mse = np.zeros((2, len(PARAM_GRID)), dtype=float)
    for ax_i, axis in enumerate(("cation_smiles", "anion_smiles")):
        vals = df.iloc[train_idx][axis].to_numpy()
        sq_maes = []
        for g in sorted(set(vals)):
            mask = vals != g
            itr, ite = train_idx[mask], train_idx[~mask]
            vt = VarianceThreshold(threshold=0.0)
            u = np.ascontiguousarray(vt.fit_transform(x[itr]))
            v = np.ascontiguousarray(vt.transform(x[ite]))
            sc = StandardScaler().fit(u)
            u = np.ascontiguousarray(sc.transform(u))
            v = np.ascontiguousarray(sc.transform(v))
            yz = {}
            for lam in (-0.5, 0.0):
                t = boxcox(y[itr], lam).reshape(-1, 1)
                sy = StandardScaler().fit(t)
                yz[lam] = (sy.transform(t).ravel(), float(sy.mean_[0]), float(sy.scale_[0]))
            g_maes = np.empty(len(PARAM_GRID), dtype=float)
            for k, h in enumerate(PARAM_GRID):
                yy, mu, sd = yz[float(h["lam"])]
                svr = SVR(kernel="rbf", C=float(h["C"]), gamma=float(h["gamma"]),
                          epsilon=float(h["epsilon"]), tol=0.001)
                svr.fit(u, yy)
                pred = inv_boxcox(svr.predict(v) * sd + mu, float(h["lam"]))
                g_maes[k] = 1e6 if not np.all(np.isfinite(pred)) else float(np.mean(np.abs(pred - y[ite])))
            sq_maes.append(g_maes ** 2)
        axis_mse[ax_i, :] = np.mean(np.vstack(sq_maes), axis=0)
    scores = np.sqrt(0.5 * (axis_mse[0, :] + axis_mse[1, :]))
    best_id = int(np.argmin(scores))
    return best_id, float(scores[best_id])


def applicability_domain(x_query, x_train):
    x_train = np.asarray(x_train, dtype=float)
    x_query = np.atleast_2d(np.asarray(x_query, dtype=float))
    sc = StandardScaler().fit(x_train)
    z_tr = sc.transform(x_train)
    z_q = sc.transform(x_query)
    d_tr = np.sqrt(((z_tr[:, None, :] - z_tr[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(d_tr, np.inf)
    cutoff = float(np.percentile(np.sort(d_tr, axis=1)[:, :3].mean(axis=1), 95))
    d_q = np.sqrt(((z_q[:, None, :] - z_tr[None, :, :]) ** 2).sum(axis=-1))
    d_3nn = np.sort(d_q, axis=1)[:, :3].mean(axis=1)
    in_3nn = d_3nn <= cutoff
    in_range = np.all((x_query >= x_train.min(axis=0)) & (x_query <= x_train.max(axis=0)), axis=1)
    return d_3nn, cutoff, in_3nn, in_range, (in_3nn & in_range)


def run_cv(tune_target=None):
    df = pd.read_csv(DATA_DIR / "dataset_41.csv")
    tuning = pd.read_csv(DATA_DIR / "nested_cv_tuning.csv")
    oof = pd.read_csv(DATA_DIR / "nested_cv_oof.csv")
    if tune_target is not None:
        proto, fold_num = tune_target[0], int(tune_target[1])
        tuning = tuning[(tuning["protocol"] == proto) & (tuning["fold"] == fold_num)]
        if tuning.empty:
            raise ValueError(f"Unknown fold: {proto} {fold_num}")
    max_diff = 0.0
    for row in tuning.itertuples(index=False):
        col = GROUP_COLS[row.protocol]
        te_idx = np.flatnonzero((df[col] == row.held_out_group).to_numpy())
        tr_idx = np.flatnonzero((df[col] != row.held_out_group).to_numpy())
        if tune_target is not None:
            best_id, best_j = nested_tune(df, tr_idx)
            assert best_id == int(row.grid_id), (best_id, int(row.grid_id))
            assert abs(best_j - float(row.inner_rms_gmae)) < 1e-8, (best_j, float(row.inner_rms_gmae))
            params = PARAM_GRID[best_id]
            print(f"{row.protocol} fold {row.fold} ({row.held_out_group}): grid_id={best_id}, inner_RMS_GMAE={best_j:.4f} mN/m")
        else:
            params = PARAM_GRID[int(row.grid_id)]
        pred = fit_predict_fold(df, tr_idx, te_idx, params)
        sub = oof[(oof["protocol"] == row.protocol) & (oof["fold"] == row.fold)].set_index("sample_id")
        expected = sub.loc[df.iloc[te_idx]["sample_id"], "predicted_ift"].to_numpy(float)
        max_diff = max(max_diff, float(np.max(np.abs(pred - expected))))
    assert max_diff < 1e-8, f"CV prediction mismatch: {max_diff}"
    if tune_target is None:
        for proto in GROUP_COLS:
            sub = oof[oof["protocol"] == proto]
            r2 = r2_score(sub["measured_ift"], sub["predicted_ift"])
            mae = mean_absolute_error(sub["measured_ift"], sub["predicted_ift"])
            rmse = root_mean_squared_error(sub["measured_ift"], sub["predicted_ift"])
            print(f"{proto:6s} ({sub['fold'].nunique():2d} folds): R2={r2:.6f}  MAE={mae:.4f}  RMSE={rmse:.4f} mN/m")


def main():
    parser = argparse.ArgumentParser(description="Predict IL-PBS IFT or run grouped nested CV.")
    parser.add_argument("--predict", nargs=2, metavar=("CATION_SMILES", "ANION_SMILES"),
                        help="Predict IL-PBS IFT (mN/m) and applicability domain status for an ion pair")
    parser.add_argument("--cv", action="store_true", help="Re-evaluate all 49 outer CV folds")
    parser.add_argument("--tune", nargs=2, metavar=("PROTOCOL", "FOLD"),
                        help="Re-run 3,366-point inner RMS-GMAE tuning for one outer fold (e.g. LOAO 1)")
    args = parser.parse_args()

    if args.predict:
        df = pd.read_csv(DATA_DIR / "dataset_41.csv")
        est = pickle.loads((HERE / "model.pkl").read_bytes())
        vec = calculate(args.predict[0], args.predict[1])
        pred = float(est.predict(vec.reshape(1, -1))[0])
        d3, cutoff, in3, in_rng, in_ad = applicability_domain(vec, df[COLS].to_numpy(float))
        print(f"Predicted IFT : {pred:.3f} mN/m")
        print(f"3NN distance  : {d3[0]:.4f} (cutoff <= {cutoff:.4f}: {bool(in3[0])})")
        print(f"Feature range : {bool(in_rng[0])}")
        print(f"In AD         : {bool(in_ad[0])}")
    elif args.tune:
        run_cv(tune_target=args.tune)
    elif args.cv:
        run_cv()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
