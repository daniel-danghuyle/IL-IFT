# IL-IFT

Code and data for predicting the interfacial tension (IFT) of ionic liquids against PBS (295 K, 100 kPa) from cation and anion SMILES.

Eight 2D features (F1-F8) are computed with RDKit and fed to an RBF support vector regressor with a Box-Cox target transform (lambda = -0.5).

- F1: cation graph radius / number of heavy atoms
- F2: standard deviation of alkyl arm lengths on the cation headgroup
- F3: surface-area-weighted mean absolute Gasteiger charge of the cation
- F4: cation molar refractivity / molecular weight
- F5: RMS Pauling electronegativity difference over anion bonds
- F6: number of internal CF2 carbons in the anion
- F7: nonpolar sp3 carbons of the cation x CF3 fluorine fraction of the anion
- F8: total TPSA (incl. S and P) / total molecular weight

## Install

    pip install -r requirements.txt

## Usage

Check that everything reproduces (features, model.pkl, 49 CV folds, virtual library, molecular edits):

    python verify.py

Predict IFT for a new ion pair, e.g. [C4mim][TFSI]:

    python model.py --predict "CCCCn1cc[n+](C)c1" "O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F"

Print the eight features only:

    python features.py "CCCCn1cc[n+](C)c1" "O=S(=O)([N-]S(=O)(=O)C(F)(F)F)C(F)(F)F"

Re-run the grouped CV, or redo the inner grid search for one fold (slow, a few minutes):

    python model.py --cv
    python model.py --tune LOAO 1

## Data

- `data/dataset_41.csv`: 41 measured ILs with SMILES, F1-F8 and IFT (mN/m)
- `data/nested_cv_tuning.csv`: selected hyperparameters for each of the 49 outer folds
- `data/nested_cv_oof.csv`: out-of-fold predictions (LOCO, LOAO, LOFO-C, LOFO-A)
- `data/virtual_library.csv`: 13,140 virtual ion pairs with predicted IFT and applicability domain flags
- `data/molecular_edits.csv`: 15,624 molecular edits and their audit outcome

## License

MIT
