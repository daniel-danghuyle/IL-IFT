import argparse
from collections import deque
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors, rdPartialCharges
from rdkit.Chem.rdchem import BondType, HybridizationType

PAULING_EN = {6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 15: 2.19, 16: 2.58}
FEATURES = tuple(f"F{i}" for i in range(1, 9))


def parse_mol(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return m


def _headgroup_atoms(m):
    centers = [a.GetIdx() for a in m.GetAtoms() if a.GetFormalCharge() > 0]
    if len(centers) != 1:
        raise ValueError("Expected exactly one positively charged headgroup atom")
    center = centers[0]
    if not m.GetAtomWithIdx(center).IsInRing():
        return {center}
    head = {center}
    for ring in m.GetRingInfo().AtomRings():
        if center in ring:
            head.update(ring)
    return head


def _alkyl_arm_lengths(m):
    head = _headgroup_atoms(m)
    carbons = {
        a.GetIdx() for a in m.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetHybridization() == HybridizationType.SP3 and not a.IsInRing()
    }
    seen, lengths = set(), []
    for start in carbons:
        if start in seen:
            continue
        comp, stack = {start}, [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            for bond in m.GetAtomWithIdx(i).GetBonds():
                j = bond.GetOtherAtomIdx(i)
                if j in carbons and j not in seen and bond.GetBondType() == BondType.SINGLE:
                    comp.add(j)
                    seen.add(j)
                    stack.append(j)
        roots = {
            i for i in comp
            if any(
                nb.GetIdx() in head and m.GetBondBetweenAtoms(i, nb.GetIdx()).GetBondType() == BondType.SINGLE
                for nb in m.GetAtomWithIdx(i).GetNeighbors()
            )
        }
        if not roots:
            continue
        dist, queue = {r: 0 for r in roots}, deque(roots)
        while queue:
            i = queue.popleft()
            for nb in m.GetAtomWithIdx(i).GetNeighbors():
                j = nb.GetIdx()
                if j in comp and j not in dist and m.GetBondBetweenAtoms(i, j).GetBondType() == BondType.SINGLE:
                    dist[j] = dist[i] + 1
                    queue.append(j)
        lengths.append(1 + max(dist.values()))
    return lengths


def _surface_charge_density(m):
    work = Chem.Mol(m)
    rdPartialCharges.ComputeGasteigerCharges(work, nIter=12, throwOnParamFailure=True)
    areas, _ = rdMolDescriptors._CalcLabuteASAContribs(work)
    charges = [
        float(a.GetProp("_GasteigerCharge")) + float(a.GetProp("_GasteigerHCharge"))
        for a in work.GetAtoms()
    ]
    if not np.isfinite(charges).all():
        raise ValueError("Non-finite Gasteiger partial charge")
    return sum(float(area) * abs(q) for area, q in zip(areas, charges)) / sum(areas)


def _nonpolar_sp3_count(m):
    return sum(
        int(
            a.GetAtomicNum() == 6
            and a.GetHybridization() == HybridizationType.SP3
            and not a.IsInRing()
            and all(n.GetAtomicNum() in (1, 6) for n in a.GetNeighbors())
        )
        for a in m.GetAtoms()
    )


def _cf3_fluorine_fraction(m):
    n_f = sum(a.GetAtomicNum() == 9 for a in m.GetAtoms())
    n_cf3 = sum(
        a.GetAtomicNum() == 6 and sum(n.GetAtomicNum() == 9 for n in a.GetNeighbors()) == 3
        for a in m.GetAtoms()
    )
    return 3.0 * n_cf3 / n_f if n_f else 0.0


def _bond_en_rms(m):
    sq_diffs = []
    for bond in m.GetBonds():
        a, b = bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()
        if a not in PAULING_EN or b not in PAULING_EN:
            raise ValueError(f"Unsupported atomic number in anion bond: {a}, {b}")
        sq_diffs.append((PAULING_EN[a] - PAULING_EN[b]) ** 2)
    if not sq_diffs:
        raise ValueError("Anion must contain at least one heavy-atom bond")
    return float(np.sqrt(np.mean(sq_diffs)))


def _internal_cf2_count(m):
    return float(sum(
        a.GetAtomicNum() == 6
        and sum(n.GetAtomicNum() == 9 for n in a.GetNeighbors()) == 2
        and sum(n.GetAtomicNum() == 6 for n in a.GetNeighbors()) == 2
        for a in m.GetAtoms()
    ))


def calculate(cation_smiles, anion_smiles):
    c, a = parse_mol(cation_smiles), parse_mol(anion_smiles)
    if Chem.GetFormalCharge(c) != 1 or Chem.GetFormalCharge(a) != -1:
        raise ValueError("Expected monovalent cation (+1) and anion (-1)")
    dmat = np.asarray(Chem.GetDistanceMatrix(c), dtype=float)
    lengths = _alkyl_arm_lengths(c)
    vec = np.array([
        float(dmat.max(axis=1).min()) / c.GetNumHeavyAtoms(),
        float(np.std(lengths)) if len(lengths) > 1 else 0.0,
        _surface_charge_density(c),
        float(Crippen.MolMR(c) / Descriptors.MolWt(c)),
        _bond_en_rms(a),
        _internal_cf2_count(a),
        _nonpolar_sp3_count(c) * _cf3_fluorine_fraction(a),
        (rdMolDescriptors.CalcTPSA(c, includeSandP=True) + rdMolDescriptors.CalcTPSA(a, includeSandP=True))
        / (Descriptors.MolWt(c) + Descriptors.MolWt(a)),
    ], dtype=float)
    if not np.isfinite(vec).all():
        raise ValueError("Non-finite feature value encountered")
    return vec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute F1-F8 features from cation and anion SMILES.")
    parser.add_argument("cation_smiles", help="Monovalent cation SMILES")
    parser.add_argument("anion_smiles", help="Monovalent anion SMILES")
    args = parser.parse_args()
    vals = calculate(args.cation_smiles, args.anion_smiles)
    for name, val in zip(FEATURES, vals):
        print(f"{name}: {val:.6f}")
