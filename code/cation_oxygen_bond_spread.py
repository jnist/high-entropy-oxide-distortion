"""Six-coordinate cation–oxygen bond-length spread by element.

Reads the EquFlash v2 relaxed POSCARs and the site-resolved formulas in
``data/compositions.csv``. A composition is kept when its octahedral
high-entropy site has more than four elements. CrystalNN then supplies the
cation–oxygen neighbors of the 19 listed cations on that site, and only
cations with exactly six oxygen neighbors are kept.

The table written to ``data/descriptors/cation_oxygen_bond_by_element.csv``
is Table S2: pooled mean and population standard deviation (``ddof=0``),
the unweighted mean of the per-structure standard deviations, and the
bond and structure counts.

Run from the release directory::

    python code/cation_oxygen_bond_spread.py
"""

from __future__ import annotations

import csv
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Structure

ELEMENTS = (
    "Ni", "Mn", "Co", "Fe", "Cu", "Mg", "Zn", "Ti", "Cr", "Li",
    "Sn", "Zr", "Hf", "Nb", "Al", "Ga", "Ce", "Ta", "Y",
)
ELEMENT_SET = frozenset(ELEMENTS)

# Octahedral cation sublattice in the composition site scheme.
HIGH_ENTROPY_SITE = {
    "rocksalt": "A",
    "spinelbinary": "A",
    "nacoo2": "B",
    "perovskitecubic": "B",
    "perovskiteorthorhombic": "B",
    "pyrochlore": "B",
    "spinelternary": "B",
    "tungstenbronze": "B",
}

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "compositions.csv"
RELAXED = ROOT / "data" / "structures" / "relaxed" / "equflashv2"
OUT_CSV = ROOT / "data" / "descriptors" / "cation_oxygen_bond_by_element.csv"

FIELDNAMES = [
    "cation",
    "mean_bond_length_A",
    "std_bond_length_A",
    "mean_structure_std_A",
    "n_bonds",
    "n_structures",
]


def prototype_key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def load_compositions() -> dict[str, dict[str, str]]:
    with DATASET.open(newline="", encoding="utf-8") as handle:
        return {row["structure_key"]: row for row in csv.DictReader(handle)}


def site_elements(formula: dict, site: str) -> set[str]:
    occupancies = formula[site]
    return {
        element
        for element, fraction in occupancies.items()
        if fraction > 0 and element not in {"O", "X"}
    }


def high_entropy_elements(row: dict[str, str]) -> tuple[set[str], set[str]] | None:
    """Elements on the octahedral HE site, and the subset also on another cation site."""
    key = prototype_key(row["prototype_name"])
    site = HIGH_ENTROPY_SITE.get(key)
    if site is None:
        return None
    formula = json.loads(row["sorted_json_formula"])
    on_site = site_elements(formula, site)
    elsewhere: set[str] = set()
    for label, occupancies in formula.items():
        if label == site or not isinstance(occupancies, dict):
            continue
        elsewhere.update(
            element
            for element, fraction in occupancies.items()
            if fraction > 0 and element not in {"O", "X"}
        )
    return on_site, on_site & elsewhere


def oxygen_neighbors(structure: Structure, index: int, nn: CrystalNN) -> list[dict]:
    return [
        neighbor
        for neighbor in nn.get_nn_info(structure, index)
        if neighbor["site"].specie.symbol == "O"
    ]


def collect_octahedral_bonds(
    structure: Structure,
    nn: CrystalNN,
    on_site: set[str],
    shared: set[str],
    stem: str,
) -> list[tuple[str, int, float]]:
    """Return (cation, cation_index, bond_length) for six-coordinate HE-site cations."""
    columns = on_site & ELEMENT_SET
    visit = set(columns)
    if shared & columns:
        visit |= on_site - shared

    seen: list[tuple[str, int, list[dict]]] = []
    for cation_index, site in enumerate(structure):
        element = site.specie.symbol
        if element not in visit:
            continue
        seen.append((element, cation_index, oxygen_neighbors(structure, cation_index, nn)))

    target_cn: int | None = None
    if shared & columns:
        reference = [
            len(neighbors) for element, _, neighbors in seen if element not in shared
        ]
        if not reference:
            raise SystemExit(
                f"{stem}: shared cations {sorted(shared)} have no exclusive-site reference"
            )
        target_cn = Counter(reference).most_common(1)[0][0]

    bonds: list[tuple[str, int, float]] = []
    for element, cation_index, neighbors in seen:
        if element not in columns:
            continue
        if target_cn is not None and element in shared and len(neighbors) != target_cn:
            continue
        if len(neighbors) != 6:
            continue
        site = structure[cation_index]
        for neighbor in neighbors:
            bonds.append(
                (element, cation_index, float(neighbor["site"].distance(site)))
            )
    return bonds


def population_std(lengths: np.ndarray) -> float:
    return float(np.std(lengths, ddof=0))


def summarize(records: list[tuple[str, str, float]]) -> list[dict[str, object]]:
    """records are (structure, cation, bond_length)."""
    by_cation: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for structure, cation, length in records:
        by_cation[cation].append((structure, length))

    rows: list[dict[str, object]] = []
    for cation, samples in by_cation.items():
        lengths = np.array([length for _, length in samples], dtype=float)
        by_structure: dict[str, list[float]] = defaultdict(list)
        for structure, length in samples:
            by_structure[structure].append(length)
        structure_stds = [
            population_std(np.array(values, dtype=float))
            for values in by_structure.values()
        ]
        rows.append(
            {
                "cation": cation,
                "mean_bond_length_A": float(lengths.mean()),
                "std_bond_length_A": population_std(lengths),
                "mean_structure_std_A": float(np.mean(structure_stds)),
                "n_bonds": int(len(lengths)),
                "n_structures": int(len(by_structure)),
            }
        )
    rows.sort(key=lambda row: (-float(row["std_bond_length_A"]), str(row["cation"])))
    return rows


def main() -> None:
    warnings.filterwarnings("ignore", message="No oxidation states specified on sites!")
    warnings.filterwarnings("ignore", message="CrystalNN: cannot locate an appropriate radius")

    compositions = load_compositions()
    selected: list[tuple[dict[str, str], Path]] = []
    for key, row in compositions.items():
        parsed = high_entropy_elements(row)
        if parsed is None:
            continue
        on_site, _shared = parsed
        if len(on_site) <= 4:
            continue
        path = RELAXED / f"{key}_relaxed.vasp"
        if not path.is_file():
            raise SystemExit(f"missing relaxed structure: {path.name}")
        selected.append((row, path))
    selected.sort(key=lambda item: int(item[0]["row"]))

    nn = CrystalNN()
    records: list[tuple[str, str, float]] = []
    for n, (row, path) in enumerate(selected, start=1):
        parsed = high_entropy_elements(row)
        assert parsed is not None
        on_site, shared = parsed
        structure = Structure.from_file(path)
        bonds = collect_octahedral_bonds(structure, nn, on_site, shared, path.stem)
        records.extend((row["structure_key"], cation, length) for cation, _, length in bonds)
        print(
            f"{n}/{len(selected)} {path.name} octahedral_bonds={len(bonds)}",
            flush=True,
        )

    table = summarize(records)
    missing = [element for element in ELEMENTS if element not in {row["cation"] for row in table}]
    if missing:
        raise SystemExit(f"no six-coordinate bonds for {missing}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in table:
            writer.writerow(
                {
                    "cation": row["cation"],
                    "mean_bond_length_A": f"{float(row['mean_bond_length_A']):.6f}",
                    "std_bond_length_A": f"{float(row['std_bond_length_A']):.6f}",
                    "mean_structure_std_A": f"{float(row['mean_structure_std_A']):.6f}",
                    "n_bonds": row["n_bonds"],
                    "n_structures": row["n_structures"],
                }
            )

    print(f"structures {len(selected)}")
    print(f"cations {len(table)}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
