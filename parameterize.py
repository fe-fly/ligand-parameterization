#!/usr/bin/env python
"""
Ligand parameterization pipeline.

Takes a SMILES string or SDF file and produces AMBER (GAFF2) and GROMACS
parameter files via:
  1. RDKit ETKDG conformer generation
  2. antechamber AM1-BCC charge assignment -> .mol2
  3. parmchk2 -> .frcmod
  4. tleap -> .prmtop + .inpcrd
  5. parmed -> GROMACS .itp + .gro

Usage:
  python parameterize.py --smiles "CC(=O)O" --name acetic_acid --output ligand_params/
  python parameterize.py --sdf input.sdf --name myligand --output ligand_params/
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ---- tool paths (AmberTools25 conda env) ----
AMBER_ENV = Path.home() / "miniforge3" / "envs" / "AmberTools25"
ANTECHAMBER = AMBER_ENV / "bin" / "antechamber"
PARMCHK2 = AMBER_ENV / "bin" / "parmchk2"
TLEAP = AMBER_ENV / "bin" / "tleap"

AMBER_ENV_VARS = {
    **os.environ,
    "AMBERHOME": str(AMBER_ENV),
}


def smiles_to_pdb(smiles: str, pdb_path: str) -> None:
    """Generate 3D coordinates from SMILES using RDKit ETKDG and save as PDB."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        raise RuntimeError(f"ETKDG embedding failed (status {status})")

    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)

    Chem.MolToPDBFile(mol, pdb_path)
    print(f"[RDKit] Wrote 3D conformer -> {pdb_path}")


def sdf_to_pdb(sdf_path: str, pdb_path: str) -> None:
    """Read the first molecule from an SDF file and save as PDB."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
    mol = next(iter(suppl), None)
    if mol is None:
        raise ValueError(f"Could not read molecule from SDF: {sdf_path}")

    # Add hydrogens if missing
    if mol.GetNumAtoms() == mol.GetNumHeavyAtoms():
        mol = Chem.AddHs(mol, addCoords=True)

    # If no 3D coords, generate them
    if mol.GetNumConformers() == 0:
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        AllChem.EmbedMolecule(mol, params)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)

    Chem.MolToPDBFile(mol, pdb_path)
    print(f"[RDKit] Wrote PDB from SDF -> {pdb_path}")


def run_cmd(cmd: list, cwd: str, label: str) -> None:
    """Run a subprocess with logging."""
    print(f"[{label}] {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        env=AMBER_ENV_VARS,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"[{label}] STDOUT:\n{result.stdout}")
        print(f"[{label}] STDERR:\n{result.stderr}")
        raise RuntimeError(f"{label} failed (exit {result.returncode})")
    print(f"[{label}] OK")


def _dedup_mol2_bonds(mol2_path: str) -> None:
    """Remove duplicate bonds from a mol2 file (common antechamber aromatic bug)."""
    with open(mol2_path) as f:
        lines = f.readlines()

    out = []
    in_bonds = False
    seen = set()
    bond_idx = 0

    for line in lines:
        if "@<TRIPOS>BOND" in line:
            in_bonds = True
            out.append(line)
            continue

        if in_bonds and (line.startswith("@") or not line.strip()):
            in_bonds = False
            out.append(line)
            continue

        if in_bonds:
            parts = line.split()
            if len(parts) >= 3:
                a, b = sorted([int(parts[1]), int(parts[2])])
                key = (a, b)
                if key in seen:
                    continue  # skip duplicate
                seen.add(key)
                bond_idx += 1
                # Rewrite with correct bond index
                rest = " ".join(parts[3:])
                out.append(f"{bond_idx:>6} {parts[1]:>4} {parts[2]:>4} {rest}\n")
            else:
                out.append(line)
        else:
            out.append(line)

    # Update the bond count in the MOLECULE section
    result = []
    in_molecule = False
    mol_line_count = 0
    for line in out:
        if "@<TRIPOS>MOLECULE" in line:
            in_molecule = True
            mol_line_count = 0
            result.append(line)
            continue
        if in_molecule:
            mol_line_count += 1
            if mol_line_count == 2:
                # This is the counts line: num_atoms num_bonds ...
                parts = line.split()
                if len(parts) >= 2:
                    parts[1] = str(bond_idx)
                    result.append(" ".join(parts) + "\n")
                    continue
            if mol_line_count > 5 or line.startswith("@"):
                in_molecule = False
        result.append(line)

    with open(mol2_path, "w") as f:
        f.writelines(result)


def run_antechamber(pdb_path: str, mol2_path: str, name: str, workdir: str) -> None:
    """Run antechamber for AM1-BCC charges with GAFF2 atom types."""
    run_cmd(
        [
            ANTECHAMBER,
            "-i", pdb_path,
            "-fi", "pdb",
            "-o", mol2_path,
            "-fo", "mol2",
            "-c", "bcc",
            "-at", "gaff2",
            "-rn", name[:3].upper(),
            "-nc", "0",
            "-pf", "y",
        ],
        cwd=workdir,
        label="antechamber",
    )


def run_parmchk2(mol2_path: str, frcmod_path: str, workdir: str) -> None:
    """Run parmchk2 to generate missing GAFF2 parameters."""
    run_cmd(
        [
            PARMCHK2,
            "-i", mol2_path,
            "-f", "mol2",
            "-o", frcmod_path,
            "-s", "gaff2",
        ],
        cwd=workdir,
        label="parmchk2",
    )


def run_tleap(mol2_path: str, frcmod_path: str, name: str, workdir: str) -> tuple:
    """Run tleap to create AMBER prmtop and inpcrd files.

    Returns (prmtop_path, inpcrd_path).
    """
    resname = name[:3].upper()
    prmtop = os.path.join(workdir, f"{name}.prmtop")
    inpcrd = os.path.join(workdir, f"{name}.inpcrd")

    leap_input = f"""source leaprc.gaff2
{resname} = loadmol2 {mol2_path}
loadamberparams {frcmod_path}
check {resname}
saveamberparm {resname} {prmtop} {inpcrd}
quit
"""
    leap_in_path = os.path.join(workdir, "leap.in")
    with open(leap_in_path, "w") as f:
        f.write(leap_input)

    run_cmd(
        [TLEAP, "-f", leap_in_path],
        cwd=workdir,
        label="tleap",
    )

    if not os.path.isfile(prmtop):
        raise RuntimeError(f"tleap did not produce {prmtop}")
    if not os.path.isfile(inpcrd):
        raise RuntimeError(f"tleap did not produce {inpcrd}")

    return prmtop, inpcrd


def amber_to_gromacs(prmtop_path: str, inpcrd_path: str, name: str,
                     workdir: str) -> tuple:
    """Convert AMBER prmtop/inpcrd to GROMACS .gro and .itp using ParmEd.

    Returns (gro_path, itp_path).
    """
    import parmed

    parm = parmed.load_file(prmtop_path, inpcrd_path)

    gro_path = os.path.join(workdir, f"{name}.gro")
    top_path = os.path.join(workdir, f"{name}_gmx.top")

    parm.save(gro_path, overwrite=True)
    parm.save(top_path, overwrite=True)

    # Extract the [ moleculetype ] ... section from the .top as an .itp
    itp_path = os.path.join(workdir, f"{name}.itp")
    _extract_itp(top_path, itp_path)

    print(f"[parmed] Wrote GROMACS files -> {gro_path}, {itp_path}")
    return gro_path, itp_path


def _extract_itp(top_path: str, itp_path: str) -> None:
    """Extract molecule topology sections from a GROMACS .top file into an .itp.

    Keeps everything from [ atomtypes ] or [ moleculetype ] through the end,
    excluding [ system ] and [ molecules ] sections, and excluding #include lines.
    """
    skip_sections = {"system", "molecules"}
    lines = []
    in_skip = False
    started = False

    with open(top_path) as f:
        for line in f:
            stripped = line.strip()

            # Skip #include and #define at the top
            if stripped.startswith("#"):
                continue

            # Detect section headers
            if stripped.startswith("[") and stripped.endswith("]"):
                section_name = stripped[1:-1].strip().lower()
                if section_name in skip_sections:
                    in_skip = True
                    continue
                else:
                    in_skip = False
                    if section_name in ("atomtypes", "moleculetype", "defaults"):
                        started = True

            if in_skip:
                continue
            if started:
                lines.append(line)

    with open(itp_path, "w") as f:
        f.writelines(lines)


def collect_outputs(
    workdir: str, mol2_path: str, frcmod_path: str,
    pdb_path: str, gro_path: str, itp_path: str,
    name: str, output_dir: str
) -> None:
    """Copy final output files to the user-specified output directory."""
    os.makedirs(output_dir, exist_ok=True)

    for src, dst_name in [
        (mol2_path, f"{name}.mol2"),
        (frcmod_path, f"{name}.frcmod"),
        (pdb_path, f"{name}.pdb"),
        (gro_path, f"{name}.gro"),
        (itp_path, f"{name}.itp"),
    ]:
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(output_dir, dst_name))

    produced = sorted(os.listdir(output_dir))
    print(f"\n=== Output files in {output_dir}/ ===")
    for fn in produced:
        print(f"  {fn}")


def parameterize(smiles: str = None, sdf: str = None, name: str = "LIG",
                 output: str = "ligand_params") -> str:
    """Main pipeline entry point. Returns the output directory path."""
    with tempfile.TemporaryDirectory(prefix="ligparam_") as workdir:
        pdb_path = os.path.join(workdir, f"{name}.pdb")

        # Step 1: 3D conformer
        if smiles:
            smiles_to_pdb(smiles, pdb_path)
        elif sdf:
            sdf_to_pdb(sdf, pdb_path)
        else:
            raise ValueError("Provide either --smiles or --sdf")

        # Step 2-3: antechamber + parmchk2
        mol2_path = os.path.join(workdir, f"{name}.mol2")
        frcmod_path = os.path.join(workdir, f"{name}.frcmod")

        run_antechamber(pdb_path, mol2_path, name, workdir)
        _dedup_mol2_bonds(mol2_path)
        run_parmchk2(mol2_path, frcmod_path, workdir)

        # Step 4: tleap -> prmtop + inpcrd
        prmtop_path, inpcrd_path = run_tleap(
            mol2_path, frcmod_path, name, workdir
        )

        # Step 5: parmed -> GROMACS .gro + .itp
        gro_path, itp_path = amber_to_gromacs(
            prmtop_path, inpcrd_path, name, workdir
        )

        # Step 6: collect outputs
        output_dir = os.path.abspath(output)
        collect_outputs(workdir, mol2_path, frcmod_path,
                        pdb_path, gro_path, itp_path, name, output_dir)

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Ligand parameterization: SMILES/SDF -> GAFF2 AMBER + GROMACS parameters"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smiles", type=str, help="SMILES string for the ligand")
    group.add_argument("--sdf", type=str, help="Path to SDF file")

    parser.add_argument("--name", required=True, help="Ligand name (used for filenames)")
    parser.add_argument("--output", default="ligand_params", help="Output directory (default: ligand_params/)")

    args = parser.parse_args()

    if args.sdf and not os.path.isfile(args.sdf):
        parser.error(f"SDF file not found: {args.sdf}")

    output_dir = parameterize(
        smiles=args.smiles,
        sdf=args.sdf,
        name=args.name,
        output=args.output,
    )
    print(f"\nDone! Output in: {output_dir}")


if __name__ == "__main__":
    main()
