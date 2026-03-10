"""Test ligand parameterization pipeline with aspirin."""

import os
import shutil
import sys
import pytest

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parameterize import parameterize


ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_output_aspirin")


@pytest.fixture(autouse=True)
def cleanup():
    """Remove test output before and after each test."""
    if os.path.isdir(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    yield
    if os.path.isdir(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)


def test_parameterize_aspirin():
    """Parameterize aspirin from SMILES and verify all output files exist."""
    result_dir = parameterize(
        smiles=ASPIRIN_SMILES,
        name="aspirin",
        output=OUTPUT_DIR,
    )

    assert os.path.isdir(result_dir), f"Output dir not created: {result_dir}"

    expected_files = [
        "aspirin.mol2",
        "aspirin.frcmod",
        "aspirin.pdb",
        "aspirin.itp",
        "aspirin.gro",
    ]

    produced = os.listdir(result_dir)
    for fname in expected_files:
        fpath = os.path.join(result_dir, fname)
        assert os.path.isfile(fpath), f"Missing output file: {fname} (have: {produced})"
        assert os.path.getsize(fpath) > 0, f"Output file is empty: {fname}"
