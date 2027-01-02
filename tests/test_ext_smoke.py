import math
import numpy as np
import pytest

rs = pytest.importorskip("msspeculator_rs")


def test_peptide_via_ext():
    p = rs.Peptide("PEPTIDE")
    assert math.isclose(p.mono_mass(), 799.35997, abs_tol=0.01)
    assert math.isclose(p.precursor_mz(2), (799.35997 + 2 * rs.PROTON) / 2, abs_tol=0.01)
    q = rs.Peptide("ACDEMK", [(1, "UNIMOD:4"), (4, "UNIMOD:35")])
    # Internal alias names are accepted on input but never emitted: a ProForma descriptor must
    # parse back, and "[Carbamidomethyl@C]" does not.
    assert q.modified_sequence() == "AC[UNIMOD:4]DEM[UNIMOD:35]K"
    # hashable + value equality (canonical mods)
    assert hash(q) == hash(rs.Peptide("ACDEMK", [(4, "UNIMOD:35"), (1, "UNIMOD:4")]))
    assert q == rs.Peptide("ACDEMK", [(4, "UNIMOD:35"), (1, "UNIMOD:4")])


def test_collate_prepared_matches_object_collate():
    # The prepared column is canonical ProForma, so the collator and the object path must agree
    # about the same peptide expressed two ways.
    proforma = ["AC[UNIMOD:4]DEM[UNIMOD:35]K", "[UNIMOD:737]-PEP[+15.5]TID"]
    charges = [2, 3]
    prepared = rs.collate_prepared(proforma, charges)
    objects = rs.collate(
        [
            rs.Peptide("ACDEMK", [(1, "UNIMOD:4"), (4, "UNIMOD:35")]),
            rs.Peptide("PEPTID", [("n", "UNIMOD:737"), (2, 15.5)]),
        ],
        charges,
    )
    assert prepared.keys() == objects.keys()
    for key in prepared:
        np.testing.assert_array_equal(prepared[key], objects[key])


def test_constants_and_ion_types():
    assert rs.PAD_IDX == 26 and rs.N_TOKENS == 29
    assert rs.ION_TYPES == [("b", 1), ("y", 1), ("b", 2), ("y", 2)]
    assert math.isclose(rs.mod_delta("UNIMOD:4"), 57.021463723, abs_tol=1e-6)
    assert rs.mod_composition("UNIMOD:4") == [2, 3, 1, 1, 0, 0]
    assert rs.unimod_title(4) == "Carbamidomethyl"
    # A bare delta has a mass but no composition, and is refused rather than zero-filled.
    assert math.isclose(rs.mod_delta("+15.5"), 15.5, abs_tol=1e-9)
    with pytest.raises(ValueError, match="no composition"):
        rs.mod_composition("+15.5")


def test_fragments_that_do_not_exist_raise_value_error():
    for residues, ordinal in [([], 1), ([57.0], 2), ([57.0], 0)]:
        with pytest.raises(ValueError):
            rs.fragment_mz(residues, "b", ordinal, 1)
    with pytest.raises(ValueError):
        rs.bucket_fragment_mz(np.ones((2, 3)), np.array([2]))
    with pytest.raises(ValueError):
        rs.collate([rs.Peptide("PEPTIDE")], [2, 3])
    assert rs.bucket_fragment_mz(np.ones((1, 0)), np.array([2]))[0].shape == (1, 0, 4)
    assert rs.ms2_target_shape(0) == (0, 4)
