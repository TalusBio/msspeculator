//! Monoisotopic mass and m/z arithmetic. This is the single source of truth for msspeculator's
//! chemistry constants; `msspeculator.chem` (Python) is now a thin shim over this module.
//!
//! Supports the 20 standard amino acids; modification chemistry lives on `ModSpec`, resolved
//! against the vendored UNIMOD table. Fragment ordering matches `chem.ION_TYPES` =
//! (b,1),(y,1),(b,2),(y,2).

pub const PROTON: f64 = 1.007_276_466_879;
pub const H2O: f64 = 18.010_564_684_25;

/// (ion kind is_b, fragment charge) columns, in the exact order of `chem.ION_TYPES`.
pub const ION_TYPES: [(bool, u8); 4] = [(true, 1), (false, 1), (true, 2), (false, 2)];

/// A residue outside the 20 standard amino acids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unsupported residue {residue:?}")]
pub struct UnsupportedResidue {
    pub residue: char,
}

/// Why a peptide has no such fragment.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FragmentError {
    #[error("unknown ion type {ion}")]
    UnknownIonType { ion: String },
    #[error("fragment ordinal {ordinal} is out of range for length {length}")]
    OrdinalOutOfRange { ordinal: usize, length: usize },
}

/// Monoisotopic residue mass (Da) for a standard amino acid, or `None` if unsupported.
pub fn residue_mass(aa: u8) -> Option<f64> {
    Some(match aa {
        b'G' => 57.021_463_723,
        b'A' => 71.037_113_787,
        b'S' => 87.032_028_409,
        b'P' => 97.052_763_851,
        b'V' => 99.068_413_915,
        b'T' => 101.047_678_473,
        b'C' => 103.009_184_477,
        b'L' => 113.084_064_015,
        b'I' => 113.084_064_015,
        b'N' => 114.042_927_446,
        b'D' => 115.026_943_031,
        b'Q' => 128.058_577_540,
        b'K' => 128.094_963_016,
        b'E' => 129.042_593_095,
        b'M' => 131.040_484_605,
        b'H' => 137.058_911_861,
        b'F' => 147.068_413_915,
        b'R' => 156.101_111_050,
        b'Y' => 163.063_328_575,
        b'W' => 186.079_312_952,
        _ => return None,
    })
}

/// Isotope-agnostic elemental composition of a polymerized amino-acid residue.
///
/// These are residue formulas (free amino acid minus H2O), in the model's frozen
/// C,H,N,O,S,P basis. Keeping them beside [`residue_mass`] makes residue substitutions and
/// their compensating composition deltas use the same chemistry authority as m/z arithmetic.
pub fn residue_element_comp(aa: u8) -> Option<[i8; crate::composition::N_ELEMENTS]> {
    Some(match aa {
        b'A' => [3, 5, 1, 1, 0, 0],
        b'R' => [6, 12, 4, 1, 0, 0],
        b'N' => [4, 6, 2, 2, 0, 0],
        b'D' => [4, 5, 1, 3, 0, 0],
        b'C' => [3, 5, 1, 1, 1, 0],
        b'E' => [5, 7, 1, 3, 0, 0],
        b'Q' => [5, 8, 2, 2, 0, 0],
        b'G' => [2, 3, 1, 1, 0, 0],
        b'H' => [6, 7, 3, 1, 0, 0],
        b'I' | b'L' => [6, 11, 1, 1, 0, 0],
        b'K' => [6, 12, 2, 1, 0, 0],
        b'M' => [5, 9, 1, 1, 1, 0],
        b'F' => [9, 9, 1, 1, 0, 0],
        b'P' => [5, 7, 1, 1, 0, 0],
        b'S' => [3, 5, 1, 2, 0, 0],
        b'T' => [4, 7, 1, 2, 0, 0],
        b'W' => [11, 10, 2, 1, 0, 0],
        b'Y' => [9, 9, 1, 2, 0, 0],
        b'V' => [5, 9, 1, 1, 0, 0],
        _ => return None,
    })
}

/// Per-position residue masses for a bare (unmodified) peptide.
pub fn residue_masses(seq: &[u8]) -> Result<Vec<f64>, UnsupportedResidue> {
    seq.iter()
        .map(|&aa| {
            residue_mass(aa).ok_or(UnsupportedResidue {
                residue: char::from(aa),
            })
        })
        .collect()
}

/// Precursor m/z for a peptide of the given residue masses at `charge`.
pub fn precursor_mz(rm: &[f64], charge: i64) -> f64 {
    let total: f64 = rm.iter().sum();
    (total + H2O + charge as f64 * PROTON) / charge as f64
}

/// Fragment m/z matrix, shape `(L-1, ION_TYPES.len())`, matching `chem.fragment_mz_matrix`.
///
/// Row `i` (0-based) is the site after residue `i+1`: b ordinal `i+1`, y ordinal `L-1-i`.
pub fn fragment_mz_matrix(rm: &[f64]) -> Vec<Vec<f64>> {
    let n = rm.len();
    // prefix[i] = sum of residues 0..=i (cumulative), matching fast.py's cumsum.
    let mut prefix = vec![0.0_f64; n];
    let mut acc = 0.0;
    for (p, &m) in prefix.iter_mut().zip(rm.iter()) {
        acc += m;
        *p = acc;
    }
    let total = acc;
    let mut out = Vec::with_capacity(n.saturating_sub(1));
    // Row i is the site after residue i+1: b ordinal i+1, y ordinal L-1-i (ordinals assigned
    // by the caller). prefix[i] = sum residues 0..=i.
    for &pfx in &prefix[..n.saturating_sub(1)] {
        let b_neutral = pfx;
        let y_neutral = total - pfx + H2O;
        let mut row = Vec::with_capacity(ION_TYPES.len());
        for &(is_b, z) in ION_TYPES.iter() {
            let neutral = if is_b { b_neutral } else { y_neutral };
            row.push((neutral + z as f64 * PROTON) / z as f64);
        }
        out.push(row);
    }
    out
}

pub fn mono_mass(rm: &[f64]) -> f64 {
    rm.iter().sum::<f64>() + H2O
}

/// m/z of a single fragment ion. `ordinal` is 1-based.
pub fn fragment_mz(
    rm: &[f64],
    ion: &str,
    ordinal: usize,
    charge: i64,
) -> Result<f64, FragmentError> {
    let n = rm.len();
    if !(1..=n).contains(&ordinal) {
        return Err(FragmentError::OrdinalOutOfRange { ordinal, length: n });
    }
    let neutral = match ion {
        "b" => rm[..ordinal].iter().sum::<f64>(),
        "y" => rm[n - ordinal..].iter().sum::<f64>() + H2O,
        _ => {
            return Err(FragmentError::UnknownIonType {
                ion: ion.to_string(),
            })
        }
    };
    Ok((neutral + charge as f64 * PROTON) / charge as f64)
}

/// (n_fragment_positions, n_ion_types) for a peptide of the given length.
pub fn ms2_target_shape(length: usize) -> (usize, usize) {
    (length.saturating_sub(1), ION_TYPES.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composition::CompositionError;
    use crate::peptide::ModSpecError;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{a} vs {b}");
    }

    #[test]
    fn mono_mass_peptide() {
        let rm = residue_masses(b"PEPTIDE").unwrap();
        approx(mono_mass(&rm), 799.35997, 0.01);
    }

    #[test]
    fn y1_c_terminal_lysine() {
        let rm = residue_masses(b"SAMPLEK").unwrap();
        approx(
            fragment_mz(&rm, "y", 1, 1).unwrap(),
            128.094963 + H2O + PROTON,
            0.001,
        );
    }

    #[test]
    fn b_plus_y_complementarity() {
        let rm = residue_masses(b"SAMPLER").unwrap();
        let n = rm.len();
        let m = mono_mass(&rm);
        for i in 1..n {
            let b = fragment_mz(&rm, "b", i, 1).unwrap();
            let y = fragment_mz(&rm, "y", n - i, 1).unwrap();
            approx(b + y, m + 2.0 * PROTON, 0.001);
        }
    }

    #[test]
    fn fixed_mod_shifts_mass() {
        use crate::peptide::{Peptide, Site};
        let base = mono_mass(&residue_masses(b"ACDEK").unwrap());
        let p = Peptide::new(
            "ACDEK".into(),
            vec![(Site::Residue(1), crate::proforma::unimod_spec(4).unwrap())],
        );
        let modded = p.mono_mass().unwrap();
        approx(modded - base, 57.021_463_723, 1e-6);
    }

    #[test]
    fn target_shape() {
        assert_eq!(ms2_target_shape(7), (6, ION_TYPES.len()));
    }

    #[test]
    fn residue_compositions_match_residue_masses() {
        let masses = crate::unimod::nuclide_masses();
        for aa in b'A'..=b'Z' {
            let Some(expected) = residue_mass(aa) else {
                continue;
            };
            let comp = residue_element_comp(aa).expect("mass-bearing residue needs composition");
            let computed = comp[0] as f64 * masses["C"]
                + comp[1] as f64 * masses["H"]
                + comp[2] as f64 * masses["N"]
                + comp[3] as f64 * masses["O"]
                + comp[4] as f64 * masses["S"]
                + comp[5] as f64 * masses["P"];
            approx(computed, expected, 1e-6);
        }
    }

    #[test]
    fn frozen_modification_deltas() {
        // The canonical PTMs we train on. Their deltas come from the vendored UNIMOD
        // compositions, so a bad table refresh shows up here rather than as a quietly shifted
        // precursor mass.
        let expected: &[(u32, f64)] = &[
            (4, 57.021_463_723),  // Carbamidomethyl
            (35, 15.994_914_622), // Oxidation
            (21, 79.966_331_2),   // Phospho
            (737, 229.162_932_1), // TMT6plex
            (1, 42.010_564_7),    // Acetyl
            (121, 114.042_927_4), // GG
        ];
        for &(accession, delta) in expected {
            let spec = crate::proforma::unimod_spec(accession).unwrap();
            approx(spec.delta_mass().unwrap(), delta, 1e-5);
        }
        assert!(crate::proforma::unimod_spec(999_999).is_err());
    }

    #[test]
    fn uncomputable_mass_is_not_reported_as_an_unknown_modification() {
        // A missing nuclide is not an unknown accession: the two diagnoses send a reader to
        // different files (the UNIMOD table vs. the vendored nuclide table).
        let comp = crate::composition::AtomicComposition::parse("Xx(1)").unwrap();
        let spec = crate::peptide::ModSpec::Formula {
            formula: "Xx".to_string(),
            composition: comp,
            route: crate::peptide::EncodingRoute::Mass,
        };
        let nuclide = "Xx".to_string();
        assert_eq!(
            spec.delta_mass(),
            Err(ModSpecError::Composition(CompositionError::NoNuclideMass {
                nuclide
            }))
        );
    }

    #[test]
    fn out_of_basis_mod_errors_on_element_comp_but_not_mass() {
        // Selenomethionine (UNIMOD 162) carries Se: mass is exact, element comp is refused.
        if let Some(e) = crate::unimod::by_accession(162) {
            assert!(e.comp.mono_mass(crate::unimod::nuclide_masses()).is_ok());
            assert!(e.comp.element_comp().is_err());
        }
    }

    /// Every m/z in the vendored Biognosys transition table, recomputed from our own residue
    /// masses.
    ///
    /// The other tests in this module check our arithmetic against hand-computed constants and
    /// against itself (b + y complementarity). This one checks it against a table nobody here
    /// wrote: if a residue mass, the water term, or the proton were wrong, every test above could
    /// still agree while a real library disagreed with the instrument that produced it.
    ///
    /// The tolerance is 10 mDa, which is not the precision of the arithmetic: it is the accuracy
    /// of the table. This is a QQQ method sheet, printed to two or three decimals and not always
    /// rounded to its own last place; measured against our values the worst row is off by 4.1
    /// mDa. That is still two orders of magnitude below any error this test could plausibly
    /// catch, since the smallest wrong residue mass moves a fragment by about 1 Da, a dropped
    /// water by 18, and a wrong proton term by 1.007.
    #[test]
    fn vendored_transition_mz_matches_our_chemistry() {
        const TABLE: &str =
            include_str!("../../../data/reference_peptides/biognosys_irt_transitions.tsv");
        const VENDOR_ACCURACY: f64 = 0.01;

        let mut checked = 0;
        for (index, line) in TABLE.lines().skip(1).enumerate() {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 12, "bad vendored transition row {}", index + 2);
            let sequence = f[9];
            let rm = residue_masses(sequence.as_bytes()).expect("vendored peptide is parseable");

            let q1: f64 = f[0].parse().expect("Q1 monoisotopic");
            let precursor_charge: i64 = f[5].parse().expect("precursor charge");
            approx(precursor_mz(&rm, precursor_charge), q1, VENDOR_ACCURACY);

            let q3: f64 = f[2].parse().expect("Q3");
            let ion = f[6];
            let fragment_charge: i64 = f[7].parse().expect("fragment charge");
            let ordinal: usize = f[8].parse().expect("fragment number");
            approx(
                fragment_mz(&rm, ion, ordinal, fragment_charge).expect("known ion type"),
                q3,
                VENDOR_ACCURACY,
            );
            checked += 1;
        }
        // The table is vendored, so an empty or truncated one would silently pass everything
        // above by checking nothing. It carries 33 transitions today.
        assert!(checked >= 33, "only {checked} vendored transitions checked");
    }
}
