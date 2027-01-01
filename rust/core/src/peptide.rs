//! Modified peptide. It holds data plus mass/rendering behavior.

use crate::chem::{self, UnsupportedResidue};
use crate::composition::{AtomicComposition, CompositionError};
use crate::proforma::ProformaError;
use crate::unimod::UnknownAccession;

/// Why a modification has no mass or no atoms to count.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ModSpecError {
    #[error(transparent)]
    UnknownAccession(#[from] UnknownAccession),
    #[error(
        "mass delta [{mass:+}] has no elemental composition, so a global isotope label cannot \
         count its {element} atoms; write it as a UNIMOD accession or a Formula"
    )]
    NoComposition { mass: f64, element: String },
    #[error(transparent)]
    Composition(#[from] CompositionError),
}

/// Why a peptide has no masses or model input.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum PeptideError {
    #[error("empty peptide has no residues")]
    Empty,
    #[error(transparent)]
    UnsupportedResidue(#[from] UnsupportedResidue),
    #[error("mod site {index} out of range for length {length}")]
    SiteOutOfRange { index: usize, length: usize },
    #[error("column {column} for mod site {site:?} exceeds token width {width}")]
    TokenWidth {
        site: Site,
        column: usize,
        width: usize,
    },
    #[error(
        "site {site:?} of {peptide} carries both a composition-routed modification and a \
         mass-routed delta ([{}] and [{}]); a single site has one encoder route and therefore \
         cannot carry one of each",
        .modifications[0], .modifications[1]
    )]
    MixedRoutes {
        site: Site,
        peptide: String,
        modifications: Box<[String; 2]>,
    },
    #[error("residue {residue} of {peptide} has {count} {element} atoms after its modifications")]
    NegativeAtoms {
        residue: usize,
        peptide: String,
        element: &'static str,
        count: i64,
    },
    #[error(transparent)]
    Modification(#[from] ModSpecError),
}

/// Where a modification sits. Ordering is deliberate: `derive(Ord)` uses declaration order, so
/// sorting a mods vector already produces N-term → residues → C-term without a custom compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Site {
    NTerm,
    Residue(usize),
    CTerm,
}

/// Modification identity plus its resolved encoder route. Every modification retains an
/// unambiguous UniMod/formula identity, except `MassOnly`, which carries a bare delta rather than
/// inventing a composition for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EncodingRoute {
    Composition,
    Mass,
}

#[derive(Debug, Clone)]
pub enum ModSpec {
    /// Controlled-vocabulary identity, retaining its accession through output.
    Unimod {
        accession: u32,
        route: EncodingRoute,
    },
    /// Public elemental formula, retaining both its spelling and exact isotope composition.
    Formula {
        formula: String,
        composition: AtomicComposition,
        route: EncodingRoute,
    },
    MassOnly(f64),
}

// PartialEq is hand-written (not derived) so it agrees bit-for-bit with Hash and Ord below,
// both of which compare `f64` via `to_bits()`. Derived PartialEq would use IEEE equality
// (-0.0 == 0.0, NaN != NaN), which disagrees with to_bits()-based Hash/Ord and would corrupt
// HashMap/HashSet lookups keyed on Peptide (Python uses Peptide as a dict key and dedup key).
impl PartialEq for ModSpec {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                ModSpec::Unimod {
                    accession: aa,
                    route: ar,
                },
                ModSpec::Unimod {
                    accession: ba,
                    route: br,
                },
            ) => aa == ba && ar == br,
            (
                ModSpec::Formula {
                    formula: af,
                    composition: ac,
                    route: ar,
                },
                ModSpec::Formula {
                    formula: bf,
                    composition: bc,
                    route: br,
                },
            ) => af == bf && ac == bc && ar == br,
            (ModSpec::MassOnly(a), ModSpec::MassOnly(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

impl Eq for ModSpec {}

impl std::hash::Hash for ModSpec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            ModSpec::Unimod { accession, route } => (0u8, accession, route).hash(state),
            ModSpec::Formula {
                formula,
                composition,
                route,
            } => (1u8, formula, composition, route).hash(state),
            ModSpec::MassOnly(m) => (2u8, m.to_bits()).hash(state),
        }
    }
}

impl PartialOrd for ModSpec {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ModSpec {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (
                ModSpec::Unimod {
                    accession: aa,
                    route: ar,
                },
                ModSpec::Unimod {
                    accession: ba,
                    route: br,
                },
            ) => (aa, ar).cmp(&(ba, br)),
            (
                ModSpec::Formula {
                    formula: af,
                    composition: ac,
                    route: ar,
                },
                ModSpec::Formula {
                    formula: bf,
                    composition: bc,
                    route: br,
                },
            ) => (af, &ac.counts, ar).cmp(&(bf, &bc.counts, br)),
            (ModSpec::MassOnly(a), ModSpec::MassOnly(b)) => a.to_bits().cmp(&b.to_bits()),
            (a, b) => a.variant_order().cmp(&b.variant_order()),
        }
    }
}

impl ModSpec {
    fn variant_order(&self) -> u8 {
        match self {
            Self::Unimod { .. } => 0,
            Self::Formula { .. } => 1,
            Self::MassOnly(_) => 2,
        }
    }

    /// Monoisotopic delta in Da. Errors on an unknown accession, or a nuclide
    /// without a mass, rather than contributing zero.
    pub fn delta_mass(&self) -> Result<f64, ModSpecError> {
        match self {
            ModSpec::MassOnly(m) => Ok(*m),
            ModSpec::Unimod { accession, .. } => {
                let entry = crate::unimod::require(*accession)?;
                Ok(entry.comp.mono_mass(crate::unimod::nuclide_masses())?)
            }
            ModSpec::Formula { composition, .. } => {
                Ok(composition.mono_mass(crate::unimod::nuclide_masses())?)
            }
        }
    }

    /// Atoms of `element` with unspecified isotope in this modification's composition: the
    /// atoms a global label on that element (`<15N>` on `N`) makes heavy.
    ///
    /// Only the bare symbol counts. An isotope the composition names explicitly (`15N` in TMT,
    /// `[14N]` in a formula) keeps the isotope it was written with, so a label cannot move it
    /// twice or overrule it. An explicit light isotope with a negative count (`[12C-2]` in
    /// `[13C2][12C-2]`) removes atoms of unspecified isotope from the residue, so it counts.
    ///
    /// # Errors
    ///
    /// For a mass-only delta, which has no composition to count, and for an unknown accession.
    pub fn element_count(&self, element: &str) -> Result<i64, ModSpecError> {
        let composition = match self {
            ModSpec::Unimod { accession, .. } => &crate::unimod::require(*accession)?.comp,
            ModSpec::Formula { composition, .. } => composition,
            ModSpec::MassOnly(mass) => {
                return Err(ModSpecError::NoComposition {
                    mass: *mass,
                    element: element.to_string(),
                })
            }
        };
        let light = match element {
            "C" => "12C",
            "N" => "14N",
            "O" => "16O",
            "H" => "1H",
            _ => "",
        };
        Ok(composition
            .counts
            .iter()
            .filter(|(symbol, count)| symbol == element || (symbol == light && *count < 0))
            .map(|(_, count)| i64::from(*count))
            .sum())
    }

    /// Composition input for the model, or `None` when this modification explicitly routes
    /// through the scalar mass encoder.
    pub fn element_comp(
        &self,
    ) -> Result<Option<[i8; crate::composition::N_ELEMENTS]>, ModSpecError> {
        match self {
            ModSpec::Unimod {
                accession,
                route: EncodingRoute::Composition,
            } => Ok(Some(
                crate::unimod::require(*accession)?.comp.element_comp()?,
            )),
            ModSpec::Formula {
                composition,
                route: EncodingRoute::Composition,
                ..
            } => Ok(Some(composition.element_comp()?)),
            ModSpec::Unimod {
                route: EncodingRoute::Mass,
                ..
            }
            | ModSpec::Formula {
                route: EncodingRoute::Mass,
                ..
            }
            | ModSpec::MassOnly(_) => Ok(None),
        }
    }

    /// Rendered form inside a modified sequence: always a ProForma descriptor, so every
    /// modified sequence we emit parses back through [`crate::proforma::parse_peptide`].
    ///
    /// A consumer that genuinely requires another notation converts at its own boundary rather
    /// than changing this. Peptdeep needs alphabase `Name@Site` names, and that mapping lives in
    /// the teacher wrapper.
    pub fn render(&self) -> String {
        match self {
            ModSpec::Unimod { accession, .. } => format!("UNIMOD:{accession}"),
            ModSpec::Formula { formula, .. } => format!("Formula:{formula}"),
            ModSpec::MassOnly(m) => format!("{m:+}"),
        }
    }
}

/// One ProForma 2 global isotope label (`<15N>PEPTIDEK`): every atom of one element in the
/// peptidoform, modifications and termini included, is the heavy isotope.
///
/// A label changes masses only, never fragmentation. The model input is the unlabelled
/// peptidoform's: labels never reach `tokenize`, so a labelled peptide encodes exactly as its
/// natural twin does.
///
/// `<D>` is applied literally, as the specification defines it: every hydrogen is 2H, labile
/// ones included. In solution the exchangeable hydrogens (amide, amine, hydroxyl, carboxyl)
/// back-exchange with the solvent; that is not modelled here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IsotopeLabel {
    /// `<13C>`: every carbon is 13C.
    Carbon13,
    /// `<15N>`: every nitrogen is 15N.
    Nitrogen15,
    /// `<18O>`: every oxygen is 18O.
    Oxygen18,
    /// `<D>`: every hydrogen is 2H.
    Deuterium,
}

impl IsotopeLabel {
    /// Every label, in the order a modified sequence writes them.
    pub const ALL: [IsotopeLabel; 4] = [
        IsotopeLabel::Carbon13,
        IsotopeLabel::Nitrogen15,
        IsotopeLabel::Oxygen18,
        IsotopeLabel::Deuterium,
    ];

    /// The label a ProForma global isotope body names (`15N` in `<15N>`), or `None`.
    pub fn from_proforma(body: &str) -> Option<Self> {
        match body {
            "13C" => Some(IsotopeLabel::Carbon13),
            "15N" => Some(IsotopeLabel::Nitrogen15),
            "18O" => Some(IsotopeLabel::Oxygen18),
            "D" => Some(IsotopeLabel::Deuterium),
            _ => None,
        }
    }

    /// The ProForma spelling, angle brackets included.
    pub fn render(self) -> &'static str {
        match self {
            IsotopeLabel::Carbon13 => "<13C>",
            IsotopeLabel::Nitrogen15 => "<15N>",
            IsotopeLabel::Oxygen18 => "<18O>",
            IsotopeLabel::Deuterium => "<D>",
        }
    }

    /// The element this label makes heavy, as compositions spell it.
    pub fn element(self) -> &'static str {
        match self {
            IsotopeLabel::Carbon13 => "C",
            IsotopeLabel::Nitrogen15 => "N",
            IsotopeLabel::Oxygen18 => "O",
            IsotopeLabel::Deuterium => "H",
        }
    }

    fn heavy_nuclide(self) -> &'static str {
        match self {
            IsotopeLabel::Carbon13 => "13C",
            IsotopeLabel::Nitrogen15 => "15N",
            IsotopeLabel::Oxygen18 => "18O",
            IsotopeLabel::Deuterium => "2H",
        }
    }

    /// Mass gained per labelled atom (heavy minus light), from the vendored nuclide table.
    pub fn shift_da(self) -> f64 {
        let masses = crate::unimod::nuclide_masses();
        let heavy = masses
            .get(self.heavy_nuclide())
            .expect("nuclide table lacks a label's heavy isotope");
        let light = masses
            .get(self.element())
            .expect("nuclide table lacks a label's element");
        let shift = heavy - light;
        assert!(shift > 0.9, "{self:?} shift {shift}");
        assert!(shift < 2.1, "{self:?} shift {shift}");
        shift
    }

    /// Atoms of this element in the terminal water that residue masses leave out, as
    /// (N-terminal, C-terminal). All of it is C-terminal: fragment m/z puts the whole H2O in
    /// every y ion and none in b ions (b = residues + charge protons).
    fn terminal_counts(self) -> (i64, i64) {
        match self {
            IsotopeLabel::Carbon13 | IsotopeLabel::Nitrogen15 => (0, 0),
            IsotopeLabel::Oxygen18 => (0, 1),
            IsotopeLabel::Deuterium => (0, 2),
        }
    }

    fn bit(self) -> u8 {
        match self {
            IsotopeLabel::Carbon13 => 1,
            IsotopeLabel::Nitrogen15 => 2,
            IsotopeLabel::Oxygen18 => 4,
            IsotopeLabel::Deuterium => 8,
        }
    }
}

/// The set of global isotope labels on a peptidoform; empty means natural abundance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IsotopeLabels {
    mask: u8,
}

/// Whether [`IsotopeLabels::insert`] added a label or found it already there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelInsert {
    Added,
    AlreadyPresent,
}

impl IsotopeLabels {
    pub const NATURAL: IsotopeLabels = IsotopeLabels { mask: 0 };

    pub fn insert(&mut self, label: IsotopeLabel) -> LabelInsert {
        if self.contains(label) {
            LabelInsert::AlreadyPresent
        } else {
            self.mask |= label.bit();
            assert!(self.contains(label));
            LabelInsert::Added
        }
    }

    pub fn contains(self, label: IsotopeLabel) -> bool {
        self.mask & label.bit() != 0
    }

    pub fn is_natural(self) -> bool {
        self.mask == 0
    }

    /// Every label in either set.
    #[must_use]
    pub fn union(self, other: IsotopeLabels) -> IsotopeLabels {
        IsotopeLabels {
            mask: self.mask | other.mask,
        }
    }

    /// Whether the two sets share a label.
    pub fn intersects(self, other: IsotopeLabels) -> bool {
        self.mask & other.mask != 0
    }

    /// The labels present, in [`IsotopeLabel::ALL`] order.
    pub fn iter(self) -> impl Iterator<Item = IsotopeLabel> {
        IsotopeLabel::ALL
            .into_iter()
            .filter(move |label| self.contains(*label))
    }

    /// The ProForma prefix, `<13C><15N>`; empty for natural abundance.
    pub fn render(self) -> String {
        self.iter().map(IsotopeLabel::render).collect()
    }
}

impl FromIterator<IsotopeLabel> for IsotopeLabels {
    fn from_iter<I: IntoIterator<Item = IsotopeLabel>>(labels: I) -> Self {
        let mut set = IsotopeLabels::NATURAL;
        for label in labels {
            set.insert(label);
        }
        set
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Peptide {
    pub sequence: String,
    pub mods: Vec<(Site, ModSpec)>, // normalized: sorted for canonical eq/hash
    /// Global isotope labels; part of identity, since they change every mass.
    pub labels: IsotopeLabels,
}

impl Peptide {
    pub fn new(sequence: String, mut mods: Vec<(Site, ModSpec)>) -> Self {
        mods.sort();
        Self {
            sequence,
            mods,
            labels: IsotopeLabels::NATURAL,
        }
    }

    /// The same peptidoform under these global isotope labels.
    #[must_use]
    pub fn with_labels(self, labels: IsotopeLabels) -> Self {
        Self { labels, ..self }
    }

    pub fn length(&self) -> usize {
        self.sequence.len()
    }

    /// Reject a site that mixes composition-routed and mass-routed modifications.
    ///
    /// Several composition-routed mods on one site are fine (their compositions accumulate),
    /// as are several mass-routed deltas (their masses sum). Mixing the routes is not: they go to
    /// different encoders, and `tokenize::mod_arrays` has exactly one boolean per column to
    /// choose with. Marking the column "named" would drop the mass-only delta from the model
    /// input while it still moves `mono_mass` and every fragment m/z; folding the delta into
    /// the mass channel instead would drop the named mod's composition. Neither is correct, so
    /// refuse. The standing rule here is errors over degradation.
    ///
    /// Checked on `Site`, not on the residue index `residue_masses` folds onto, so this agrees
    /// exactly with `mod_arrays`' notion of a column: an N-term mod and a `Residue(0)` mod are
    /// different sites even though both add to residue 0's mass.
    pub fn validate_mod_specs(&self) -> Result<(), PeptideError> {
        for (i, (site, spec)) in self.mods.iter().enumerate() {
            for (other_site, other) in &self.mods[i + 1..] {
                if site != other_site {
                    continue;
                }
                let mixed = spec.element_comp()?.is_some() != other.element_comp()?.is_some();
                if mixed {
                    return Err(PeptideError::MixedRoutes {
                        site: *site,
                        peptide: self.modified_sequence(),
                        modifications: Box::new([spec.render(), other.render()]),
                    });
                }
            }
        }
        Ok(())
    }

    /// Per-residue masses with every modification's delta folded in. Terminal mods add to the
    /// first / last residue for mass purposes. They occupy their own embedding column, but
    /// chemically they sit on the peptide's ends.
    ///
    /// Refuses the same mixed-spec sites [`Peptide::validate_mod_specs`] describes: a peptide
    /// the tokenizer cannot encode must not be quietly mass-computable here either, or a
    /// library row would carry m/z values for a molecule no model input ever described.
    pub fn residue_masses(&self) -> Result<Vec<f64>, PeptideError> {
        self.validate_mod_specs()?;
        let mut rm = chem::residue_masses(self.sequence.as_bytes())?;
        if rm.is_empty() {
            return Err(PeptideError::Empty);
        }
        for (site, spec) in &self.mods {
            rm[self.site_residue(*site)?] += spec.delta_mass()?;
        }
        for label in self.labels.iter() {
            let shift = label.shift_da();
            let counts = self.label_counts(label)?;
            assert_eq!(counts.len(), rm.len());
            for (mass, count) in rm.iter_mut().zip(counts) {
                *mass += count as f64 * shift;
            }
        }
        Ok(rm)
    }

    /// Atoms per residue that `label` makes heavy, each modification's folded onto the residue
    /// its mass folds onto (see [`Peptide::residue_masses`]).
    ///
    /// Per residue rather than one total because fragments split the peptide: a b ion carries
    /// the atoms of its residues and of the N-terminal modification, a y ion those of its
    /// residues and the C-terminal one. The terminal water folds onto the last residue, because
    /// the fragment formulas count it in every y ion and in no b ion. Charge protons come from the solvent, not the labelled
    /// molecule, and stay light. With every labelled atom on a residue, the residue masses carry
    /// the whole shift into the precursor and every b and y ion. The model emits no neutral
    /// losses; one added later must subtract its lost atoms at their labelled mass.
    ///
    /// # Errors
    ///
    /// On an unsupported residue, a modification without a composition, or a residue whose
    /// modifications would take its atom count below zero.
    pub fn label_counts(&self, label: IsotopeLabel) -> Result<Vec<i64>, PeptideError> {
        let element = crate::composition::ELEMENTS
            .iter()
            .position(|symbol| *symbol == label.element())
            .expect("every label's element is in the model basis");
        let mut counts = Vec::with_capacity(self.sequence.len());
        for aa in self.sequence.bytes() {
            let composition = chem::residue_element_comp(aa).ok_or(UnsupportedResidue {
                residue: char::from(aa),
            })?;
            counts.push(i64::from(composition[element]));
        }
        if counts.is_empty() {
            return Err(PeptideError::Empty);
        }
        let (n_term, c_term) = label.terminal_counts();
        counts[0] += n_term;
        let last = counts.len() - 1;
        counts[last] += c_term;
        for (site, spec) in &self.mods {
            counts[self.site_residue(*site)?] += spec.element_count(label.element())?;
        }
        if let Some(residue) = counts.iter().position(|count| *count < 0) {
            return Err(PeptideError::NegativeAtoms {
                residue,
                peptide: self.modified_sequence(),
                element: label.element(),
                count: counts[residue],
            });
        }
        Ok(counts)
    }

    /// The residue a site's mass folds onto: terminal modifications onto the boundary residues.
    fn site_residue(&self, site: Site) -> Result<usize, PeptideError> {
        let length = self.sequence.len();
        if length == 0 {
            return Err(PeptideError::Empty);
        }
        match site {
            Site::NTerm => Ok(0),
            Site::CTerm => Ok(length - 1),
            Site::Residue(index) => {
                if index < length {
                    Ok(index)
                } else {
                    Err(PeptideError::SiteOutOfRange { index, length })
                }
            }
        }
    }

    pub fn mono_mass(&self) -> Result<f64, PeptideError> {
        Ok(chem::mono_mass(&self.residue_masses()?))
    }

    pub fn precursor_mz(&self, charge: i64) -> Result<f64, PeptideError> {
        Ok((self.mono_mass()? + charge as f64 * chem::PROTON) / charge as f64)
    }

    /// Public rendering is ProForma-shaped and makes terminal placement unambiguous.
    pub fn modified_sequence(&self) -> String {
        let mut out = self.labels.render();
        for (site, spec) in &self.mods {
            if *site == Site::NTerm {
                out.push('[');
                out.push_str(&spec.render());
                out.push(']');
                out.push('-');
            }
        }
        for (i, aa) in self.sequence.chars().enumerate() {
            out.push(aa);
            for (site, spec) in &self.mods {
                if *site == Site::Residue(i) {
                    out.push('[');
                    out.push_str(&spec.render());
                    out.push(']');
                }
            }
        }
        for (site, spec) in &self.mods {
            if *site == Site::CTerm {
                out.push('-');
                out.push('[');
                out.push_str(&spec.render());
                out.push(']');
            }
        }
        out
    }

    /// Parse the strict public modification language.
    pub fn parse(s: &str) -> Result<Self, ProformaError> {
        crate::proforma::parse_peptide(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proforma::NotationError;
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash_of<T: Hash>(v: &T) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    #[test]
    fn mass_only_eq_ord_hash_agree_on_signed_zero() {
        // -0.0 == 0.0 under IEEE float equality, but they're different bit patterns. PartialEq
        // must agree with Ord/Hash (both to_bits()-based), so they must compare UNEQUAL
        // everywhere, including Ord/Hash. A derived (IEEE) PartialEq would disagree here.
        let neg = ModSpec::MassOnly(-0.0);
        let pos = ModSpec::MassOnly(0.0);
        assert_ne!(neg, pos);
        assert_ne!(neg.cmp(&pos), std::cmp::Ordering::Equal);
        assert_ne!(hash_of(&neg), hash_of(&pos));
    }

    #[test]
    fn mass_only_peptide_equals_itself() {
        // Reflexivity: in particular this must hold for NaN, where derived (IEEE) PartialEq
        // would report NaN != NaN and break the Eq contract.
        let p = Peptide::new(
            "PEPTIDE".into(),
            vec![(Site::Residue(0), ModSpec::MassOnly(f64::NAN))],
        );
        let q = Peptide::new(
            "PEPTIDE".into(),
            vec![(Site::Residue(0), ModSpec::MassOnly(f64::NAN))],
        );
        assert_eq!(p, p);
        assert_eq!(p, q);
        assert_eq!(hash_of(&p), hash_of(&q));
    }

    #[test]
    fn sites_sort_nterm_first_cterm_last() {
        let mut v = vec![Site::CTerm, Site::Residue(3), Site::NTerm, Site::Residue(1)];
        v.sort();
        assert_eq!(
            v,
            vec![Site::NTerm, Site::Residue(1), Site::Residue(3), Site::CTerm]
        );
    }

    #[test]
    fn modified_sequence_round_trips_through_our_own_grammar() {
        // The alias names are the dangerous case: `Carbamidomethyl@C` inside ProForma brackets
        // is not a descriptor our grammar accepts, and the PROSPECT reader silently reinterpreted
        // the name's capitals as residues. Emission must therefore be accession-based, and the
        // proof is that parsing our own output reconstructs the same peptide.
        for mods in [
            vec![(Site::Residue(1), crate::proforma::unimod_spec(4).unwrap())],
            vec![(Site::Residue(4), crate::proforma::unimod_spec(35).unwrap())],
            vec![(Site::NTerm, crate::proforma::unimod_spec(737).unwrap())],
            vec![
                (Site::NTerm, crate::proforma::unimod_spec(737).unwrap()),
                (Site::Residue(2), crate::proforma::unimod_spec(21).unwrap()),
            ],
        ] {
            let peptide = Peptide::new("ACDEMK".into(), mods);
            let rendered = peptide.modified_sequence();
            assert!(
                !rendered.contains('@'),
                "emitted {rendered:?} still carries an alphabase-style site suffix"
            );
            let reparsed = crate::proforma::parse_peptide(&rendered)
                .unwrap_or_else(|err| panic!("cannot reparse our own output {rendered:?}: {err}"));
            assert_eq!(reparsed.sequence, peptide.sequence);
            assert_eq!(reparsed.mono_mass().unwrap(), peptide.mono_mass().unwrap());
            assert_eq!(reparsed.modified_sequence(), rendered);
        }
    }

    #[test]
    fn modified_sequence_renders_termini_and_mass_only() {
        let p = Peptide::new(
            "ETTLHLVLR".into(),
            vec![
                (Site::Residue(1), crate::proforma::unimod_spec(21).unwrap()),
                (Site::NTerm, crate::proforma::unimod_spec(737).unwrap()),
            ],
        );
        // Internal names are read, never emitted: output carries accessions so it round-trips.
        assert_eq!(p.modified_sequence(), "[UNIMOD:737]-ET[UNIMOD:21]TLHLVLR");

        let q = Peptide::new(
            "PEPTIDE".into(),
            vec![(Site::Residue(0), ModSpec::MassOnly(79.96633))],
        );
        assert_eq!(q.modified_sequence(), "P[+79.96633]EPTIDE");

        let r = Peptide::new(
            "PEK".into(),
            vec![(Site::CTerm, crate::proforma::unimod_spec(21).unwrap())],
        );
        assert_eq!(r.modified_sequence(), "PEK-[UNIMOD:21]");
    }

    #[test]
    fn terminal_and_side_chain_mods_coexist_on_residue_zero() {
        let p = Peptide::new(
            "KPEPTIDE".into(),
            vec![
                (Site::NTerm, crate::proforma::unimod_spec(737).unwrap()),
                (Site::Residue(0), crate::proforma::unimod_spec(737).unwrap()),
            ],
        );
        assert_eq!(p.mods.len(), 2, "two distinct sites, not one merged mod");
        let base = Peptide::new("KPEPTIDE".into(), vec![]).mono_mass().unwrap();
        let d = crate::proforma::unimod_spec(737)
            .unwrap()
            .delta_mass()
            .unwrap();
        assert!((p.mono_mass().unwrap() - (base + 2.0 * d)).abs() < 1e-6);
    }

    #[test]
    fn mass_only_mod_contributes_its_delta() {
        let base = Peptide::new("PEPTIDE".into(), vec![]).mono_mass().unwrap();
        let p = Peptide::new(
            "PEPTIDE".into(),
            vec![(Site::Residue(2), ModSpec::MassOnly(42.010565))],
        );
        assert!((p.mono_mass().unwrap() - (base + 42.010565)).abs() < 1e-9);
    }

    #[test]
    fn unknown_accession_errors() {
        // A spec can only be built from a real accession, but one constructed directly must still
        // fail loudly rather than contribute a zero delta to the precursor mass.
        let p = Peptide::new(
            "PEK".into(),
            vec![(
                Site::Residue(0),
                ModSpec::Unimod {
                    accession: 999_999,
                    route: EncodingRoute::Composition,
                },
            )],
        );
        assert!(p.mono_mass().is_err());
    }

    #[test]
    fn precursor_mz_charge2() {
        let p = Peptide::new("PEPTIDE".into(), vec![]);
        let expected = (799.35997 + 2.0 * crate::chem::PROTON) / 2.0;
        assert!((p.precursor_mz(2).unwrap() - expected).abs() < 0.01);
    }

    #[test]
    fn parse_roundtrips_modified_sequence() {
        for s in [
            "PEPTIDE",
            "AC[UNIMOD:4]DEM[UNIMOD:35]K",
            "[UNIMOD:737]-ET[UNIMOD:21]TLHLVLR",
            "PEK[UNIMOD:21]",
            "PEK-[UNIMOD:2]",
            "P[+79.96633]EPTIDE",
            "P[Formula:[13C2][12C-2]H2N]EPTIDE",
        ] {
            let p = Peptide::parse(s).unwrap();
            assert_eq!(p.modified_sequence(), s, "roundtrip failed for {s}");
        }
    }

    #[test]
    fn parse_rejects_unclosed_bracket() {
        assert!(Peptide::parse("PEP[Phospho").is_err());
    }

    #[test]
    fn parse_rejects_lowercase_residue() {
        assert!(Peptide::parse("pePTIDE").is_err());
    }

    #[test]
    fn parse_places_sites_where_collate_expects_them() {
        // // The round-trip test cannot distinguish CTerm from Residue(last). Both render the
        // same. Pin the documented choice explicitly, because they occupy different embedding
        // columns.
        let p = Peptide::parse("PEK-[UNIMOD:21]").unwrap();
        assert_eq!(
            p.mods,
            vec![(
                Site::CTerm,
                ModSpec::Unimod {
                    accession: 21,
                    route: EncodingRoute::Composition,
                },
            ),]
        );
        let q = Peptide::parse("[UNIMOD:737]-PEPC[UNIMOD:4]IDER").unwrap();
        assert_eq!(
            q.mods,
            vec![
                (
                    Site::NTerm,
                    ModSpec::Unimod {
                        accession: 737,
                        route: EncodingRoute::Composition,
                    },
                ),
                (
                    Site::Residue(3),
                    ModSpec::Unimod {
                        accession: 4,
                        route: EncodingRoute::Composition,
                    },
                ),
            ]
        );
    }

    #[test]
    fn parse_keeps_co_sited_mods_on_one_site() {
        // Two brackets after one residue are two mods on that residue, not on consecutive
        // ones. The runtime accumulates their compositions into a single encoder call, so the
        // site must be shared.
        let p = Peptide::parse("PEPC[UNIMOD:35][UNIMOD:21]IDER").unwrap();
        assert_eq!(
            p.mods,
            vec![
                (
                    Site::Residue(3),
                    ModSpec::Unimod {
                        accession: 21,
                        route: EncodingRoute::Composition,
                    },
                ),
                (
                    Site::Residue(3),
                    ModSpec::Unimod {
                        accession: 35,
                        route: EncodingRoute::Composition,
                    },
                ),
            ]
        );
        assert_eq!(p.modified_sequence(), "PEPC[UNIMOD:21][UNIMOD:35]IDER");
    }

    #[test]
    fn parse_rejects_empty_and_residue_free_input() {
        assert!(Peptide::parse("").is_err());
        assert!(Peptide::parse("[TMT6plex]").is_err());
    }

    #[test]
    fn parse_rejects_a_bad_mass_delta() {
        assert!(Peptide::parse("PEP[+notanumber]TIDE").is_err());
    }

    #[test]
    fn mods_sorted_canonical_for_eq_hash() {
        let a = Peptide::new(
            "ACDEMK".into(),
            vec![
                (Site::Residue(4), crate::proforma::unimod_spec(35).unwrap()),
                (Site::NTerm, crate::proforma::unimod_spec(737).unwrap()),
            ],
        );
        let b = Peptide::new(
            "ACDEMK".into(),
            vec![
                (Site::NTerm, crate::proforma::unimod_spec(737).unwrap()),
                (Site::Residue(4), crate::proforma::unimod_spec(35).unwrap()),
            ],
        );
        assert_eq!(a, b);
    }

    /// Shifts a peptidoform's labels add over its natural twin: neutral mass, then b2, y1 and
    /// y3 at charge 1, each in Da.
    fn label_shifts(labelled: &str) -> [f64; 4] {
        let heavy = Peptide::parse(labelled).unwrap();
        let light = heavy.clone().with_labels(IsotopeLabels::NATURAL);
        let heavy_masses = heavy.residue_masses().unwrap();
        let light_masses = light.residue_masses().unwrap();
        let fragment = |masses: &[f64], ion: &str, ordinal: usize| {
            chem::fragment_mz(masses, ion, ordinal, 1).unwrap()
        };
        let shifts = [
            heavy.mono_mass().unwrap() - light.mono_mass().unwrap(),
            fragment(&heavy_masses, "b", 2) - fragment(&light_masses, "b", 2),
            fragment(&heavy_masses, "y", 1) - fragment(&light_masses, "y", 1),
            fragment(&heavy_masses, "y", 3) - fragment(&light_masses, "y", 3),
        ];
        // The charge-2 precursor moves by half the neutral shift; protons stay light.
        let mz_shift = heavy.precursor_mz(2).unwrap() - light.precursor_mz(2).unwrap();
        assert!((mz_shift - shifts[0] / 2.0).abs() < 1e-9);
        shifts
    }

    fn assert_shifts(labelled: &str, expected: [f64; 4]) {
        let actual = label_shifts(labelled);
        for (which, (a, e)) in ["precursor", "b2", "y1", "y3"]
            .iter()
            .zip(actual.iter().zip(expected))
        {
            assert!((a - e).abs() < 1e-9, "{labelled} {which}: {a} vs {e}");
        }
    }

    /// Atom counts, by hand, for PEPTIDEK (C40 H65 N9 O16) and three of its fragments:
    /// b2 = PE residues (C10 H14 N2 O4), y1 = K + H2O (C6 H14 N2 O2), y3 = DEK + H2O
    /// (C15 H26 N4 O8); charge protons stay light. Each label shifts each ion by its count times
    /// the shift.
    #[test]
    fn each_global_label_shifts_precursor_and_fragments_by_its_element_count() {
        let counts = |label: IsotopeLabel, precursor: f64, b2: f64, y1: f64, y3: f64| {
            let shift = label.shift_da();
            [precursor * shift, b2 * shift, y1 * shift, y3 * shift]
        };
        assert!((IsotopeLabel::Nitrogen15.shift_da() - 0.997_035).abs() < 1e-6);
        assert_shifts(
            "<13C>PEPTIDEK",
            counts(IsotopeLabel::Carbon13, 40.0, 10.0, 6.0, 15.0),
        );
        assert_shifts(
            "<15N>PEPTIDEK",
            counts(IsotopeLabel::Nitrogen15, 9.0, 2.0, 2.0, 4.0),
        );
        assert_shifts(
            "<18O>PEPTIDEK",
            counts(IsotopeLabel::Oxygen18, 16.0, 4.0, 2.0, 8.0),
        );
        assert_shifts(
            "<D>PEPTIDEK",
            counts(IsotopeLabel::Deuterium, 65.0, 14.0, 14.0, 26.0),
        );

        let carbon = counts(IsotopeLabel::Carbon13, 40.0, 10.0, 6.0, 15.0);
        let nitrogen = counts(IsotopeLabel::Nitrogen15, 9.0, 2.0, 2.0, 4.0);
        let combined: Vec<f64> = carbon.iter().zip(nitrogen).map(|(c, n)| c + n).collect();
        assert_shifts("<13C><15N>PEPTIDEK", combined.try_into().unwrap());
    }

    /// A formula that swaps light atoms for heavy ones (`[13C2][12C-2]`) leaves fewer carbons of
    /// unspecified isotope: C has 3, the swap takes 2 of them.
    #[test]
    fn explicit_light_isotope_removal_reduces_labelled_atoms() {
        let peptide = crate::proforma::parse_peptide("<13C>AC[Formula:[13C2][12C-2]]").unwrap();
        assert_eq!(
            peptide.label_counts(IsotopeLabel::Carbon13).unwrap(),
            [3, 1]
        );
    }

    #[test]
    fn atoms_past_32_bits_are_counted_and_not_encoded() {
        let formula = format!("C{0}C{0}", i32::MAX);
        let peptide =
            crate::proforma::parse_peptide(&format!("<13C>AC[Formula:{formula}]")).unwrap();
        let carbons = 2 * i64::from(i32::MAX);
        assert_eq!(
            peptide.label_counts(IsotopeLabel::Carbon13).unwrap(),
            [3, 3 + carbons]
        );
        let (_, modification) = &peptide.mods[0];
        assert!(matches!(modification, ModSpec::Formula { composition, .. }
            if composition.element_comp()
                == Err(CompositionError::CountTooLarge { element: "C", count: carbons })));
    }

    /// Modification atoms are labelled too, but only those of unspecified isotope: TMT6plex
    /// (H20 C8 13C4 N 15N O2) adds 1 nitrogen and 8 carbons, not 2 and 12; GG (H6 C4 N2 O2) adds
    /// 2 nitrogens. The N-terminal TMT is in every b ion, the GG on the last K in every y ion.
    #[test]
    fn global_labels_count_modification_atoms_of_unspecified_isotope() {
        let nitrogen = IsotopeLabel::Nitrogen15.shift_da();
        assert_shifts(
            "<15N>[UNIMOD:737]-PEPTIDEK[UNIMOD:121]",
            [
                12.0 * nitrogen,
                3.0 * nitrogen,
                4.0 * nitrogen,
                6.0 * nitrogen,
            ],
        );
        let carbon = IsotopeLabel::Carbon13.shift_da();
        assert_shifts(
            "<13C>[UNIMOD:737]-PEPTIDEK[UNIMOD:121]",
            [52.0 * carbon, 18.0 * carbon, 10.0 * carbon, 19.0 * carbon],
        );
        // An explicitly heavy formula atom stays as written; a bare one is labelled.
        let explicit = label_shifts("<15N>PEPTIDEK[Formula:[15N]H]");
        let bare = label_shifts("<15N>PEPTIDEK[Formula:NH]");
        assert!((explicit[0] - 9.0 * nitrogen).abs() < 1e-9);
        assert!((bare[0] - 10.0 * nitrogen).abs() < 1e-9);
    }

    #[test]
    fn global_labels_parse_render_canonically_and_are_part_of_identity() {
        let labelled = Peptide::parse("<15N><13C>PEPC[UNIMOD:4]TIDEK").unwrap();
        assert_eq!(labelled.sequence, "PEPCTIDEK");
        assert!(labelled.labels.contains(IsotopeLabel::Carbon13));
        assert!(labelled.labels.contains(IsotopeLabel::Nitrogen15));
        assert!(!labelled.labels.contains(IsotopeLabel::Oxygen18));
        assert_eq!(
            labelled.modified_sequence(),
            "<13C><15N>PEPC[UNIMOD:4]TIDEK"
        );
        assert_eq!(
            Peptide::parse(&labelled.modified_sequence()).unwrap(),
            labelled
        );
        let natural = Peptide::parse("PEPC[UNIMOD:4]TIDEK").unwrap();
        assert!(natural.labels.is_natural());
        assert_ne!(labelled, natural);
        assert_eq!(labelled.mods, natural.mods);

        let with_nterm = Peptide::parse("<D>[UNIMOD:1]-PEPTIDEK").unwrap();
        assert_eq!(with_nterm.modified_sequence(), "<D>[UNIMOD:1]-PEPTIDEK");
        assert_eq!(with_nterm.mods[0].0, Site::NTerm);
    }

    #[test]
    fn unsupported_or_malformed_global_labels_are_errors() {
        for input in [
            "<13N>PEPTIDEK",
            "<2H>PEPTIDEK",
            "<15n>PEPTIDEK",
            "<[UNIMOD:4]@C>PEPCTIDEK",
            "<>PEPTIDEK",
            "<15N>",
            "<15N><15N>PEPTIDEK",
            "PEP<15N>TIDEK",
            "PEPTIDEK<15N>",
            "<15N PEPTIDEK",
            // A mass-only delta has no composition, so its atoms cannot be counted.
            "<15N>PEPT[+79.966331]IDEK",
        ] {
            assert!(Peptide::parse(input).is_err(), "{input} parsed");
        }
        let label = "13N".to_string();
        assert_eq!(
            Peptide::parse("<13N>PEPTIDEK"),
            Err(ProformaError::Peptide {
                input: "<13N>PEPTIDEK".to_string(),
                source: NotationError::UnsupportedLabel { label },
            })
        );
        // The same delta is fine without a label: only labelling needs its composition.
        assert!(Peptide::parse("PEPT[+79.966331]IDEK").is_ok());
    }

    /// The model sees the unlabelled peptidoform: tokens and every modification channel match
    /// the natural twin's, while the residue masses do not.
    #[test]
    fn model_input_of_a_labelled_peptide_is_its_natural_twins() {
        let labelled =
            Peptide::parse("<13C><15N><18O><D>[UNIMOD:737]-PEPTIDEK[UNIMOD:121]").unwrap();
        let natural = Peptide::parse("[UNIMOD:737]-PEPTIDEK[UNIMOD:121]").unwrap();
        let length = natural.length();
        let labelled_input =
            crate::bucket::bucket_arrays(std::slice::from_ref(&labelled), &[2], length).unwrap();
        let natural_input =
            crate::bucket::bucket_arrays(std::slice::from_ref(&natural), &[2], length).unwrap();
        assert_eq!(labelled_input.tokens, natural_input.tokens);
        assert_eq!(labelled_input.mod_comp, natural_input.mod_comp);
        assert_eq!(labelled_input.mod_mass, natural_input.mod_mass);
        assert_eq!(labelled_input.mod_present, natural_input.mod_present);
        assert_eq!(
            labelled_input.mod_has_composition,
            natural_input.mod_has_composition
        );
        assert_eq!(labelled_input.charge, natural_input.charge);
        assert_ne!(labelled_input.residue_mass, natural_input.residue_mass);
        assert_eq!(
            labelled_input.residue_mass.row(0).to_vec(),
            labelled.residue_masses().unwrap()
        );
    }
}
