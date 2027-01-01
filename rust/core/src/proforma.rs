//! Deliberately limited, ProForma-compatible modification grammar.
//!
//! Public input accepts only UNIMOD accessions, signed Dalton deltas, and `Formula:` elemental
//! formulas, and a peptide may open with ProForma 2 global isotope labels (`<13C>`, `<15N>`,
//! `<18O>`, `<D>`), which change its masses and nothing the model sees. Historical names remain an
//! internal serialization detail; accepting them here would make the public syntax depend on a
//! mutable title/alias table.

use std::collections::BTreeSet;
use std::num::ParseIntError;
use std::str::FromStr;

use pest::iterators::Pair;
use pest::Parser;
use pest_derive::Parser;

use crate::composition::{AtomicComposition, CompositionError};
use crate::peptide::{
    EncodingRoute, IsotopeLabel, IsotopeLabels, LabelInsert, ModSpec, Peptide, PeptideError, Site,
};
use crate::unimod::UnknownAccession;

#[derive(Parser)]
#[grammar = "proforma.pest"]
struct ProFormaParser;

/// Which kind of text could not be read, as it was given.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ProformaError {
    #[error("invalid modified peptide {input:?}")]
    Peptide {
        input: String,
        source: NotationError,
    },
    #[error("invalid PROSPECT modified sequence {input:?}")]
    Prospect {
        input: String,
        source: NotationError,
    },
    #[error("invalid modification {input:?}")]
    Modification {
        input: String,
        source: NotationError,
    },
    #[error("invalid modification rule {input:?}")]
    Rule {
        input: String,
        source: NotationError,
    },
}

/// What is wrong with the text a [`ProformaError`] names.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum NotationError {
    #[error(transparent)]
    Syntax(#[from] Box<pest::error::Error<Rule>>),
    #[error(
        "expected a UNIMOD accession (\"UNIMOD:35\"), an elemental formula (\"Formula:H2O\"), or a \
         signed mass delta (\"+15.994915\")"
    )]
    NotADescriptor {
        source: Box<pest::error::Error<Rule>>,
    },
    /// No source for a zero, which is a number.
    #[error("isotope number {text} is not a positive 32-bit integer")]
    IsotopeNumber {
        text: String,
        source: Option<ParseIntError>,
    },
    /// No source for a zero, which is a number.
    #[error("formula cardinality {text} is not a nonzero 32-bit integer")]
    Cardinality {
        text: String,
        source: Option<ParseIntError>,
    },
    #[error("UNIMOD accession {text} is not a 32-bit integer")]
    AccessionNumber { text: String, source: ParseIntError },
    #[error(transparent)]
    UnknownAccession(#[from] UnknownAccession),
    #[error("mass delta {text} must be finite and nonzero")]
    MassDelta { text: String },
    #[error("cannot calculate Formula:{formula} mass")]
    FormulaMass {
        formula: String,
        source: CompositionError,
    },
    #[error(
        "unsupported global label <{label}>; the supported global isotope labels are <13C>, \
         <15N>, <18O> and <D>"
    )]
    UnsupportedLabel { label: String },
    #[error("global label <{label}> repeated")]
    RepeatedLabel { label: String },
    /// A label over atoms that cannot be counted.
    #[error(transparent)]
    Peptide(#[from] PeptideError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModificationTarget {
    Residues(BTreeSet<char>),
    PeptideNTerm,
    PeptideCTerm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModificationRule {
    pub target: ModificationTarget,
    pub spec: ModSpec,
}

fn parse(rule: Rule, input: &str) -> Result<Pair<'_, Rule>, Box<pest::error::Error<Rule>>> {
    let mut parsed = ProFormaParser::parse(rule, input)?;
    Ok(parsed.next().expect("a successful parse is not empty"))
}

/// Fails with `None` for a zero.
fn nonzero<N>(text: &str) -> Result<N, Option<ParseIntError>>
where
    N: FromStr<Err = ParseIntError> + Default + PartialEq,
{
    let value = text.parse().map_err(Some)?;
    if value == N::default() {
        return Err(None);
    }
    Ok(value)
}

fn isotope_number(pair: Pair<'_, Rule>) -> Result<u32, NotationError> {
    nonzero(pair.as_str()).map_err(|source| NotationError::IsotopeNumber {
        text: pair.as_str().to_string(),
        source,
    })
}

fn cardinality(pair: Option<Pair<'_, Rule>>) -> Result<i32, NotationError> {
    let Some(pair) = pair else { return Ok(1) };
    nonzero(pair.as_str()).map_err(|source| NotationError::Cardinality {
        text: pair.as_str().to_string(),
        source,
    })
}

fn parse_formula(pair: Pair<'_, Rule>) -> Result<(String, AtomicComposition), NotationError> {
    let text = pair
        .as_str()
        .strip_prefix("Formula:")
        .expect("formula grammar lost prefix")
        .to_string();
    let mut counts = Vec::new();
    for atom in pair.into_inner() {
        debug_assert_eq!(atom.as_rule(), Rule::formula_atom);
        let atom = atom.into_inner().next().expect("formula atom is empty");
        match atom.as_rule() {
            Rule::natural_atom => {
                let mut fields = atom.into_inner();
                let element = fields.next().expect("natural atom has no element");
                let count = cardinality(fields.next())?;
                counts.push((element.as_str().to_string(), count));
            }
            Rule::isotope_atom => {
                let mut fields = atom.into_inner();
                let isotope =
                    isotope_number(fields.next().expect("isotope atom has no isotope number"))?;
                let element = fields.next().expect("isotope atom has no element");
                let count = cardinality(fields.next())?;
                counts.push((format!("{isotope}{}", element.as_str()), count));
            }
            _ => unreachable!("grammar returned non-atom"),
        }
    }
    Ok((text, AtomicComposition { counts }))
}

/// Build the spec for a UNIMOD accession, choosing its encoder route.
///
/// Shared by the grammar and by the Python binding, so an accession means the same thing however
/// it arrives: as `[UNIMOD:4]` inside a peptide, or as the string `"UNIMOD:4"` for one site.
/// Without that sharing the binding produced a `Named("UNIMOD:4")`, whose mass lookup then failed
/// against a table keyed on titles.
pub fn unimod_spec(accession: u32) -> Result<ModSpec, UnknownAccession> {
    let entry = crate::unimod::require(accession)?;
    let route = match entry.comp.element_comp() {
        Ok(_) => EncodingRoute::Composition,
        Err(reason) => {
            eprintln!(
                "warning: UNIMOD:{accession} ({}) cannot use the composition encoder: \
                 {reason}; using exact {:+.9} Da through the mass encoder",
                entry.title, entry.mono_mass
            );
            EncodingRoute::Mass
        }
    };
    Ok(ModSpec::Unimod { accession, route })
}

fn parse_modification(pair: Pair<'_, Rule>) -> Result<ModSpec, NotationError> {
    debug_assert!(matches!(
        pair.as_rule(),
        Rule::modification | Rule::lone_descriptor
    ));
    let descriptor = pair.into_inner().next().expect("modification is empty");
    match descriptor.as_rule() {
        Rule::unimod => {
            let text = descriptor
                .as_str()
                .strip_prefix("UNIMOD:")
                .expect("UNIMOD grammar lost prefix");
            let accession = text
                .parse()
                .map_err(|source| NotationError::AccessionNumber {
                    text: text.to_string(),
                    source,
                })?;
            Ok(unimod_spec(accession)?)
        }
        Rule::mass_delta => {
            let text = descriptor.as_str();
            let mass: f64 = text.parse().expect("the grammar admits only decimals");
            if !mass.is_finite() || mass == 0.0 {
                return Err(NotationError::MassDelta {
                    text: text.to_string(),
                });
            }
            Ok(ModSpec::MassOnly(mass))
        }
        Rule::formula => {
            let (formula, composition) = parse_formula(descriptor)?;
            let mass = composition
                .mono_mass(crate::unimod::nuclide_masses())
                .map_err(|source| NotationError::FormulaMass {
                    formula: formula.clone(),
                    source,
                })?;
            let route = match composition.element_comp() {
                Ok(_) => EncodingRoute::Composition,
                Err(reason) => {
                    eprintln!(
                        "warning: Formula:{formula} cannot use the composition encoder: \
                         {reason}; using exact {mass:+.9} Da through the mass encoder"
                    );
                    EncodingRoute::Mass
                }
            };
            Ok(ModSpec::Formula {
                formula,
                composition,
                route,
            })
        }
        _ => unreachable!("grammar returned unsupported descriptor"),
    }
}

/// Parse one modification descriptor written *without* its ProForma brackets: `"UNIMOD:4"`,
/// `"Formula:H2O"`, `"+15.994915"`.
///
/// This is the site-at-a-time entry point used by the Python `(site, spec)` tuple API, and it goes
/// through the same grammar rule as a bracketed modification inside a peptide. Sharing the rule is
/// the point: the two ways a modification can arrive cannot drift into two vocabularies.
pub fn parse_descriptor(input: &str) -> Result<ModSpec, ProformaError> {
    descriptor(input).map_err(|source| ProformaError::Modification {
        input: input.to_string(),
        source,
    })
}

fn descriptor(input: &str) -> Result<ModSpec, NotationError> {
    let pair = parse(Rule::lone_descriptor, input)
        .map_err(|source| NotationError::NotADescriptor { source })?;
    parse_modification(pair)
}

pub fn parse_peptide(input: &str) -> Result<Peptide, ProformaError> {
    peptide(input).map_err(|source| ProformaError::Peptide {
        input: input.to_string(),
        source,
    })
}

fn peptide(input: &str) -> Result<Peptide, NotationError> {
    let peptide = parse(Rule::peptide, input)?;
    let mut sequence = String::new();
    let mut mods = Vec::new();
    let mut labels = IsotopeLabels::NATURAL;
    for part in peptide.into_inner() {
        match part.as_rule() {
            Rule::global_label => {
                insert_global_label(&mut labels, part)?;
            }
            Rule::n_term => {
                let modification = part.into_inner().next().expect("empty N-terminal rule");
                mods.push((Site::NTerm, parse_modification(modification)?));
            }
            Rule::c_term => {
                let modification = part.into_inner().next().expect("empty C-terminal rule");
                mods.push((Site::CTerm, parse_modification(modification)?));
            }
            Rule::residue => {
                let mut fields = part.into_inner();
                let aa = fields.next().expect("residue has no amino acid").as_str();
                let index = sequence.len();
                sequence.push_str(aa);
                for modification in fields {
                    mods.push((Site::Residue(index), parse_modification(modification)?));
                }
            }
            Rule::EOI => {}
            _ => unreachable!("grammar returned unsupported peptide part"),
        }
    }
    let peptide = Peptide::new(sequence, mods).with_labels(labels);
    // Refused here, at the boundary, rather than at first mass: a label over a modification
    // whose atoms cannot be counted has no correct mass to defer to.
    for label in labels.iter() {
        peptide.label_counts(label)?;
    }
    Ok(peptide)
}

/// Parse a PROSPECT modified sequence, tolerating the one way PROSPECT departs from ProForma.
///
/// PROSPECT writes an N-terminal modification without the separator that ProForma requires:
/// `[UNIMOD:737]SEQ` rather than `[UNIMOD:737]-SEQ`. Censused over all 2,067,007 distinct
/// PROSPECT peptidoforms, that is the *only* departure. This covers 133,890 sequences. Specifically absent:
/// stacked N-terminal modifications, C-terminal modifications in any spelling, lowercase residues,
/// and non-UNIMOD descriptors. Two modifications on one residue occur (39,574) and are already
/// legal ProForma, needing no repair.
///
/// So the tolerance is one rewrite, applied here and nowhere else, after which the strict parser
/// does the work. Degenerate input is accepted at this boundary only; everything downstream holds
/// the canonical form that [`Peptide::modified_sequence`] emits, and anything PROSPECT did not
/// actually contain stays an error rather than becoming a second dialect to support forever.
pub fn parse_prospect_peptide(input: &str) -> Result<Peptide, ProformaError> {
    peptide(&insert_missing_nterm_separator(input)).map_err(|source| ProformaError::Prospect {
        input: input.to_string(),
        source,
    })
}

/// Insert the ProForma N-terminal separator when a leading modification lacks it.
///
/// Deliberately narrow: it fires only for a single leading `[...]` group that is not already
/// followed by `-`. Stacked leading groups are left alone so the strict parser rejects them, since
/// PROSPECT does not produce them and guessing which one is terminal would be inventing chemistry.
fn insert_missing_nterm_separator(input: &str) -> String {
    let Some(close) = input.find(']') else {
        return input.to_string();
    };
    if !input.starts_with('[') {
        return input.to_string();
    }
    let rest = &input[close + 1..];
    if rest.starts_with('-') || rest.starts_with('[') {
        return input.to_string();
    }
    format!("{}-{}", &input[..=close], rest)
}

/// Add one `<...>` global label to `labels`.
///
/// Every body other than the four supported isotopes is refused by name, never ignored: ignoring
/// it would emit masses for a molecule other than the one written.
fn insert_global_label(
    labels: &mut IsotopeLabels,
    pair: Pair<'_, Rule>,
) -> Result<(), NotationError> {
    assert_eq!(pair.as_rule(), Rule::global_label);
    let body = pair
        .into_inner()
        .next()
        .expect("empty global label")
        .as_str();
    let label =
        IsotopeLabel::from_proforma(body).ok_or_else(|| NotationError::UnsupportedLabel {
            label: body.to_string(),
        })?;
    match labels.insert(label) {
        LabelInsert::Added => Ok(()),
        LabelInsert::AlreadyPresent => Err(NotationError::RepeatedLabel {
            label: body.to_string(),
        }),
    }
}

/// A rule for building a library from a digest: a site modification, or global isotope labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LibraryRule {
    /// `C[UNIMOD:4]`, `[UNIMOD:1]-`: a modification placed on matching sites.
    Site(ModificationRule),
    /// `<15N>`, `<13C><15N>`: labels applied to the whole peptidoform, together.
    Labels(IsotopeLabels),
}

/// Parse a library rule: anything [`parse_modification_rule`] takes, or a run of global labels
/// with no target (`<15N>`, `<13C><15N>`), which apply to every atom of the peptide.
///
/// # Errors
///
/// On syntax errors, unsupported or repeated labels, and anything
/// [`parse_modification_rule`] refuses.
pub fn parse_library_rule(input: &str) -> Result<LibraryRule, ProformaError> {
    library_rule(input).map_err(|source| ProformaError::Rule {
        input: input.to_string(),
        source,
    })
}

fn library_rule(input: &str) -> Result<LibraryRule, NotationError> {
    let outer = parse(Rule::library_rule, input)?;
    let rule = outer.into_inner().next().expect("library rule is empty");
    match rule.as_rule() {
        Rule::global_label_rule => {
            let mut labels = IsotopeLabels::NATURAL;
            for label in rule.into_inner() {
                insert_global_label(&mut labels, label)?;
            }
            assert!(!labels.is_natural());
            Ok(LibraryRule::Labels(labels))
        }
        Rule::n_term_rule | Rule::c_term_rule | Rule::residue_rule => {
            Ok(LibraryRule::Site(site_rule(rule)?))
        }
        _ => unreachable!("grammar returned unsupported library rule"),
    }
}

/// Parse a site modification rule: `STY[UNIMOD:21]`, `[UNIMOD:1]-`, `-[UNIMOD:2]`.
///
/// # Errors
///
/// On syntax errors and unknown modifications. A global label is not a site rule; see
/// [`parse_library_rule`].
pub fn parse_modification_rule(input: &str) -> Result<ModificationRule, ProformaError> {
    modification_rule(input).map_err(|source| ProformaError::Rule {
        input: input.to_string(),
        source,
    })
}

fn modification_rule(input: &str) -> Result<ModificationRule, NotationError> {
    let outer = parse(Rule::modification_rule, input)?;
    let rule = outer
        .into_inner()
        .next()
        .expect("modification rule is empty");
    site_rule(rule)
}

fn site_rule(rule: Pair<'_, Rule>) -> Result<ModificationRule, NotationError> {
    let (target, modification) = match rule.as_rule() {
        Rule::n_term_rule => (
            ModificationTarget::PeptideNTerm,
            rule.into_inner().next().expect("empty N-terminal rule"),
        ),
        Rule::c_term_rule => (
            ModificationTarget::PeptideCTerm,
            rule.into_inner().next().expect("empty C-terminal rule"),
        ),
        Rule::residue_rule => {
            let mut fields = rule.into_inner();
            let residues = fields
                .next()
                .expect("residue rule has no targets")
                .as_str()
                .chars()
                .collect();
            (
                ModificationTarget::Residues(residues),
                fields.next().expect("residue rule has no modification"),
            )
        }
        _ => unreachable!("grammar returned unsupported modification rule"),
    };
    Ok(ModificationRule {
        target,
        spec: parse_modification(modification)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lone_descriptor_keeps_the_parsers_error() {
        assert!(parse_descriptor("UNIMOD:4").is_ok());
        for input in ["UNIMOD:x", "UNIMOD:4junk", "[UNIMOD:4]", ""] {
            let Err(ProformaError::Modification { source, .. }) = parse_descriptor(input) else {
                panic!("{input:?} is no descriptor");
            };
            assert!(matches!(source, NotationError::NotADescriptor { .. }));
        }
    }

    /// A box around a cause would hide its type from a caller that walks the chain.
    #[test]
    fn the_cause_is_found_by_its_type() {
        use std::error::Error;
        let error = parse_peptide("PEPT[foo]K").unwrap_err();
        let cause = error.source().unwrap().downcast_ref::<NotationError>();
        assert!(matches!(cause, Some(NotationError::Syntax(_))));
    }

    #[test]
    fn prospect_tolerance_is_the_missing_nterm_separator_and_nothing_else() {
        // The one departure: 133,890 of PROSPECT's 2,067,007 distinct peptidoforms spell an
        // N-terminal modification without the separator. It must mean the terminus, not residue 0.
        let loose = parse_prospect_peptide("[UNIMOD:737]NWIQYKETIAK[UNIMOD:737]").unwrap();
        let strict = parse_peptide("[UNIMOD:737]-NWIQYKETIAK[UNIMOD:737]").unwrap();
        assert_eq!(loose, strict);
        assert_eq!(loose.mods[0].0, Site::NTerm);
        assert_eq!(loose.sequence, "NWIQYKETIAK");

        // Two modifications on one residue are legal ProForma already, and canonically ordered.
        let stacked = parse_prospect_peptide("[UNIMOD:737]K[UNIMOD:737][UNIMOD:1]LLEEDVK").unwrap();
        assert_eq!(
            stacked.modified_sequence(),
            "[UNIMOD:737]-K[UNIMOD:1][UNIMOD:737]LLEEDVK"
        );

        // Everything PROSPECT does not contain stays an error rather than a second dialect.
        // Stacked N-terminal groups: which one is terminal would have to be guessed.
        assert!(parse_prospect_peptide("[UNIMOD:737][UNIMOD:1]SEQK").is_err());
        assert!(parse_prospect_peptide("seqk").is_err());
        assert!(parse_prospect_peptide("SEQ[Phospho]K").is_err());

        // A C-terminal modification is spelled with its separator or not at all. PROSPECT has
        // none, so tolerating a bare trailing group would silently move it onto the last residue.
        let cterm = parse_prospect_peptide("SEQK-[UNIMOD:21]").unwrap();
        assert_eq!(cterm.mods[0].0, Site::CTerm);
        let on_residue = parse_prospect_peptide("SEQK[UNIMOD:21]").unwrap();
        assert_eq!(on_residue.mods[0].0, Site::Residue(3));
        assert_ne!(cterm, on_residue);
    }

    #[test]
    fn residue_set_rule_targets_every_listed_residue() {
        // `STY[UNIMOD:21]` is the variable-modification notation: one rule, three target residues.
        let rule = parse_modification_rule("STY[UNIMOD:21]").unwrap();
        match rule.target {
            ModificationTarget::Residues(residues) => {
                assert_eq!(residues.into_iter().collect::<String>(), "STY");
            }
            other => panic!("expected a residue set, got {other:?}"),
        }
        assert_eq!(rule.spec.render(), "UNIMOD:21");
    }

    #[test]
    fn parses_unimod_mass_formula_and_unambiguous_termini() {
        let peptide =
            parse_peptide("[UNIMOD:737]-AC[UNIMOD:2057]DM[+15.994915]K-[Formula:H-1N-1O]").unwrap();
        assert_eq!(peptide.sequence, "ACDMK");
        assert_eq!(peptide.mods[0].0, Site::NTerm);
        assert_eq!(peptide.mods[1].0, Site::Residue(1));
        assert_eq!(peptide.mods[2].0, Site::Residue(3));
        assert_eq!(peptide.mods[3].0, Site::CTerm);
    }

    #[test]
    fn isotope_formula_folds_elements_but_keeps_exact_mass() {
        let rule = parse_modification_rule("C[Formula:[13C2][12C-2]H2N]").unwrap();
        let ModSpec::Formula {
            composition, route, ..
        } = rule.spec
        else {
            panic!("expected formula")
        };
        assert_eq!(route, EncodingRoute::Composition);
        assert_eq!(composition.element_comp().unwrap(), [0, 2, 1, 0, 0, 0]);
        let mass = composition
            .mono_mass(crate::unimod::nuclide_masses())
            .unwrap();
        assert!(mass > 18.0);
    }

    #[test]
    fn cyspat_resolves_by_accession_to_composition_and_exact_mass() {
        let rule = parse_modification_rule("C[UNIMOD:2057]").unwrap();
        let ModSpec::Unimod { accession, route } = rule.spec else {
            panic!("expected UniMod modification")
        };
        assert_eq!(accession, 2057);
        assert_eq!(route, EncodingRoute::Composition);
        let entry = crate::unimod::by_accession(accession).unwrap();
        assert_eq!(entry.comp.element_comp().unwrap(), [8, 16, 1, 4, 0, 1]);
        assert!((entry.mono_mass - 221.081_695).abs() < 1e-6);
    }

    #[test]
    fn rejects_names_zero_cardinality_and_missing_terminal_hyphens() {
        assert!(parse_modification_rule("M[Oxidation]").is_err());
        assert!(parse_modification_rule("M[Formula:C0H2]").is_err());
        assert!(parse_peptide("[UNIMOD:737]PEPTIDE").is_err());
    }

    #[test]
    fn a_library_rule_is_a_site_rule_or_a_set_of_global_labels() {
        assert_eq!(
            parse_library_rule("C[UNIMOD:4]").unwrap(),
            LibraryRule::Site(parse_modification_rule("C[UNIMOD:4]").unwrap())
        );
        let LibraryRule::Labels(labels) = parse_library_rule("<15N><13C>").unwrap() else {
            panic!("expected labels");
        };
        assert_eq!(labels.render(), "<13C><15N>");
        for input in ["<2H>", "<15N><15N>", "<15N>C[UNIMOD:4]", "<>", "<15N>-"] {
            assert!(parse_library_rule(input).is_err(), "{input} parsed");
        }
        // The site-rule entry point, which the Python binding uses, takes no labels.
        assert!(parse_modification_rule("<15N>").is_err());
    }
}
