//! The residue orders that turn a target into a decoy.

use std::collections::HashSet;

use msspeculator_core::peptide::{Peptide, Site};

use crate::library::pseudo_reverse_peptide;
use crate::proteome::{Digest, Residues};
use crate::request::Decoys;

/// How many shuffles a target gets to find a free one.
pub(crate) const SHUFFLE_ATTEMPTS: usize = 32;

/// The decoys of a FASTA build: one order per digested peptide, shared by its modified forms and
/// charges.
pub(crate) enum DigestDecoys<'a> {
    None,
    PseudoReverse {
        digest: &'a Digest,
    },
    Shuffle {
        digest: &'a Digest,
        seed: u64,
        /// Hashes of the decoy sequences given out. A clash between two hashes costs a retry,
        /// never a repeated decoy, so eight bytes stand in for the sequence.
        used: HashSet<u64>,
    },
}

pub(crate) enum DecoyOrder {
    PseudoReversed,
    Shuffled(Vec<usize>),
}

impl<'a> DigestDecoys<'a> {
    pub(crate) fn new(decoys: Decoys, digest: &'a Digest) -> Self {
        match decoys {
            Decoys::None => Self::None,
            Decoys::PseudoReverse => Self::PseudoReverse { digest },
            Decoys::Shuffle { seed } => Self::Shuffle {
                digest,
                seed,
                used: HashSet::with_capacity(digest.peptides()),
            },
        }
    }

    /// The order for one digested peptide, or `None` when it gets no decoy. Ask once per peptide,
    /// in digest order: a shuffle depends on the ones given out before it.
    pub(crate) fn order(&mut self, sequence: &str) -> Option<DecoyOrder> {
        match self {
            Self::None => None,
            // Only the target collision has to be checked. Pseudo-reversal pins the termini and
            // turns the interior around, so applying it twice returns the original: it is an
            // involution, therefore injective, therefore two distinct peptides can never reverse
            // to the same decoy. `pseudo_reverse_is_an_involution` pins that.
            Self::PseudoReverse { digest } => (!digest
                .contains(Residues::pseudo_reversed(sequence)))
            .then_some(DecoyOrder::PseudoReversed),
            Self::Shuffle { digest, seed, used } => (0..SHUFFLE_ATTEMPTS).find_map(|attempt| {
                let seed = seed_for(*seed, sequence, 0, attempt as u64);
                let order = shuffle_order(sequence.len(), seed);
                let decoy = reorder(sequence, &order);
                let free = !digest.contains(Residues::target(&decoy))
                    && used.insert(seed_for(0, &decoy, 0, 0));
                free.then_some(DecoyOrder::Shuffled(order))
            }),
        }
    }
}

impl DecoyOrder {
    /// The decoy of one modified form.
    pub(crate) fn apply(&self, peptide: &Peptide) -> Peptide {
        match self {
            Self::PseudoReversed => pseudo_reverse_peptide(peptide),
            Self::Shuffled(order) => reorder_peptide(peptide, order),
        }
    }
}

pub(crate) fn warn_skipped(skipped: usize, decoys: Decoys) {
    if skipped > 0 {
        eprintln!(
            "warning: skipped {skipped} generated decoys with no collision-free {} candidate; targets remain in the library",
            decoys.method()
        );
    }
}

/// Written out rather than taken from `std`, whose hashers may change: the value decides which
/// decoys a library holds, so it has to be the same on every run and platform.
pub(crate) fn seed_for(seed: u64, sequence: &str, charge: i64, attempt: u64) -> u64 {
    let mut state = seed ^ 0xcbf29ce484222325 ^ (charge as u64) ^ attempt;
    for byte in sequence.bytes() {
        state = (state ^ byte as u64).wrapping_mul(0x100000001b3);
    }
    state
}

/// A seeded order for `length` residues that leaves the first and last in place.
pub(crate) fn shuffle_order(length: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..length).collect();
    let mut state = seed;
    for i in (2..length.saturating_sub(1)).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = 1 + (state % i as u64) as usize;
        order.swap(i, j);
    }
    order
}

fn reorder(sequence: &str, order: &[usize]) -> String {
    let residues = sequence.as_bytes();
    order.iter().map(|&index| residues[index] as char).collect()
}

/// The peptide with its residues in another order, each residue modification moved with its
/// residue.
pub(crate) fn reorder_peptide(peptide: &Peptide, order: &[usize]) -> Peptide {
    let mut inverse = vec![0; order.len()];
    for (new, &old) in order.iter().enumerate() {
        inverse[old] = new;
    }
    let mods = peptide
        .mods
        .iter()
        .map(|(site, spec)| {
            let moved = match site {
                Site::Residue(index) => Site::Residue(inverse[*index]),
                other => *other,
            };
            (moved, spec.clone())
        })
        .collect();
    // A decoy is the same molecule rearranged, so it keeps its target's global isotope labels.
    Peptide::new(reorder(&peptide.sequence, order), mods).with_labels(peptide.labels)
}
