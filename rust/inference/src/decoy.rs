//! One residue order per stripped target sequence, which makes the decoys of all its precursors.

use std::collections::HashSet;

use msspeculator_core::peptide::{Peptide, Site};

use crate::request::Decoys;

/// How many shuffles a target gets to find a free one.
const SHUFFLE_ATTEMPTS: u64 = 32;

pub(crate) struct DecoyOrders<'a> {
    decoys: Decoys,
    /// Whether the first sequence, a target's, may not have the second as its decoy.
    taken: &'a dyn Fn(&str, &str) -> bool,
    /// Hashes of the shuffles given out. A clash costs a retry, never a repeated decoy.
    used: HashSet<u64>,
    /// The sequence last asked for, its order, and whether that order is free.
    sequence: String,
    order: Vec<usize>,
    free: bool,
    candidate: String,
}

impl<'a> DecoyOrders<'a> {
    /// `targets` is an upper bound on the distinct sequences that will be asked for.
    pub(crate) fn new(
        decoys: Decoys,
        targets: usize,
        taken: &'a dyn Fn(&str, &str) -> bool,
    ) -> Self {
        let shuffles = match decoys {
            Decoys::None | Decoys::PseudoReverse => 0,
            Decoys::Shuffle { seed: _ } => targets,
        };
        Self {
            decoys,
            taken,
            used: HashSet::with_capacity(shuffles),
            sequence: String::new(),
            order: Vec::new(),
            free: false,
            candidate: String::new(),
        }
    }

    /// The order for one target sequence, or `None` when it gets no decoy. Ask for the same
    /// sequence only in a row, and for the sequences in a fixed order: a shuffle depends on those
    /// before it.
    pub(crate) fn find(&mut self, sequence: &str) -> Option<&[usize]> {
        if self.sequence != sequence {
            self.sequence.clear();
            self.sequence.push_str(sequence);
            let attempts = match self.decoys {
                Decoys::None => 0,
                Decoys::PseudoReverse => 1,
                Decoys::Shuffle { seed: _ } => SHUFFLE_ATTEMPTS,
            };
            self.free = (0..attempts).any(|attempt| self.attempt(attempt));
        }
        self.free.then_some(self.order.as_slice())
    }

    fn attempt(&mut self, attempt: u64) -> bool {
        let residues = self.sequence.as_bytes();
        self.order.clear();
        self.order.extend(0..residues.len());
        // The first and last residue stay.
        if let Some(interior) = self.order.get_mut(1..residues.len().saturating_sub(1)) {
            match self.decoys {
                Decoys::None => {}
                Decoys::PseudoReverse => interior.reverse(),
                Decoys::Shuffle { seed } => shuffle(interior, hash(seed ^ attempt, residues)),
            }
        }
        self.candidate.clear();
        let reordered = self.order.iter().map(|&index| residues[index] as char);
        self.candidate.extend(reordered);
        if (self.taken)(&self.sequence, &self.candidate) {
            return false;
        }
        match self.decoys {
            // Reversing twice gives the target back, so no two targets share a reversal.
            Decoys::None | Decoys::PseudoReverse => true,
            Decoys::Shuffle { seed: _ } => self.used.insert(hash(0, self.candidate.as_bytes())),
        }
    }
}

/// Written out rather than taken from `std`: the value decides which decoys a library holds, so it
/// has to be the same on every run, platform and toolchain.
fn hash(seed: u64, residues: &[u8]) -> u64 {
    residues
        .iter()
        .fold(seed ^ 0xcbf29ce484222325, |state, &residue| {
            (state ^ u64::from(residue)).wrapping_mul(0x100000001b3)
        })
}

fn shuffle(interior: &mut [usize], mut state: u64) {
    for i in (1..interior.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        interior.swap(i, (state % (i as u64 + 1)) as usize);
    }
}

/// The peptide with its residues in another order. Residue modifications move with their residue,
/// global labels stay.
pub(crate) fn reorder_peptide(peptide: &Peptide, order: &[usize]) -> Peptide {
    let residues = peptide.sequence.as_bytes();
    assert_eq!(residues.len(), order.len());
    let moved = |site: &Site| match site {
        Site::Residue(index) => {
            let position = order.iter().position(|from| from == index);
            Site::Residue(position.expect("an order holds every residue"))
        }
        Site::NTerm | Site::CTerm => *site,
    };
    let mods = peptide.mods.iter();
    Peptide::new(
        order.iter().map(|&index| residues[index] as char).collect(),
        mods.map(|(site, spec)| (moved(site), spec.clone()))
            .collect(),
    )
    .with_labels(peptide.labels)
}
