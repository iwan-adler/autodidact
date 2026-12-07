//! The network, evaluated in Rust (trained in PyTorch by tools/train.py).
//!
//! Input: 772 binary features from the side to move's point of view (the board
//! is mirrored when black is to move): 12 piece types x 64 squares, plus our
//! and their castling rights. Body: 772 -> 256 -> 128 with ReLU. Heads: a value
//! in [-1, 1] and a policy logit for each from-to square pair (4096), of which
//! only the legal moves are ever computed.
use crate::board::{Board, Move, EMPTY};

pub const INPUTS: usize = 772;
pub const H1: usize = 256;
pub const H2: usize = 128;
pub const POLICY: usize = 4096;

/// Active input features (indices of the 1s).
pub fn features(b: &Board) -> Vec<u16> {
    let mut f = Vec::with_capacity(36);
    for s in 0..64usize {
        let p = b.sq[s];
        if p == EMPTY { continue; }
        let ours = (p > 0) == b.white;
        let sq = if b.white { s } else { s ^ 56 };
        let plane = (p.unsigned_abs() as usize - 1) + if ours { 0 } else { 6 };
        f.push((plane * 64 + sq) as u16);
    }
    let (ok, oq, tk, tq) = if b.white { (1, 2, 4, 8) } else { (4, 8, 1, 2) };
    for (i, bit) in [ok, oq, tk, tq].into_iter().enumerate() {
        if b.castle & bit != 0 { f.push((768 + i) as u16); }
    }
    f
}

/// Policy index of a move, from the mover's point of view. Under-promotions
/// share the index of the queen promotion.
pub fn move_index(b: &Board, m: Move) -> usize {
    let flip = |s: u8| if b.white { s } else { s ^ 56 } as usize;
    flip(m.from) * 64 + flip(m.to)
}

pub struct Net {
    w1: Vec<f32>, // [INPUTS][H1]
    b1: Vec<f32>,
    w2: Vec<f32>, // [H2][H1]
    b2: Vec<f32>,
    wv: Vec<f32>, // [H2]
    bv: f32,
    wp: Vec<f32>, // [POLICY][H2]
    bp: Vec<f32>,
}

impl Net {
    pub fn load(path: &str) -> std::io::Result<Net> {
        let bytes = std::fs::read(path)?;
        let all: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut at = 0;
        let mut take = |n: usize| { let v = all[at..at + n].to_vec(); at += n; v };
        let net = Net {
            w1: take(INPUTS * H1), b1: take(H1), w2: take(H2 * H1), b2: take(H2),
            wv: take(H2), bv: take(1)[0], wp: take(POLICY * H2), bp: take(POLICY),
        };
        if at != all.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "weight file has the wrong size"));
        }
        Ok(net)
    }

    /// Value of the position for the side to move, and a prior for each move in `moves`.
    pub fn evaluate(&self, b: &Board, moves: &[Move]) -> (f32, Vec<f32>) {
        let mut h1 = self.b1.clone();
        for f in features(b) {
            let row = &self.w1[f as usize * H1..(f as usize + 1) * H1];
            for (h, w) in h1.iter_mut().zip(row) { *h += w; }
        }
        for h in h1.iter_mut() { *h = h.max(0.0); }
        let mut h2 = [0f32; H2];
        for (j, out) in h2.iter_mut().enumerate() {
            let row = &self.w2[j * H1..(j + 1) * H1];
            *out = (self.b2[j] + row.iter().zip(&h1).map(|(a, b)| a * b).sum::<f32>()).max(0.0);
        }
        let v = (self.bv + self.wv.iter().zip(&h2).map(|(a, b)| a * b).sum::<f32>()).tanh();
        let logits: Vec<f32> = moves.iter().map(|&m| {
            let i = move_index(b, m);
            self.bp[i] + self.wp[i * H2..(i + 1) * H2].iter().zip(&h2).map(|(a, b)| a * b).sum::<f32>()
        }).collect();
        (v, softmax(&logits))
    }
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

/// Either a trained network or, for generation 0, no knowledge at all:
/// uniform priors and a value of 0 everywhere.
pub enum Evaluator {
    Blank,
    Net(Net),
}

impl Evaluator {
    pub fn evaluate(&self, b: &Board, moves: &[Move]) -> (f32, Vec<f32>) {
        match self {
            Evaluator::Blank => (0.0, vec![1.0 / moves.len() as f32; moves.len()]),
            Evaluator::Net(n) => n.evaluate(b, moves),
        }
    }
    pub fn from_path(path: Option<&str>) -> Evaluator {
        match path {
            None | Some("blank") => Evaluator::Blank,
            Some(p) => Evaluator::Net(Net::load(p).unwrap_or_else(|e| panic!("{p}: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_are_mirrored_for_black() {
        // the same position with colours swapped and the board flipped must look identical to the net
        let w = Board::from_fen("r3k2r/pppq1ppp/2n5/8/8/2N5/PPPQ1PPP/R3K2R w KQkq - 0 1").unwrap();
        let b = Board::from_fen("r3k2r/pppq1ppp/2n5/8/8/2N5/PPPQ1PPP/R3K2R b KQkq - 0 1").unwrap();
        let mut fw = features(&w); fw.sort();
        let mut fb = features(&b); fb.sort();
        assert_eq!(fw, fb);
        let mw: Vec<usize> = w.legal_moves().iter().map(|&m| move_index(&w, m)).collect();
        let mb: Vec<usize> = b.legal_moves().iter().map(|&m| move_index(&b, m)).collect();
        let (mut mw, mut mb) = (mw, mb); mw.sort(); mb.sort();
        assert_eq!(mw, mb);
    }
}
