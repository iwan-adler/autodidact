//! Monte Carlo tree search guided by the network (PUCT, as in AlphaZero).
//!
//! Each simulation walks down the tree choosing the move with the best
//! Q + U, where U = c * prior * sqrt(parent visits) / (1 + visits). At a new
//! leaf the network gives a value and move priors; the value is backed up the
//! path with its sign flipped at every ply. Terminal positions (mate,
//! stalemate, repetition, 50-move rule, dead material) get their exact value.
use crate::board::{Board, Move};
use crate::game::Game;
use crate::nn::Evaluator;
use crate::rng::Rng;

pub struct Edge {
    pub mv: Move,
    pub prior: f32,
    pub n: u32,
    /// total value from the point of view of the side that plays `mv`
    pub w: f32,
    child: u32,
}

struct Node {
    board: Board,
    key: u64,
    edges: Vec<Edge>,
    n: u32,
    /// exact value of a terminal node (no edges), for its side to move
    term: f32,
}

pub struct Params {
    pub sims: u32,
    pub c_puct: f32,
    pub noise: bool,
    pub dirichlet_alpha: f32,
    pub noise_frac: f32,
}

impl Default for Params {
    fn default() -> Self { Params { sims: 200, c_puct: 1.5, noise: false, dirichlet_alpha: 0.3, noise_frac: 0.25 } }
}

pub struct Search {
    nodes: Vec<Node>,
}

pub struct Result {
    pub moves: Vec<(Move, u32)>,
    /// average value of the root for the side to move
    pub value: f32,
}

impl Search {
    pub fn new() -> Search { Search { nodes: Vec::new() } }

    /// Expand a new node; returns (node index, value for its side to move).
    fn expand(&mut self, b: Board, history: &[u64], ev: &Evaluator) -> (u32, f32) {
        let key = b.key();
        let moves = b.legal_moves();
        let (value, edges) = if moves.is_empty() {
            (if b.in_check() { -1.0 } else { 0.0 }, vec![])
        } else if b.halfmove >= 100 || b.insufficient_material() || history.contains(&key) {
            // a repeated position counts as a draw inside the search
            (0.0, vec![])
        } else {
            let (v, priors) = ev.evaluate(&b, &moves);
            (v, moves.into_iter().zip(priors).map(|(mv, prior)| Edge { mv, prior, n: 0, w: 0.0, child: u32::MAX }).collect())
        };
        self.nodes.push(Node { board: b, key, edges, n: 0, term: value });
        ((self.nodes.len() - 1) as u32, value)
    }

    pub fn run(&mut self, game: &Game, ev: &Evaluator, p: &Params, rng: &mut Rng) -> Result {
        self.nodes.clear();
        let history = &game.keys[..game.keys.len() - 1];
        // the root itself is never scored as a repetition: the game decides that
        let (root, root_v) = self.expand(game.board, &[], ev);
        if p.noise && !self.nodes[0].edges.is_empty() {
            let noise = rng.dirichlet(p.dirichlet_alpha, self.nodes[0].edges.len());
            for (e, x) in self.nodes[0].edges.iter_mut().zip(noise) {
                e.prior = (1.0 - p.noise_frac) * e.prior + p.noise_frac * x;
            }
        }
        let mut path: Vec<(u32, usize)> = Vec::with_capacity(64);
        let mut keys: Vec<u64> = history.to_vec();
        for _ in 0..p.sims {
            path.clear();
            keys.truncate(history.len());
            let mut node = root;
            let leaf_value;
            loop {
                let nd = &self.nodes[node as usize];
                if nd.edges.is_empty() {
                    leaf_value = nd.term;
                    break;
                }
                keys.push(nd.key);
                let sqrt_n = (nd.n.max(1) as f32).sqrt();
                let mut best = 0;
                let mut best_score = f32::NEG_INFINITY;
                for (i, e) in nd.edges.iter().enumerate() {
                    let q = if e.n > 0 { e.w / e.n as f32 } else { 0.0 };
                    let s = q + p.c_puct * e.prior * sqrt_n / (1.0 + e.n as f32);
                    if s > best_score { best_score = s; best = i; }
                }
                path.push((node, best));
                let child = nd.edges[best].child;
                if child == u32::MAX {
                    let b = nd.board.play(nd.edges[best].mv);
                    let (c, v) = self.expand(b, &keys, ev);
                    self.nodes[node as usize].edges[best].child = c;
                    leaf_value = v;
                    break;
                }
                node = child;
            }
            // back up: the value is for the side to move at the leaf
            let mut v = leaf_value;
            for &(n, e) in path.iter().rev() {
                v = -v;
                let nd = &mut self.nodes[n as usize];
                nd.n += 1;
                nd.edges[e].n += 1;
                nd.edges[e].w += v;
            }
        }
        let r = &self.nodes[root as usize];
        let value = if r.n > 0 {
            r.edges.iter().map(|e| e.w).sum::<f32>() / r.n as f32
        } else { root_v };
        Result { moves: r.edges.iter().map(|e| (e.mv, e.n)).collect(), value }
    }
}

impl Default for Search {
    fn default() -> Self { Self::new() }
}

/// Pick a move from visit counts: proportionally to visits^(1/t), or the most visited when t = 0.
pub fn choose(moves: &[(Move, u32)], temperature: f32, rng: &mut Rng) -> Move {
    if temperature <= 0.0 {
        return moves.iter().max_by_key(|(_, n)| *n).unwrap().0;
    }
    let w: Vec<f64> = moves.iter().map(|(_, n)| (*n as f64).powf(1.0 / temperature as f64)).collect();
    let mut x = rng.f64() * w.iter().sum::<f64>();
    for (i, wi) in w.iter().enumerate() {
        x -= wi;
        if x <= 0.0 { return moves[i].0; }
    }
    moves.last().unwrap().0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    fn best(fen: &str, sims: u32) -> String {
        let g = Game::new(Board::from_fen(fen).unwrap());
        let r = Search::new().run(&g, &Evaluator::Blank, &Params { sims, ..Default::default() }, &mut Rng::new(1));
        choose(&r.moves, 0.0, &mut Rng::new(1)).uci()
    }

    #[test]
    fn finds_mate_in_one_without_any_knowledge() {
        // back-rank mate: only exact terminal values guide the search
        assert_eq!(best("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 400), "a1a8");
    }

    #[test]
    fn avoids_stalemating() {
        // Qb6?? would stalemate; any search that sees the draw value avoids it
        let m = best("k7/8/2Q5/8/8/8/8/6K1 w - - 0 1", 400);
        assert_ne!(m, "c6b6");
    }
}
