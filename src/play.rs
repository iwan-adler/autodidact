//! Players, self-play data generation and matches.
use crate::board::{Board, Move};
use crate::game::{score, Game, Outcome};
use crate::mcts::{choose, Params, Search};
use crate::nn::{features, move_index, Evaluator};
use crate::rng::Rng;

pub const MAX_PLIES: usize = 300;

pub enum Player<'a> {
    Random,
    /// Material-counting alpha-beta search of the given depth (a classical baseline).
    AlphaBeta(u32),
    Mcts(&'a Evaluator, u32),
}

impl Player<'_> {
    pub fn name(&self) -> String {
        match self {
            Player::Random => "random".into(),
            Player::AlphaBeta(d) => format!("alphabeta-{d}"),
            Player::Mcts(_, s) => format!("mcts-{s}"),
        }
    }

    pub fn pick(&self, g: &Game, legal: &[Move], search: &mut Search, rng: &mut Rng, temperature: f32) -> Move {
        match self {
            Player::Random => legal[rng.below(legal.len())],
            Player::AlphaBeta(d) => alphabeta_move(&g.board, legal, *d, rng),
            Player::Mcts(ev, sims) => {
                let r = search.run(g, ev, &Params { sims: *sims, ..Default::default() }, rng);
                choose(&r.moves, temperature, rng)
            }
        }
    }
}

// ---------------------------------------------------------------- classical baseline
fn material(b: &Board) -> i32 {
    let v = [0, 100, 320, 330, 500, 900, 0];
    let s: i32 = b.sq.iter().map(|&p| p.signum() as i32 * v[p.unsigned_abs() as usize]).sum();
    if b.white { s } else { -s }
}

fn negamax(b: &Board, depth: u32, mut alpha: i32, beta: i32) -> i32 {
    let moves = b.legal_moves();
    if moves.is_empty() { return if b.in_check() { -100_000 - depth as i32 } else { 0 }; }
    if depth == 0 { return material(b); }
    for m in moves {
        let v = -negamax(&b.play(m), depth - 1, -beta, -alpha);
        if v >= beta { return v; }
        alpha = alpha.max(v);
    }
    alpha
}

fn alphabeta_move(b: &Board, legal: &[Move], depth: u32, rng: &mut Rng) -> Move {
    let mut best = i32::MIN;
    let mut choices = vec![];
    for &m in legal {
        let v = -negamax(&b.play(m), depth - 1, -1_000_000, 1_000_000);
        if v > best { best = v; choices.clear(); }
        if v == best { choices.push(m); }
    }
    choices[rng.below(choices.len())]
}

// ---------------------------------------------------------------- self-play
/// One training position: active features, legal move indices with visit
/// fractions, and the final result from the side to move's point of view.
pub struct Sample {
    pub features: Vec<u16>,
    pub policy: Vec<(u16, f32)>,
    pub z: f32,
}

pub struct SelfPlayGame {
    pub samples: Vec<Sample>,
    pub outcome: Outcome,
    pub plies: usize,
}

pub fn self_play(ev: &Evaluator, sims: u32, rng: &mut Rng) -> SelfPlayGame {
    let mut g = Game::new(Board::start());
    let mut search = Search::new();
    let mut pending: Vec<(Vec<u16>, Vec<(u16, f32)>, bool)> = vec![];
    let params = Params { sims, noise: true, ..Default::default() };
    let outcome = loop {
        let legal = g.board.legal_moves();
        if let Some(o) = g.outcome(&legal, MAX_PLIES) { break o; }
        let r = search.run(&g, ev, &params, rng);
        let total: u32 = r.moves.iter().map(|(_, n)| n).sum();
        let mut policy: Vec<(u16, f32)> = vec![];
        for &(m, n) in &r.moves {
            let i = move_index(&g.board, m) as u16;
            // under-promotions share an index with the queen promotion
            if let Some(e) = policy.iter_mut().find(|(j, _)| *j == i) { e.1 += n as f32 / total as f32; } else { policy.push((i, n as f32 / total as f32)); }
        }
        pending.push((features(&g.board), policy, g.board.white));
        let t = if g.moves.len() < 30 { 1.0 } else { 0.0 };
        let m = choose(&r.moves, t, rng);
        g.play(m);
    };
    SelfPlayGame {
        samples: pending.into_iter().map(|(features, policy, white)| Sample { features, policy, z: score(outcome, white) }).collect(),
        outcome,
        plies: g.moves.len(),
    }
}

pub fn write_samples(out: &mut impl std::io::Write, samples: &[Sample]) -> std::io::Result<()> {
    for s in samples {
        out.write_all(&[s.features.len() as u8, s.policy.len() as u8])?;
        out.write_all(&s.z.to_le_bytes())?;
        for f in &s.features { out.write_all(&f.to_le_bytes())?; }
        for (i, p) in &s.policy { out.write_all(&i.to_le_bytes())?; out.write_all(&p.to_le_bytes())?; }
    }
    Ok(())
}

// ---------------------------------------------------------------- matches
/// Play one game; the first `random_plies` plies are random to vary openings.
pub fn play_game(white: &Player, black: &Player, random_plies: usize, rng: &mut Rng) -> (Outcome, Game) {
    let mut g = Game::new(Board::start());
    let mut search = Search::new();
    loop {
        let legal = g.board.legal_moves();
        if let Some(o) = g.outcome(&legal, MAX_PLIES) { return (o, g); }
        let m = if g.moves.len() < random_plies {
            legal[rng.below(legal.len())]
        } else {
            let p = if g.board.white { white } else { black };
            p.pick(&g, &legal, &mut search, rng, 0.0)
        };
        g.play(m);
    }
}
