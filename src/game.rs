//! A game in progress: position plus history, so draws by repetition and the
//! 50-move rule can be detected.
use crate::board::{Board, Move};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    WhiteWins,
    BlackWins,
    Draw,
}

#[derive(Clone)]
pub struct Game {
    pub board: Board,
    pub keys: Vec<u64>,
    pub moves: Vec<Move>,
}

impl Game {
    pub fn new(board: Board) -> Game { Game { keys: vec![board.key()], board, moves: vec![] } }

    pub fn play(&mut self, m: Move) {
        self.board = self.board.play(m);
        self.keys.push(self.board.key());
        self.moves.push(m);
    }

    pub fn repetitions(&self) -> usize {
        let k = *self.keys.last().unwrap();
        self.keys.iter().filter(|&&x| x == k).count()
    }

    /// The result if the game is over (with `legal` the legal moves of the current position).
    pub fn outcome(&self, legal: &[Move], max_plies: usize) -> Option<Outcome> {
        let b = &self.board;
        if legal.is_empty() {
            return Some(if !b.in_check() { Outcome::Draw } else if b.white { Outcome::BlackWins } else { Outcome::WhiteWins });
        }
        if b.halfmove >= 100 || b.insufficient_material() || self.repetitions() >= 3 || self.moves.len() >= max_plies {
            return Some(Outcome::Draw);
        }
        None
    }
}

/// Score of an outcome for the given side: 1 win, 0 draw, -1 loss.
pub fn score(o: Outcome, white: bool) -> f32 {
    match (o, white) {
        (Outcome::Draw, _) => 0.0,
        (Outcome::WhiteWins, true) | (Outcome::BlackWins, false) => 1.0,
        _ => -1.0,
    }
}
