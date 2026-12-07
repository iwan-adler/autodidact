//! Chess rules: board representation, legal move generation, make move, game end.
//!
//! Mailbox board (64 squares, a1 = 0, h8 = 63) with copy-make: `play` returns a
//! new board. Legal moves are pseudo-legal moves that do not leave the king
//! attacked. Verified with perft against published node counts.

pub const EMPTY: i8 = 0;
pub const PAWN: i8 = 1;
pub const KNIGHT: i8 = 2;
pub const BISHOP: i8 = 3;
pub const ROOK: i8 = 4;
pub const QUEEN: i8 = 5;
pub const KING: i8 = 6;

/// A move: from, to and an optional promotion piece (unsigned piece type).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub promo: i8,
}

impl Move {
    pub fn uci(&self) -> String {
        let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, s / 8 + 1);
        let p = match self.promo { KNIGHT => "n", BISHOP => "b", ROOK => "r", QUEEN => "q", _ => "" };
        format!("{}{}{}", sq(self.from), sq(self.to), p)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Board {
    /// piece on each square: positive white, negative black
    pub sq: [i8; 64],
    /// true when white is to move
    pub white: bool,
    /// castling rights: 1 = white king side, 2 = white queen side, 4 = black king side, 8 = black queen side
    pub castle: u8,
    /// en passant target square, or 64
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
}

const KNIGHT_D: [(i8, i8); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING_D: [(i8, i8); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
const DIAG: [(i8, i8); 4] = [(1, 1), (-1, 1), (-1, -1), (1, -1)];
const ORTH: [(i8, i8); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

#[inline]
fn offset(s: u8, df: i8, dr: i8) -> Option<u8> {
    let f = (s % 8) as i8 + df;
    let r = (s / 8) as i8 + dr;
    if (0..8).contains(&f) && (0..8).contains(&r) { Some((r * 8 + f) as u8) } else { None }
}

pub const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Board {
    pub fn start() -> Board { Board::from_fen(START).unwrap() }

    pub fn from_fen(fen: &str) -> Option<Board> {
        let f: Vec<&str> = fen.split_whitespace().collect();
        if f.len() < 4 { return None; }
        let mut sq = [EMPTY; 64];
        let (mut r, mut c) = (7i32, 0i32);
        for ch in f[0].chars() {
            match ch {
                '/' => { r -= 1; c = 0; }
                '1'..='8' => c += ch as i32 - '0' as i32,
                _ => {
                    let t = match ch.to_ascii_lowercase() { 'p' => PAWN, 'n' => KNIGHT, 'b' => BISHOP, 'r' => ROOK, 'q' => QUEEN, 'k' => KING, _ => return None };
                    if !(0..8).contains(&r) || !(0..8).contains(&c) { return None; }
                    sq[(r * 8 + c) as usize] = if ch.is_ascii_uppercase() { t } else { -t };
                    c += 1;
                }
            }
        }
        let mut castle = 0;
        for ch in f[2].chars() {
            castle |= match ch { 'K' => 1, 'Q' => 2, 'k' => 4, 'q' => 8, _ => 0 };
        }
        let ep = if f[3] == "-" { 64 } else {
            let b = f[3].as_bytes();
            (b[1] - b'1') * 8 + (b[0] - b'a')
        };
        Some(Board {
            sq, white: f[1] == "w", castle, ep,
            halfmove: f.get(4).and_then(|s| s.parse().ok()).unwrap_or(0),
            fullmove: f.get(5).and_then(|s| s.parse().ok()).unwrap_or(1),
        })
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for c in 0..8 {
                let p = self.sq[r * 8 + c];
                if p == EMPTY { empty += 1; continue; }
                if empty > 0 { s.push_str(&empty.to_string()); empty = 0; }
                let ch = b" pnbrqk"[p.unsigned_abs() as usize] as char;
                s.push(if p > 0 { ch.to_ascii_uppercase() } else { ch });
            }
            if empty > 0 { s.push_str(&empty.to_string()); }
            if r > 0 { s.push('/'); }
        }
        let mut c = String::new();
        for (bit, ch) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] { if self.castle & bit != 0 { c.push(ch); } }
        if c.is_empty() { c.push('-'); }
        let ep = if self.ep == 64 { "-".to_string() } else { format!("{}{}", (b'a' + self.ep % 8) as char, self.ep / 8 + 1) };
        format!("{} {} {} {} {} {}", s, if self.white { "w" } else { "b" }, c, ep, self.halfmove, self.fullmove)
    }

    #[inline]
    fn ours(&self, p: i8) -> bool { if self.white { p > 0 } else { p < 0 } }
    #[inline]
    fn theirs(&self, p: i8) -> bool { if self.white { p < 0 } else { p > 0 } }

    pub fn king(&self, white: bool) -> u8 {
        let k = if white { KING } else { -KING };
        self.sq.iter().position(|&p| p == k).unwrap_or(64) as u8
    }

    /// Is square `s` attacked by the side `by_white`?
    pub fn attacked(&self, s: u8, by_white: bool) -> bool {
        let sign: i8 = if by_white { 1 } else { -1 };
        // pawns attack diagonally forward, so look backward from s
        let dr = if by_white { -1 } else { 1 };
        for df in [-1, 1] {
            if let Some(t) = offset(s, df, dr) { if self.sq[t as usize] == sign * PAWN { return true; } }
        }
        for (df, dr) in KNIGHT_D {
            if let Some(t) = offset(s, df, dr) { if self.sq[t as usize] == sign * KNIGHT { return true; } }
        }
        for (df, dr) in KING_D {
            if let Some(t) = offset(s, df, dr) { if self.sq[t as usize] == sign * KING { return true; } }
        }
        for (dirs, a, b) in [(DIAG, BISHOP, QUEEN), (ORTH, ROOK, QUEEN)] {
            for (df, dr) in dirs {
                let mut t = s;
                while let Some(n) = offset(t, df, dr) {
                    let p = self.sq[n as usize];
                    if p != EMPTY {
                        if p == sign * a || p == sign * b { return true; }
                        break;
                    }
                    t = n;
                }
            }
        }
        false
    }

    pub fn in_check(&self) -> bool {
        let k = self.king(self.white);
        k < 64 && self.attacked(k, !self.white)
    }

    fn pseudo(&self, out: &mut Vec<Move>) {
        let fwd: i8 = if self.white { 1 } else { -1 };
        let start_rank = if self.white { 1 } else { 6 };
        let promo_rank = if self.white { 7 } else { 0 };
        for s in 0..64u8 {
            let p = self.sq[s as usize];
            if !self.ours(p) { continue; }
            match p.abs() {
                PAWN => {
                    let push = |to: u8, out: &mut Vec<Move>| {
                        if to / 8 == promo_rank {
                            for pr in [QUEEN, ROOK, BISHOP, KNIGHT] { out.push(Move { from: s, to, promo: pr }); }
                        } else {
                            out.push(Move { from: s, to, promo: 0 });
                        }
                    };
                    if let Some(t) = offset(s, 0, fwd) {
                        if self.sq[t as usize] == EMPTY {
                            push(t, out);
                            if s / 8 == start_rank {
                                let t2 = offset(t, 0, fwd).unwrap();
                                if self.sq[t2 as usize] == EMPTY { out.push(Move { from: s, to: t2, promo: 0 }); }
                            }
                        }
                    }
                    for df in [-1, 1] {
                        if let Some(t) = offset(s, df, fwd) {
                            if self.theirs(self.sq[t as usize]) || t == self.ep { push(t, out); }
                        }
                    }
                }
                KNIGHT | KING => {
                    let d = if p.abs() == KNIGHT { &KNIGHT_D } else { &KING_D };
                    for &(df, dr) in d {
                        if let Some(t) = offset(s, df, dr) {
                            if !self.ours(self.sq[t as usize]) { out.push(Move { from: s, to: t, promo: 0 }); }
                        }
                    }
                }
                t => {
                    let dirs: &[(i8, i8)] = match t { BISHOP => &DIAG, ROOK => &ORTH, _ => &KING_D };
                    for &(df, dr) in dirs {
                        let mut c = s;
                        while let Some(n) = offset(c, df, dr) {
                            let q = self.sq[n as usize];
                            if self.ours(q) { break; }
                            out.push(Move { from: s, to: n, promo: 0 });
                            if q != EMPTY { break; }
                            c = n;
                        }
                    }
                }
            }
        }
        // castling: king and rook unmoved (rights), squares between empty, king not passing through check
        let (rank, ks, qs) = if self.white { (0u8, 1, 2) } else { (56u8, 4, 8) };
        let e = rank + 4;
        if self.castle & (ks | qs) != 0 && self.sq[e as usize].abs() == KING && !self.attacked(e, !self.white) {
            if self.castle & ks != 0 && self.sq[(rank + 5) as usize] == EMPTY && self.sq[(rank + 6) as usize] == EMPTY
                && !self.attacked(rank + 5, !self.white) {
                out.push(Move { from: e, to: rank + 6, promo: 0 });
            }
            if self.castle & qs != 0 && (1..4).all(|f| self.sq[(rank + f) as usize] == EMPTY)
                && !self.attacked(rank + 3, !self.white) {
                out.push(Move { from: e, to: rank + 2, promo: 0 });
            }
        }
    }

    /// Board after `m` (assumed pseudo-legal).
    pub fn play(&self, m: Move) -> Board {
        let mut b = *self;
        let p = b.sq[m.from as usize];
        let captured = b.sq[m.to as usize];
        b.sq[m.from as usize] = EMPTY;
        b.sq[m.to as usize] = if m.promo != 0 { m.promo * p.signum() } else { p };
        if p.abs() == PAWN && m.to == self.ep {
            // en passant: the captured pawn sits behind the target square
            let behind = if self.white { m.to - 8 } else { m.to + 8 };
            b.sq[behind as usize] = EMPTY;
        }
        if p.abs() == KING && (m.to as i8 - m.from as i8).abs() == 2 {
            let (rf, rt) = if m.to > m.from { (m.from + 3, m.from + 1) } else { (m.from - 4, m.from - 1) };
            b.sq[rt as usize] = b.sq[rf as usize];
            b.sq[rf as usize] = EMPTY;
        }
        b.ep = if p.abs() == PAWN && (m.to as i8 - m.from as i8).abs() == 16 { (m.from + m.to) / 2 } else { 64 };
        for s in [m.from, m.to] {
            b.castle &= match s { 0 => !2, 4 => !3, 7 => !1, 56 => !8, 60 => !12, 63 => !4, _ => !0 };
        }
        b.halfmove = if p.abs() == PAWN || captured != EMPTY { 0 } else { self.halfmove + 1 };
        if !self.white { b.fullmove += 1; }
        b.white = !self.white;
        b
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut v = Vec::with_capacity(48);
        self.pseudo(&mut v);
        v.retain(|&m| {
            let b = self.play(m);
            let k = b.king(self.white);
            !b.attacked(k, !self.white)
        });
        v
    }

    pub fn parse_move(&self, s: &str) -> Option<Move> {
        self.legal_moves().into_iter().find(|m| m.uci() == s)
    }

    /// Neither side can possibly mate: K v K, K+minor v K.
    pub fn insufficient_material(&self) -> bool {
        let mut minors = 0;
        for &p in &self.sq {
            match p.abs() {
                EMPTY | KING => {}
                KNIGHT | BISHOP => minors += 1,
                _ => return false,
            }
        }
        minors <= 1
    }

    /// 64-bit key for repetition detection (FNV-1a over the position).
    pub fn key(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut eat = |x: u8| { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); };
        for &p in &self.sq { eat(p as u8); }
        eat(self.white as u8); eat(self.castle); eat(self.ep);
        h
    }

    pub fn perft(&self, depth: u32) -> u64 {
        if depth == 0 { return 1; }
        let moves = self.legal_moves();
        if depth == 1 { return moves.len() as u64; }
        moves.iter().map(|&m| self.play(m).perft(depth - 1)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference counts from the Chess Programming Wiki "Perft Results" page.
    fn check(fen: &str, counts: &[u64]) {
        let b = Board::from_fen(fen).unwrap();
        assert_eq!(b.fen().split(' ').take(4).collect::<Vec<_>>(), fen.split(' ').take(4).collect::<Vec<_>>());
        for (d, &n) in counts.iter().enumerate() {
            assert_eq!(b.perft(d as u32 + 1), n, "{fen} depth {}", d + 1);
        }
    }

    #[test]
    fn perft_start() { check(START, &[20, 400, 8902, 197281]); }
    #[test]
    fn perft_kiwipete() { check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862]); }
    #[test]
    fn perft_position3() { check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238]); }
    #[test]
    fn perft_position4() { check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467]); }
    #[test]
    fn perft_position5() { check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379]); }
    #[test]
    fn perft_position6() { check("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", &[46, 2079, 89890]); }
}

impl Board {
    /// Standard algebraic notation (e.g. Nbd7, exd5, O-O, e8=Q+).
    pub fn san(&self, m: Move) -> String {
        let p = self.sq[m.from as usize].abs();
        let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, s / 8 + 1);
        let mut s = if p == KING && (m.to as i8 - m.from as i8).abs() == 2 {
            if m.to > m.from { "O-O".to_string() } else { "O-O-O".to_string() }
        } else {
            let capture = self.sq[m.to as usize] != EMPTY || (p == PAWN && m.to == self.ep);
            let mut s = String::new();
            if p == PAWN {
                if capture { s.push((b'a' + m.from % 8) as char); }
            } else {
                s.push(b"  NBRQK"[p as usize] as char);
                let others: Vec<Move> = self.legal_moves().into_iter()
                    .filter(|o| o.to == m.to && o.from != m.from && self.sq[o.from as usize].abs() == p).collect();
                if !others.is_empty() {
                    if others.iter().all(|o| o.from % 8 != m.from % 8) { s.push((b'a' + m.from % 8) as char); }
                    else if others.iter().all(|o| o.from / 8 != m.from / 8) { s.push((b'1' + m.from / 8) as char); }
                    else { s.push_str(&sq(m.from)); }
                }
            }
            if capture { s.push('x'); }
            s.push_str(&sq(m.to));
            if m.promo != 0 { s.push('='); s.push(b"  NBRQ"[m.promo as usize] as char); }
            s
        };
        let after = self.play(m);
        if after.in_check() { s.push(if after.legal_moves().is_empty() { '#' } else { '+' }); }
        s
    }
}

#[cfg(test)]
mod san_tests {
    use super::*;
    #[test]
    fn san_notation() {
        let b = Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        let san: Vec<String> = b.legal_moves().iter().map(|&m| b.san(m)).collect();
        for s in ["O-O", "O-O-O", "Nxf7", "Qxf6", "dxe6", "Bxa6", "gxh3", "Nb1", "Rb1"] {
            assert!(san.contains(&s.to_string()), "{s} missing from {san:?}");
        }
        assert_eq!(Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap().san(Move { from: 0, to: 56, promo: 0 }), "Ra8#");
    }
}
