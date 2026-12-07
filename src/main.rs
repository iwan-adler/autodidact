use autodidact::board::Board;
use autodidact::game::{Game, Outcome};
use autodidact::mcts::{choose, Params, Search};
use autodidact::nn::Evaluator;
use autodidact::play::{play_game, self_play, write_samples, Player};
use autodidact::rng::Rng;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

fn arg<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str())
}
fn num(a: &[String], k: &str, d: u64) -> u64 { arg(a, k).map(|s| s.parse().expect(k)).unwrap_or(d) }
fn threads(a: &[String]) -> usize {
    num(a, "--threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as u64) as usize
}

fn player<'a>(spec: &str, ev: &'a Evaluator, sims: u32) -> Player<'a> {
    match spec {
        "random" => Player::Random,
        s if s.starts_with("ab") => Player::AlphaBeta(s[2..].parse().expect("abN")),
        _ => Player::Mcts(ev, sims),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("perft") => {
            let d = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
            let b = a.get(3).map(|f| Board::from_fen(f).expect("bad FEN")).unwrap_or_else(Board::start);
            let t = Instant::now();
            let n = b.perft(d);
            println!("perft({d}) = {n}  ({:.2} s, {:.1} M nodes/s)", t.elapsed().as_secs_f64(), n as f64 / t.elapsed().as_secs_f64() / 1e6);
        }
        Some("selfplay") => {
            // autodidact selfplay --net gen3.bin|blank --games 200 --sims 200 --out games.bin
            let ev = Evaluator::from_path(arg(&a, "--net"));
            let games = num(&a, "--games", 100) as usize;
            let sims = num(&a, "--sims", 200) as u32;
            let seed = num(&a, "--seed", 1);
            let out = Mutex::new(std::io::BufWriter::new(std::fs::File::create(arg(&a, "--out").expect("--out")).unwrap()));
            let next = AtomicUsize::new(0);
            let stats = Mutex::new((0usize, 0usize, 0usize, 0usize, 0usize)); // white, black, draws, plies, positions
            let t = Instant::now();
            std::thread::scope(|s| {
                for th in 0..threads(&a) {
                    let (ev, out, next, stats) = (&ev, &out, &next, &stats);
                    s.spawn(move || {
                        let mut rng = Rng::new(seed * 1000 + th as u64);
                        while next.fetch_add(1, Ordering::Relaxed) < games {
                            let g = self_play(ev, sims, &mut rng);
                            write_samples(&mut *out.lock().unwrap(), &g.samples).unwrap();
                            let mut st = stats.lock().unwrap();
                            match g.outcome { Outcome::WhiteWins => st.0 += 1, Outcome::BlackWins => st.1 += 1, Outcome::Draw => st.2 += 1 }
                            st.3 += g.plies;
                            st.4 += g.samples.len();
                        }
                    });
                }
            });
            out.lock().unwrap().flush().unwrap();
            let st = stats.lock().unwrap();
            println!("{{\"games\": {games}, \"white_wins\": {}, \"black_wins\": {}, \"draws\": {}, \"avg_plies\": {:.1}, \"positions\": {}, \"seconds\": {:.1}}}",
                st.0, st.1, st.2, st.3 as f64 / games as f64, st.4, t.elapsed().as_secs_f64());
        }
        Some("match") => {
            // autodidact match --a gen5.bin --b ab2 --games 100 --sims 200
            let sims = num(&a, "--sims", 200) as u32;
            let (sa, sb) = (arg(&a, "--a").expect("--a"), arg(&a, "--b").expect("--b"));
            let eva = Evaluator::from_path(Some(sa).filter(|s| !s.starts_with("ab") && *s != "random"));
            let evb = Evaluator::from_path(Some(sb).filter(|s| !s.starts_with("ab") && *s != "random"));
            let games = num(&a, "--games", 100) as usize;
            let seed = num(&a, "--seed", 7);
            let next = AtomicUsize::new(0);
            let res = Mutex::new([0usize; 3]); // a wins, draws, b wins
            std::thread::scope(|s| {
                for th in 0..threads(&a) {
                    let (eva, evb, next, res) = (&eva, &evb, &next, &res);
                    s.spawn(move || {
                        let (pa, pb) = (player(sa, eva, sims), player(sb, evb, sims));
                        let mut rng = Rng::new(seed * 7919 + th as u64);
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= games { break; }
                            let a_white = i % 2 == 0;
                            let (o, _) = if a_white { play_game(&pa, &pb, 4, &mut rng) } else { play_game(&pb, &pa, 4, &mut rng) };
                            let r = match (o, a_white) {
                                (Outcome::Draw, _) => 1,
                                (Outcome::WhiteWins, true) | (Outcome::BlackWins, false) => 0,
                                _ => 2,
                            };
                            res.lock().unwrap()[r] += 1;
                        }
                    });
                }
            });
            let r = *res.lock().unwrap();
            let score = (r[0] as f64 + 0.5 * r[1] as f64) / games as f64;
            let elo = if score <= 0.0 || score >= 1.0 { f64::NAN } else { -400.0 * (1.0 / score - 1.0).log10() };
            println!("{{\"a\": \"{sa}\", \"b\": \"{sb}\", \"a_wins\": {}, \"draws\": {}, \"b_wins\": {}, \"score\": {score:.3}, \"elo_diff\": {elo:.0}}}", r[0], r[1], r[2]);
        }
        Some("game") => {
            // autodidact game --white runs/net40.bin --black ab1 --sims 400   -> PGN
            let sims = num(&a, "--sims", 400) as u32;
            let (sw, sb) = (arg(&a, "--white").expect("--white"), arg(&a, "--black").expect("--black"));
            let net = |s: &str| Evaluator::from_path(Some(s).filter(|s| !s.starts_with("ab") && *s != "random"));
            let (ew, eb) = (net(sw), net(sb));
            let (pw, pb) = (player(sw, &ew, sims), player(sb, &eb, sims));
            let mut rng = Rng::new(num(&a, "--seed", 3));
            let (o, g) = play_game(&pw, &pb, 0, &mut rng);
            let result = match o { Outcome::WhiteWins => "1-0", Outcome::BlackWins => "0-1", Outcome::Draw => "1/2-1/2" };
            println!("[White \"{sw}\"]\n[Black \"{sb}\"]\n[Result \"{result}\"]\n");
            let mut b = Board::start();
            let mut line = String::new();
            for (i, &m) in g.moves.iter().enumerate() {
                if i % 2 == 0 { line.push_str(&format!("{}. ", i / 2 + 1)); }
                line.push_str(&b.san(m));
                line.push(' ');
                b = b.play(m);
            }
            println!("{line}{result}");
        }
        Some("uci") => uci(arg(&a, "--net"), num(&a, "--sims", 800) as u32),
        _ => eprintln!("autodidact: chess that teaches itself\n\n  perft DEPTH [FEN]\n  selfplay --net FILE|blank --games N --sims N --out FILE [--threads N]\n  match --a FILE|blank|random|abN --b ... --games N --sims N\n  uci --net FILE [--sims N]        play in any UCI chess GUI"),
    }
}

fn uci(net: Option<&str>, sims: u32) {
    let ev = Evaluator::from_path(net);
    let mut game = Game::new(Board::start());
    let mut search = Search::new();
    let mut rng = Rng::new(1);
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.first().copied() {
            Some("uci") => println!("id name autodidact\nid author iwan-adler\nuciok"),
            Some("isready") => println!("readyok"),
            Some("ucinewgame") => game = Game::new(Board::start()),
            Some("position") => {
                let moves_at = w.iter().position(|&x| x == "moves");
                let b = if w.get(1) == Some(&"fen") {
                    Board::from_fen(&w[2..moves_at.unwrap_or(w.len())].join(" ")).expect("bad FEN")
                } else { Board::start() };
                game = Game::new(b);
                if let Some(i) = moves_at {
                    for m in &w[i + 1..] {
                        let mv = game.board.parse_move(m).expect("illegal move");
                        game.play(mv);
                    }
                }
            }
            Some("go") => {
                let r = search.run(&game, &ev, &Params { sims, ..Default::default() }, &mut rng);
                if r.moves.is_empty() { println!("bestmove 0000"); continue; }
                let m = choose(&r.moves, 0.0, &mut rng);
                let cp = (r.value.clamp(-0.99, 0.99).atanh() * 300.0) as i32;
                println!("info score cp {cp} nodes {sims}\nbestmove {}", m.uci());
            }
            Some("quit") => break,
            _ => {}
        }
        std::io::stdout().flush().unwrap();
    }
}
