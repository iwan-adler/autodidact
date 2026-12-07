# autodidact

A chess engine that has never seen a human game. It starts knowing only the rules
and learns everything else by playing itself, in the style of AlphaZero:
self-play with Monte Carlo tree search, train a network on the results, repeat.

Everything is written from scratch: the move generator, the search, the self-play
pipeline and the network inference are plain Rust with zero dependencies. Training
is a small PyTorch script that exports weights back into the Rust layout.

![learning curve](docs/learning.png)

## Results (honest version)

25 generations, 10,000 self-play games, 1.77 M training positions, about 1.1 hours
on a 4-core cloud VM. Final evaluation is 100 games per pairing at 200 simulations
per move, colours alternated:

| player                       | vs random mover | vs 1-ply material search | vs 2-ply material search | vs its own starting point |
|------------------------------|-----------------|--------------------------|--------------------------|---------------------------|
| generation 0 (rules only)    | 0.78            | 0.08                     | 0.04                     | 0.50                      |
| generation 1                 | 0.66            | 0.20                     | 0.02                     | 0.58                      |
| generation 10                | 0.91            | 0.15                     | 0.06                     | 0.83                      |
| generation 25                | **0.96** (91 wins, 0 losses) | **0.19**    | 0.03                     | **0.86 (+315 Elo)**       |

Score = wins + draws / 2. "Starting point" is the same MCTS with a blank network
(uniform policy, value 0), so it only knows checkmate when the search stumbles on it.

What this shows:

- **It really learns.** Against the identical search with no knowledge, the trained net
  wins 76, draws 20, loses 4. Nothing was given to it but the rules.
- **It is still weak.** A one-ply "grab the most material" search beats it most of
  the time, and two-ply search crushes it. At 800 simulations the score vs 1-ply rises
  to 0.25. The learning curve flattens after roughly generation 10.
- **Why it plateaus:** AlphaZero used 44 million games and 800 simulations per move on
  thousands of TPUs; this is 10,000 games at 200 simulations on 4 CPU cores, with a
  two-layer MLP instead of a deep residual CNN. Value targets are mostly draws
  (games capped at 300 plies), so the value head gets a weak signal. A bigger network,
  more simulations and a replay buffer measured in millions of positions are the
  obvious next steps. The pipeline doesn't change, only the compute.

A full game of the final network against its own starting point is in
[docs/sample-game.pgn](docs/sample-game.pgn). It plays aimlessly in the opening,
then wins material, promotes and delivers mate.

## How it works

### Rules engine (`src/board.rs`)
Mailbox board with full legal move generation: castling, en passant, promotion, pins,
checks, fifty-move rule, threefold repetition, insufficient material. Verified with
**perft** against the standard reference counts:

```
$ autodidact perft 5
perft(5) = 4865609  (0.14 s, 33.7 M nodes/s)
```
The test suite also checks Kiwipete and four more of the standard tricky positions
(castling through check, en passant pins, promotions); Kiwipete depth 4 gives 4,085,603.

### Search (`src/mcts.rs`)
PUCT Monte Carlo tree search exactly as in the AlphaZero paper: the network gives a
prior over moves and a value for the leaf, no random rollouts. During self-play the
root gets Dirichlet noise (alpha 0.3, 25%) and the first 30 plies are sampled in
proportion to visit counts; after that it plays the most-visited move. Checkmate and
stalemate are scored exactly inside the tree. Tests check that it finds mate in one
and avoids stalemating when winning.

### Network (`src/nn.rs`, `tools/train.py`)
772 sparse binary inputs (12 piece planes × 64 squares plus castling rights), always
seen from the side to move, so one network plays both colours. Body 772 → 256 → 128
with ReLU, then a tanh value head and a 4,096-way from-square × to-square policy head.
Because the input is sparse, the first layer is a sum of about 30 weight rows, which
makes inference in Rust fast without SIMD tricks, and only the legal moves'
policy logits are ever computed. Loss: cross-entropy against the MCTS
visit distribution plus MSE against the game result.

### The loop (`tools/loop.py`)
```
self-play 400 games (all cores) -> train on the last 4 generations -> evaluate -> repeat
```
Each generation is evaluated against a random mover, 1- and 2-ply alpha-beta material
search, and the previous generation. Everything is logged to `runs/log.jsonl` (the log of the run above is in `docs/training-log.jsonl`) and the
loop is resumable: kill it at any point and it picks up at the next unfinished generation.

## Usage

```bash
cargo build --release
B=target/release/autodidact

$B perft 5                                         # move generator check
$B match --a nets/net25.bin --b ab1 --games 100     # players: FILE | blank | random | abN
$B game --white nets/net25.bin --black random       # prints a PGN
$B uci --net nets/net25.bin --sims 800             # play it in any UCI GUI (Cute Chess, Arena...)

# train from zero (needs python + torch + numpy)
python tools/loop.py --generations 25 --games 400 --sims 200
python tools/plot.py                               # -> docs/learning.png
```

`cargo test --release` runs the perft suite, SAN output, feature mirroring and the
search tests.

## Layout

```
src/board.rs   rules, move generation, perft, SAN
src/mcts.rs    PUCT search
src/nn.rs      features, move indexing, inference
src/play.rs    players (random, alpha-beta, MCTS), self-play, game recording
src/main.rs    CLI and UCI front end
tools/         training, the self-play loop, plotting
nets/net25.bin final weights (3 MB)
```

## License

MIT
