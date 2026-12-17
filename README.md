# Square One - IITG.ai Freshers Recruitment

**Name:** Hardik Singh
**Roll No:** 260103040

## Task 1 - Chess Elo Prediction (`task1/`)
Predicts the White and Black Elo of each game from its move sequence (metric: MAE).

Key findings from the EDA that shaped the solution:
- Valid Elo is 800-1800; sentinels (-1, 0, 100, 9999) and `?`-suffixed provisional ratings hide in string columns.
- White and Black Elo are almost identical (corr 0.993), so the model predicts the game's *average* rating and treats the White-Black gap as a small correction.
- Game length barely correlates with Elo; the signal is in move *quality* and openings.

Pipeline (`solution.ipynb`): EDA -> cleaning (dedupe by `game_id` after row-level cleaning, Elo/result/time-control/num_moves normalization, Elo reconstruction from the opponent) ->
move-replay features with python-chess (captures, checks, castling, piece activity, phases, material swings, engine-free blunder proxies: pieces left en prise, free material missed) ->
SAN n-gram TF-IDF + Ridge stacked out-of-fold into LightGBM (L1 objective) with 5-fold CV -> `submission.csv`.
Seeds are fixed; set `DATA_DIR` in section 1 and run top to bottom.

## Task 2 - Chess Bot (`task2/`, bonus)
Alpha-beta search bot with iterative deepening, quiescence search and a piece-square evaluation. No weights. See `task2/README.md`.
