# Square One - Task 2: Chess Bot

**Name:** Hardik Singh | **Roll No:** 260103040

## Approach
Negamax alpha-beta search with:
- iterative deepening under a 0.65 s per-move cap (best move of the last completed depth is returned)
- check extension and quiescence search on captures/promotions
- MVV-LVA move ordering
- evaluation = material + piece-square tables + endgame king table + mating-net term (push the losing king to the edge)
- repetition avoidance using only positions *this bot* created earlier in the current game
- any exception falls back to a random legal move

## Training data
None. No learned weights, no weights file.

## External code / references
Piece-square values are from the public "Simplified Evaluation Function"
(chessprogramming wiki, Tomasz Michniewski). Everything else is written by me.
No engines, opening books, tablebases, pickle, subprocesses or network access are used.

