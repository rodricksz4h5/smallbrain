# Demo video script (limit 3:00, aim for 2:50)

Numbers in [brackets] must be replaced with the final model's results.

| Time | On screen | Say |
|---|---|---|
| 0:00-0:15 | Title, team name | "This is Small Brain, Big Reasoning. Our task: make a model with under two billion parameters solve logic puzzles, with no outside tools." |
| 0:15-0:40 | Chart: untrained scores by group | "First we built our own test: 1,120 puzzles. Some are the given types, some are harder, and 480 are types we never train on. That shows whether the model reasons or only memorises." |
| 0:40-1:10 | Table: small trial against round 1 | "Our first attempt trained only on the given types. Harder puzzles improved, but accuracy on new types fell by more than half. So we changed the data, not just the amount of training." |
| 1:10-1:45 | A seating puzzle and its worked solution | "We use two sources. Our own code writes harder puzzles with step-by-step solutions, including trying a case and ruling it out. A larger open model solves puzzles of many types, and we keep only solutions with the correct answer." |
| 1:45-2:20 | Terminal: solve.py running on 3 puzzles | "Here is the model answering puzzles it has not seen. It writes short working, then one answer line. No code reads or solves the puzzle." |
| 2:20-2:45 | Results table and chart | "On our own test the score went from 0.33 to [0.453]. The model has 1.88 billion parameters and runs on one GPU in [time]." |
| 2:45-2:50 | What still fails | "Long scheduling puzzles are still hard. Thank you." |

## Recording checklist
- Record the terminal part first; it is the only part that can go wrong.
- Show no email, tokens or account pages.
- Say that the scores are from our own test, not the official one.
