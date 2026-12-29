# Demo video script (limit 3:00, aim for 2:50)

Numbers in [brackets] change if the final model changes.

| Time | On screen | Say |
|---|---|---|
| 0:00-0:15 | Title, team name | "This is our entry for Small Brain, Big Reasoning. The task: make a model with under two billion parameters solve logic puzzles, with no outside tools." |
| 0:15-0:40 | README, probe section | "First we built our own test: 1,120 puzzles. Some are the given types, some are harder, and 480 are types we never train on. It shows whether the model learned to reason or only memorised." |
| 0:40-1:05 | Table in the report: given types only against round 1 | "Our first attempt trained only on the given types. It got better at those, but its accuracy on new types fell by more than half. So we changed the data." |
| 1:05-1:35 | A seating puzzle with its worked solution | "Our code writes harder puzzles with step-by-step solutions: try a case, and rule it out. A larger open model solves many other types, and we keep only solutions with the correct answer." |
| 1:35-2:10 | Terminal: solve.py on a few puzzles, then generations.jsonl | "Here is the model running offline. It answers each puzzle several times, and the most common answer wins. No code reads or solves the puzzle; it only compares the model's own answer lines." |
| 2:10-2:40 | `figures/stages.png`, then `figures/votes.png` | "On our own test the score went from 0.33 to [0.60]. Voting alone added about [0.10]. The model has 1.88 billion parameters, and the run stays inside the two-hour limit." |
| 2:40-2:50 | Limits section of the report | "Hard coding and scheduling puzzles are still difficult. Thank you." |

## Recording checklist
- Record the terminal part first; it is the only part that can go wrong.
- Show no email, tokens or account pages.
- Say that the scores are from our own test, not the official one.
- Upload to YouTube as Unlisted.
