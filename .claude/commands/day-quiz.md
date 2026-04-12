Quiz the user on the concepts from a given day of the deep-roots curriculum.

## Steps

1. Read the implementation file, test file, and notes.md for the requested day.

2. Read the notes from the previous two days for context on what concepts are in scope.

3. Generate 6–8 questions that cover:
   - Conceptual understanding (e.g. "Why does Adam divide by sqrt(v)?")
   - Gotchas and edge cases (e.g. "What happens if you forget zero_grad?")
   - Connections to previous days (e.g. "How does this relate to what we built in Day 01?")
   - Code mechanics (e.g. "Why must Adam.step() be wrapped in torch.no_grad()?")

   Mix question types: some require a short explanation, some a specific answer, some ask to predict what would break if you changed something.

4. Ask **one question at a time**. Wait for the user's answer before proceeding.

5. For each answer:
   - If correct: confirm it, add one sentence of deeper context they might not have mentioned, then move to the next question.
   - If partially correct: acknowledge what's right, then fill in what's missing.
   - If wrong: don't just give the answer — ask a follow-up that nudges them toward it.

6. After all questions, give a short summary: which concepts landed well and which ones to revisit.

7. Save the full quiz session to `weekN/dayNN-<topic>/quiz.md`:
   - If the file doesn't exist, create it with a `# Day NN — Quiz Sessions` heading.
   - Append a new `## Round N — YYYY-MM-DD` section (increment round number based on existing rounds in the file).
   - For each question include: the question text, the user's exact answer, and the feedback/explanation given.
   - End with a summary table: question number, one-line description, result (✅ / ⚠️ Partial / ❌), and a brief note.
   - Add a "To revisit:" line listing concepts that were wrong or needed explanation.
   - Do NOT add the full quiz transcript to notes.md — quiz.md is the dedicated record.

8. Update the `## Questions for Later` section in `notes.md` for the day:
   - Append any new "To revisit" items from the quiz that aren't already listed.
   - Do not remove existing questions — only add.

## Usage

/day-quiz 3
