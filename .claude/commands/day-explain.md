Explain the code for a given day of the deep-roots curriculum in plain terms.

## Steps

1. Read the implementation file(s) for the requested day.

2. Read the notes from the previous two days to understand what the user already knows coming in.

3. Explain the code using this structure:

   **The thread from previous days** — one short paragraph connecting today's code to what was built before. What's the same idea in a new form? What's the new problem being solved?

   **What we're trying to do** — the goal in one sentence, as if explaining to someone who has never seen the code.

   **The key parts** — go through the most important classes or functions one by one. For each:
   - What it represents conceptually (not just what it does mechanically)
   - The most non-obvious line or decision, explained from first principles
   - How it connects to PyTorch's own abstractions

   **The training loop / execution flow** — walk through what happens when you actually run the file, step by step.

Keep the explanation concrete. Use analogies to previous days' code where helpful. Avoid restating what the code obviously says — focus on the *why* behind each design choice.

## Usage

/day-explain 3
