# Contributing

1. Never commit straight to `main`.
2. Create a branch from the latest `main`:
   ```bash
   git checkout main && git pull
   git checkout -b <yourname>/<short-topic>     # e.g. rafi/eda-plots
   ```
3. Commit from **your own GitHub account** (`git config user.name` / `user.email`).
4. Push and open a pull request into `main`. Fill in the PR template.
5. At least one teammate reviews and approves before merging.
6. Instructor feedback arrives as GitHub Issues. Fix them in a PR whose description says `Fixes #N`.

## Rules

- Do not commit data files, model checkpoints or `outputs/`. They are in `.gitignore`.
- Report every new model's dev score in the README results table, with the exact command used.
- Keep the rule: each row is predicted from its own `text` only. No use of `prompt_id` at inference.
