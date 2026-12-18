# deep-learning-from-scratch-1 environment

Python 3.13, NumPy 2.x, Matplotlib, Pillow, marimo. No IDE and no API key required.

    docker compose up --build --watch
    # open http://localhost:2718

Verify (unrelated to the book's exercises):

    docker compose run --rm marimo python scripts/verify_env.py
    docker compose ps           # marimo should become "healthy"

Auto-reload: project is bind-mounted, imported .py modules auto-rerun cells,
and `--watch` rebuilds the image if Dockerfile / requirements.txt / marimo.toml change.
Put MNIST files in `dataset/` (kept on your disk, git-ignored).

## Asking AI (Claude Code via marimo pair, uses your Claude plan)

On your Mac (needs bash, curl, jq, and Claude Code):

    claude plugin marketplace add marimo-team/marimo-pair
    claude plugin install marimo-pair@marimo-pair

With the container running, start `claude` in this folder and say:
`/marimo-pair pair with me on <notebook>.py`
The server runs with --no-token so the agent can find it.
