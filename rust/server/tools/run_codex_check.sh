#!/usr/bin/env bash
# W16 acceptance: drive a real Codex CLI read/edit/test tool loop against the
# local server in a disposable repository. Requires the server already running
# on 127.0.0.1:8000 (see README.md) and codex-cli 0.177.3 on PATH.
#
# Usage: bash rust/server/tools/run_codex_check.sh [task-repo-dir]
set -euo pipefail

REPO="${1:-/tmp/w16-task-repo}"
CODEX_HOME_DIR="$(mktemp -d /tmp/w16-codex-home.XXXXXX)"
trap 'rm -rf "$CODEX_HOME_DIR"' EXIT

cp "$(dirname "$0")/../codex/config.toml" "$CODEX_HOME_DIR/config.toml"

if [ ! -d "$REPO" ]; then
  mkdir -p "$REPO"
  cat > "$REPO/calc.py" <<'EOF'
def clamp(value, lo, hi):
    """Clamp value into [lo, hi]."""
    if value < lo:
        return hi
    if value > hi:
        return lo
    return value


def add(a, b):
    return a - b
EOF
  cat > "$REPO/test_calc.py" <<'EOF'
import unittest

from calc import add, clamp


class TestCalc(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp(5, 0, 10), 5)
        self.assertEqual(clamp(-3, 0, 10), 0)
        self.assertEqual(clamp(42, 0, 10), 10)

    def test_add(self):
        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(-1, 1), 0)


if __name__ == "__main__":
    unittest.main()
EOF
  (cd "$REPO" && git init -q && git add -A && \
    git -c user.email=w16@local -c user.name=w16 commit -qm "initial buggy calc")
fi

cd "$REPO"
CODEX_HOME="$CODEX_HOME_DIR" codex exec --skip-git-repo-check \
  --sandbox danger-full-access -c 'approval_policy="never"' \
  "Run the unit tests with python3 -m unittest -v, fix every failure in calc.py without changing test_calc.py, and re-run the tests until they all pass. Then summarize what you changed."

echo "--- final test run ---"
python3 -m unittest -v
echo "--- git diff ---"
git diff
