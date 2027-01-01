#!/usr/bin/env bash
# Prepares the repository the demo recording runs in: the hello example on `main`,
# with a baseline run already recorded. Usage: docs/demo/setup.sh DIR
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
demo=${1:?usage: setup.sh DIR}

rm -rf "$demo"
mkdir -p "$demo"
cp -R "$root/examples/hello/evals" "$root/examples/hello/support_bot.py" "$demo/"
cd "$demo"
git init -q -b main
# The recording commits too, so the identity must live in the repo config.
git config user.name demo
git config user.email demo@example.com
git add -A
git commit -q -m "support bot"
evalsentry run -n 10 > /dev/null
