#!/bin/sh
# Build dist/yt-to-article, one executable with Python and all packages inside.
set -eu
cd "$(dirname "$0")"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

uv export --quiet --no-dev --no-emit-project --no-hashes --output-file "$work/requirements.txt"
uv build --quiet --wheel --out-dir "$work"

# --venv puts all packages in one folder: mlx looks for the library of mlx-metal beside itself.
# The pip that pex uses by default is too old for the markers of some packages.
uvx pex --requirement "$work/requirements.txt" "$work"/*.whl \
    --console-script yt-to-article \
    --python "$(uv python find 3.13)" \
    --pip-version latest \
    --venv --venv-site-packages-copies \
    --scie eager --scie-only \
    --output-file "$work/yt-to-article" >/dev/null

mkdir -p dist
mv "$work/yt-to-article" dist/yt-to-article
echo "Built dist/yt-to-article ($(du -h dist/yt-to-article | cut -f1 | tr -d ' '))"
