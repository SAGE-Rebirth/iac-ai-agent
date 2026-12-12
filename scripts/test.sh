#!/usr/bin/env bash
# Runs every test except the browser test, against throwaway containers.
set -euo pipefail
cd "$(dirname "$0")/.."

name="groundplan-test-$$"
trap 'docker rm -fv "$name-db" "$name-validator" >/dev/null 2>&1 || true' EXIT

docker build -q -t groundplan-validator validator
docker run -d --name "$name-db" -e POSTGRES_USER=groundplan -e POSTGRES_PASSWORD=groundplan \
  -e POSTGRES_DB=groundplan_test -p 127.0.0.1::5432 postgres:18-alpine >/dev/null
docker run -d --name "$name-validator" --read-only --tmpfs /tmp --cap-drop ALL \
  -p 127.0.0.1::8090 groundplan-validator >/dev/null
port() { docker port "$1" "$2" | head -1 | sed 's/.*://'; }
until docker exec "$name-db" pg_isready -q -h 127.0.0.1 -U groundplan; do sleep 0.5; done
until curl -fsS "http://127.0.0.1:$(port "$name-validator" 8090)/healthz" >/dev/null 2>&1; do sleep 0.5; done

echo "== Validator"
# Test packages are installed in a temporary folder, because the image only has runtime ones.
# Pinned to the versions in validator/uv.lock. Starlette's test client needs httpx2.
docker run --rm -v "$PWD/validator/tests:/srv/tests:ro" --tmpfs /tmp:exec groundplan-validator sh -c \
  'HOME=/tmp uv pip install -q --no-cache --python /srv/.venv --target /tmp/dev pytest==9.2.0 httpx2==2.18.1 &&
   PYTHONPATH=/tmp/dev:/srv python -m pytest -q -p no:cacheprovider /srv/tests'

echo "== Backend"
(cd backend && TEST_DATABASE_URL="postgresql+psycopg://groundplan:groundplan@127.0.0.1:$(port "$name-db" 5432)/groundplan_test" \
  TEST_VALIDATOR_URL="http://127.0.0.1:$(port "$name-validator" 8090)" uv run pytest)

echo "== Frontend"
(cd frontend && npm test)
