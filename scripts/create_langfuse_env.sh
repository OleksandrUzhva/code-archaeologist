#!/usr/bin/env bash
# Create .env.langfuse with random passwords and keys for a local Langfuse.
# The file stays on this computer: git ignores it, and the script does not print the values.
set -euo pipefail

file="$(dirname "$0")/../.env.langfuse"
if [ -e "$file" ]; then
  echo ".env.langfuse already exists, nothing is changed: new passwords would not fit the old data"
  exit 1
fi

random() { openssl rand -hex "$1"; }

umask 077
cat > "$file" <<END
LANGFUSE_USER_EMAIL=local@example.com
LANGFUSE_USER_PASSWORD=$(random 12)
LANGFUSE_PUBLIC_KEY=pk-lf-$(random 16)
LANGFUSE_SECRET_KEY=sk-lf-$(random 16)
LANGFUSE_POSTGRES_PASSWORD=$(random 16)
LANGFUSE_CLICKHOUSE_PASSWORD=$(random 16)
LANGFUSE_REDIS_PASSWORD=$(random 16)
LANGFUSE_MINIO_PASSWORD=$(random 16)
LANGFUSE_SALT=$(random 16)
LANGFUSE_NEXTAUTH_SECRET=$(random 32)
LANGFUSE_ENCRYPTION_KEY=$(random 32)
END
echo "Created .env.langfuse"
