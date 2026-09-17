#!/bin/sh
set -e

# ==============================================================================
# entrypoint.sh — BananaBot Runtime Permissions & Privilege Dropping
#
# Ensures config and persistence directories created by Docker volume mounts
# are owned by 'bananabot' (UID 1000) before dropping root privileges.
# ==============================================================================

mkdir -p /app/config /app/data/rag /app/data/reminders /app/data/playwright /data/rag /data/reminders
chown -R bananabot:bananabot /app/config /app/data /data 2>/dev/null || true

exec gosu bananabot "$@"
