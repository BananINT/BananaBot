#!/bin/sh
# entrypoint.sh — firewall for the MCP servers, then the supervisor.
#
# The servers may use the internet, and nothing else: not the local network,
# not the bot, not the supervisor, not one another. This container exists to
# hold code nobody vouches for, so without a firewall it does not start.
set -e

IPT=""
for candidate in iptables iptables-nft iptables-legacy; do
    if "$candidate" -L OUTPUT -n >/dev/null 2>&1; then
        IPT="$candidate"
        break
    fi
done
if [ -z "$IPT" ]; then
    echo "[mcp-entrypoint] No working iptables (NET_ADMIN missing?): refusing to start without a firewall." >&2
    exit 1
fi

$IPT -F OUTPUT
# Answers to whoever connected in: the bot, which is alone on this network.
$IPT -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED --ctdir REPLY -j ACCEPT
# Docker's DNS. Its address is a loopback one, so any local port answers on it
# too; only traffic Docker redirected to its resolver is let through.
$IPT -A OUTPUT -o lo -d 127.0.0.11 -m conntrack --ctstate DNAT -j ACCEPT
$IPT -A OUTPUT -o lo -j REJECT
for net in 0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16 172.16.0.0/12 192.168.0.0/16 198.18.0.0/15 224.0.0.0/4 240.0.0.0/4; do
    $IPT -A OUTPUT -d "$net" -j REJECT
done
echo "[mcp-entrypoint] Firewall active: internet only."

exec "$@"
