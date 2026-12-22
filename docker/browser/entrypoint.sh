#!/bin/sh
# entrypoint.sh — keeps the pages this browser opens away from the local network.
#
# The bot checks an address before opening it, but a page can redirect, or load
# something else, afterwards. Blocking private addresses here covers both.
# Same rules as docker/sandbox/entrypoint.sh.
set -e

IPT=""
for candidate in iptables iptables-nft iptables-legacy; do
    if "$candidate" -L OUTPUT -n >/dev/null 2>&1; then
        IPT="$candidate"
        break
    fi
done

if [ -n "$IPT" ]; then
    $IPT -F OUTPUT
    # Loopback (Docker's DNS lives there) and answers to the bot.
    $IPT -A OUTPUT -o lo -j ACCEPT
    $IPT -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
    for net in 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16 100.64.0.0/10; do
        $IPT -A OUTPUT -d "$net" -j REJECT
    done
    echo "[browser-entrypoint] Firewall active: the local network is blocked."
else
    echo "[browser-entrypoint] Warning: no working iptables (NET_ADMIN missing?). The local network is NOT blocked."
fi

exec gosu pwuser "$@"
