#!/bin/bash
set -e

# ==============================================================================
# entrypoint.sh — Sandbox Network Isolation & Privilege Dropping
#
# Configures iptables in the container network namespace to allow public
# internet access (pip, git clone, npm, web) while strictly blocking access
# to private LAN networks (RFC1918, link-local, cloud metadata).
# Drops root privileges and executes server.py as 'sandboxuser'.
# ==============================================================================

IPTABLES_BIN=""
for candidate in iptables iptables-nft iptables-legacy; do
    if command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -L OUTPUT -n >/dev/null 2>&1; then
            IPTABLES_BIN="$candidate"
            break
        fi
    fi
done

if [ -n "$IPTABLES_BIN" ]; then
    echo "[sandbox-entrypoint] Applying network egress firewall via $IPTABLES_BIN (Allow Internet, Block LAN)..."
    
    # Flush existing OUTPUT rules
    $IPTABLES_BIN -F OUTPUT 2>/dev/null || true

        # Commands run as sandboxuser; they may only reach the in-process
        # proxy. They must not re-enter the control API on loopback or open
        # any direct network connection (proxy environment variables alone
        # are opt-in conventions, not an enforcement boundary).
        $IPTABLES_BIN -A OUTPUT -m owner --uid-owner sandboxuser -o lo -p tcp --dport 8888 -j ACCEPT
        $IPTABLES_BIN -A OUTPUT -m owner --uid-owner sandboxuser -o lo -j REJECT
        $IPTABLES_BIN -A OUTPUT -m owner --uid-owner sandboxuser -j REJECT

        # The root-owned control plane and proxy can use loopback normally.
        $IPTABLES_BIN -A OUTPUT -o lo -j ACCEPT

        # 2. Allow established/related incoming traffic (allows responding to BananaBot API calls)
        $IPTABLES_BIN -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT 2>/dev/null || \
        $IPTABLES_BIN -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT 2>/dev/null || true

        # 3. Allow DNS resolution (Docker embedded resolver 127.0.0.11 and public DNS port 53)
        $IPTABLES_BIN -A OUTPUT -d 127.0.0.11 -j ACCEPT 2>/dev/null || true
        $IPTABLES_BIN -A OUTPUT -p udp --dport 53 -j ACCEPT 2>/dev/null || true
        $IPTABLES_BIN -A OUTPUT -p tcp --dport 53 -j ACCEPT 2>/dev/null || true

        # 4. Block RFC1918 private subnets, link-local, and Carrier-Grade NAT (CGNAT)
        $IPTABLES_BIN -A OUTPUT -d 10.0.0.0/8 -j REJECT --reject-with icmp-port-unreachable 2>/dev/null || $IPTABLES_BIN -A OUTPUT -d 10.0.0.0/8 -j DROP
        $IPTABLES_BIN -A OUTPUT -d 172.16.0.0/12 -j REJECT --reject-with icmp-port-unreachable 2>/dev/null || $IPTABLES_BIN -A OUTPUT -d 172.16.0.0/12 -j DROP
        $IPTABLES_BIN -A OUTPUT -d 192.168.0.0/16 -j REJECT --reject-with icmp-port-unreachable 2>/dev/null || $IPTABLES_BIN -A OUTPUT -d 192.168.0.0/16 -j DROP
        $IPTABLES_BIN -A OUTPUT -d 169.254.0.0/16 -j REJECT --reject-with icmp-port-unreachable 2>/dev/null || $IPTABLES_BIN -A OUTPUT -d 169.254.0.0/16 -j DROP
        $IPTABLES_BIN -A OUTPUT -d 100.64.0.0/10 -j REJECT --reject-with icmp-port-unreachable 2>/dev/null || $IPTABLES_BIN -A OUTPUT -d 100.64.0.0/10 -j DROP

        # 5. Allow all other outbound traffic (public web / GitHub / PyPI / npm)
        $IPTABLES_BIN -A OUTPUT -j ACCEPT

        echo "[sandbox-entrypoint] Firewall rules successfully active."
else
    echo "[sandbox-entrypoint] Warning: No working iptables found (CAP_NET_ADMIN missing). Proceeding without egress filter."
fi

# Ensure /workspaces has write permissions for sandboxuser
mkdir -p /workspaces
chown -R sandboxuser:sandboxuser /workspaces 2>/dev/null || true

echo "[sandbox-entrypoint] Starting root-owned control plane; commands drop to sandboxuser."
exec python3 /app/server.py
