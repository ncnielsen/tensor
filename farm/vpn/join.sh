#!/bin/bash
# Join this machine (Ubuntu or Debian) to the distributed-computing network (roadmap 3y): the WireGuard
# client pointed at our Headscale server, and SSH with keys only.
#
#   sudo bash join.sh JOIN_KEY [SSH_PUBLIC_KEY_FILE]
#
# JOIN_KEY: a one-time key from the server (sudo headscale preauthkeys create --user ID --expiration 24h).
# SSH_PUBLIC_KEY_FILE (optional): a public key to allow for the invoking user (the coordinator's key).
# The script turns off SSH password login if an SSH server is installed; it keeps the machine's DNS.
set -euo pipefail
SERVER=https://vpn.numericalsolution.com:3478
KEY=${1:?join key}
PUB=${2:-}
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
step() { echo; echo "== $*"; }

step "WireGuard client"
if ! command -v tailscale >/dev/null; then
    . /etc/os-release
    case "$ID" in ubuntu|debian) ;; *) echo "unsupported system $ID"; exit 1 ;; esac
    code=$VERSION_CODENAME
    # Debian testing names (forky, sid) use the newest stable repository
    [ "$ID" = debian ] && case "$code" in forky|sid) code=trixie ;; esac
    curl -fsSL "https://pkgs.tailscale.com/stable/$ID/$code.noarmor.gpg" -o /usr/share/keyrings/tailscale-archive-keyring.gpg
    curl -fsSL "https://pkgs.tailscale.com/stable/$ID/$code.tailscale-keyring.list" -o /etc/apt/sources.list.d/tailscale.list
    apt-get update -qq && apt-get install -y -qq tailscale >/dev/null
fi
systemctl enable --now tailscaled >/dev/null
tailscale up --login-server "$SERVER" --authkey "$KEY" --accept-dns=false
echo "address in the network: $(tailscale ip -4)"

step "SSH: keys only"
user=${SUDO_USER:-$(logname 2>/dev/null || echo root)}
if [ -n "$PUB" ]; then
    home=$(getent passwd "$user" | cut -d: -f6)
    install -d -o "$user" -g "$user" -m 700 "$home/.ssh"
    touch "$home/.ssh/authorized_keys"
    grep -qxF "$(cat "$PUB")" "$home/.ssh/authorized_keys" || cat "$PUB" >> "$home/.ssh/authorized_keys"
    chown "$user:$user" "$home/.ssh/authorized_keys"; chmod 600 "$home/.ssh/authorized_keys"
    echo "public key allowed for $user"
fi
if [ -d /etc/ssh/sshd_config.d ]; then
    printf 'PasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitRootLogin no\n' > /etc/ssh/sshd_config.d/10-nr-keys-only.conf
    sshd -t && systemctl reload ssh 2>/dev/null || systemctl reload sshd 2>/dev/null || true
    echo "SSH password login off"
else
    echo "no SSH server installed (fine for a machine that only connects out)"
fi
tailscale status | head -10
