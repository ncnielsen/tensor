#!/bin/bash
# The coordination server of the distributed-computing network (roadmap 3y, design note
# context_ai_assisted_development/02_design/distributed_compute.md): Headscale with its built-in
# relay, on a machine that is reachable on TCP port 3478 (at home: one port forward), and this machine
# joined to it.
#
#   sudo NR_VPN_NAME=vpn.example.org NR_VPN_CONTACT=you@example.org bash farm/vpn/setup_server.sh ZONE_ID AWS_CREDENTIALS_FILE
#
# NR_VPN_NAME: the server's public DNS name (its A record is kept up to date); NR_VPN_CONTACT: the
# e-mail address for Let's Encrypt. The DNS part uses Amazon Route 53; with another DNS provider, set
# the record by hand and replace the certbot plugin.
# ZONE_ID: the Route 53 hosted zone of the domain; AWS_CREDENTIALS_FILE: a key that may change only
# the server's A record and its _acme-challenge record. Ports: TCP 3478 Headscale + relay over HTTPS,
# UDP 3478 relay address discovery (STUN), UDP 3479 this machine's WireGuard. No third-party relay;
# no MagicDNS (machines keep their own DNS). Rerunnable.
# Minimum: TCP 3478 alone is enough. Peers then reach each other through the built-in relay over that
# port (slower than direct WireGuard, fine for SSH and file transfer). Some home routers accept a port
# range but do not forward it (seen 12 Dec 2026): test from outside (a phone hotspot) with
#   curl -m 10 https://<server>:3478/key   -> "capability version must be set" means it works.
set -euo pipefail
NAME=${NR_VPN_NAME:?set NR_VPN_NAME to the server's DNS name, e.g. vpn.example.org}
PORT=3478
WG_PORT=3479
HS_VERSION=0.29.8
CONTACT=${NR_VPN_CONTACT:?set NR_VPN_CONTACT to an e-mail address for Let's Encrypt}
ZONE=${1:?zone id}
CREDS=${2:?aws credentials file}
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
step() { echo; echo "== $*"; }

step "Packages"
apt-get update -qq
apt-get install -y -qq certbot python3-certbot-dns-route53 python3-yaml curl ca-certificates gnupg >/dev/null

step "AWS key for the two DNS records"
install -d -m 700 /etc/nr-vpn
install -m 600 "$CREDS" /etc/nr-vpn/aws-credentials
install -m 755 "$here/ddns.py" /usr/local/sbin/nr-vpn-ddns
cat > /etc/systemd/system/nr-vpn-ddns.service <<EOF
[Unit]
Description=Keep $NAME pointing at this site's public address
After=network-online.target
[Service]
Type=oneshot
Environment=AWS_SHARED_CREDENTIALS_FILE=/etc/nr-vpn/aws-credentials
ExecStart=/usr/local/sbin/nr-vpn-ddns $ZONE $NAME
EOF
cat > /etc/systemd/system/nr-vpn-ddns.timer <<EOF
[Unit]
Description=Dynamic DNS for $NAME every 5 minutes
[Timer]
OnBootSec=1min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
EOF
systemctl daemon-reload
systemctl start nr-vpn-ddns.service
systemctl enable --now nr-vpn-ddns.timer
echo "A record: $(AWS_SHARED_CREDENTIALS_FILE=/etc/nr-vpn/aws-credentials python3 -c "import boto3; r=boto3.client('route53').list_resource_record_sets(HostedZoneId='$ZONE',StartRecordName='$NAME.',StartRecordType='A',MaxItems='1')['ResourceRecordSets']; print(r[0]['ResourceRecords'][0]['Value'] if r and r[0]['Name']=='$NAME.' else 'missing')")"

step "Headscale $HS_VERSION"
if ! dpkg -s headscale 2>/dev/null | grep -q "Version: $HS_VERSION"; then
    tmp=$(mktemp -d)
    base=https://github.com/juanfont/headscale/releases/download/v$HS_VERSION
    deb=headscale_${HS_VERSION}_linux_amd64.deb
    curl -fsSL -o "$tmp/$deb" "$base/$deb"
    curl -fsSL -o "$tmp/checksums.txt" "$base/checksums.txt"
    (cd "$tmp" && grep " $deb\$" checksums.txt | sha256sum -c -)
    apt-get install -y -qq "$tmp/$deb" >/dev/null
    rm -rf "$tmp"
fi
[ -f /etc/headscale/config.yaml ] || curl -fsSL -o /etc/headscale/config.yaml "https://raw.githubusercontent.com/juanfont/headscale/v$HS_VERSION/config-example.yaml"

step "TLS certificate (Let's Encrypt through DNS; renewed by certbot's timer)"
cat > /etc/nr-vpn/deploy-cert.sh <<EOF
#!/bin/sh
install -d -o headscale -g headscale -m 700 /etc/headscale/tls
install -o headscale -g headscale -m 600 /etc/letsencrypt/live/$NAME/fullchain.pem /etc/headscale/tls/fullchain.pem
install -o headscale -g headscale -m 600 /etc/letsencrypt/live/$NAME/privkey.pem /etc/headscale/tls/privkey.pem
systemctl try-restart headscale
EOF
chmod 755 /etc/nr-vpn/deploy-cert.sh
mkdir -p /etc/systemd/system/certbot.service.d
printf '[Service]\nEnvironment=AWS_SHARED_CREDENTIALS_FILE=/etc/nr-vpn/aws-credentials\n' > /etc/systemd/system/certbot.service.d/nr-vpn.conf
systemctl daemon-reload
AWS_SHARED_CREDENTIALS_FILE=/etc/nr-vpn/aws-credentials certbot certonly --dns-route53 -d "$NAME" \
    --non-interactive --agree-tos -m "$CONTACT" --keep-until-expiring --deploy-hook /etc/nr-vpn/deploy-cert.sh
[ -f /etc/headscale/tls/fullchain.pem ] || /etc/nr-vpn/deploy-cert.sh

step "Headscale configuration"
python3 - "$NAME" "$PORT" <<'EOF'
import sys, yaml
name, port = sys.argv[1], sys.argv[2]
p = "/etc/headscale/config.yaml"
c = yaml.safe_load(open(p))
c["server_url"] = f"https://{name}:{port}"
c["listen_addr"] = f"0.0.0.0:{port}"
c["tls_cert_path"] = "/etc/headscale/tls/fullchain.pem"
c["tls_key_path"] = "/etc/headscale/tls/privkey.pem"
c.pop("tls_letsencrypt_hostname", None)
d = c.setdefault("derp", {})
s = d.setdefault("server", {})
s.update({"enabled": True, "region_id": 999, "region_code": "nr", "region_name": "Numerical Solution relay",
          "stun_listen_addr": f"0.0.0.0:{port}", "automatically_add_embedded_derp_region": True})
# the example config carries documentation addresses (198.51.100.1, 2001:db8::1) for the relay: remove them,
# so the relay is reached through the server's name (whose address the DNS updater keeps current)
s.pop("ipv4", None)
s.pop("ipv6", None)
d["urls"] = []          # no third-party relays
d["paths"] = []
dns = c.setdefault("dns", {})
dns["magic_dns"] = False
if "override_local_dns" in dns:
    dns["override_local_dns"] = False
yaml.safe_dump(c, open(p, "w"), sort_keys=False)
print("server_url", c["server_url"])
EOF
headscale configtest 2>&1 | tail -3 || true
# run as root, the check above creates missing key files owned by root: give them back to the service
chown -R headscale:headscale /var/lib/headscale
systemctl enable headscale >/dev/null 2>&1
systemctl restart headscale
for _ in $(seq 20); do [ "$(systemctl is-active headscale)" = active ] && break; sleep 1; done
if [ "$(systemctl is-active headscale)" != active ]; then
    echo "Headscale does not start; its log:"
    journalctl -u headscale -n 20 --no-pager
    exit 1
fi
echo "headscale active"
headscale users list -o json 2>/dev/null | grep -q '"name": *"nr"' || headscale users create nr

step "This machine as a member (WireGuard on UDP $WG_PORT)"
# reach our own server without going out through the router
grep -q " $NAME\$" /etc/hosts || echo "127.0.0.1 $NAME" >> /etc/hosts
if ! command -v tailscale >/dev/null; then
    curl -fsSL https://pkgs.tailscale.com/stable/debian/trixie.noarmor.gpg -o /usr/share/keyrings/tailscale-archive-keyring.gpg
    curl -fsSL https://pkgs.tailscale.com/stable/debian/trixie.tailscale-keyring.list -o /etc/apt/sources.list.d/tailscale.list
    apt-get update -qq && apt-get install -y -qq tailscale >/dev/null
fi
sed -i "s/^PORT=.*/PORT=\"$WG_PORT\"/" /etc/default/tailscaled
systemctl restart tailscaled
uid=$(headscale users list -o json | python3 -c "import json,sys; print(next(u['id'] for u in json.load(sys.stdin) if u['name']=='nr'))")
key=$(headscale preauthkeys create --user "$uid" --expiration 1h)
tailscale up --login-server "https://$NAME:$PORT" --authkey "$key" --accept-dns=false
tailscale ip -4
headscale nodes list

echo
echo "Done. Join keys for other machines: sudo headscale preauthkeys create --user $uid --expiration 24h"
