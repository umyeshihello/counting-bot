#!/bin/bash
# Tap devices and firewall for the microVMs. Run as root: network.sh up|down OWNER SLOTS
# VMs reach the public internet only: not this host, the LAN, the tailnet, or each other.
set -euo pipefail
action=$1 owner=${2:-main} slots=${3:-2}

rule() { iptables -C "$@" 2>/dev/null || iptables -I "$@"; }
down() {
  nft delete table inet counting_bot 2>/dev/null || true
  for r in "-i cbtap+" "-o cbtap+"; do
    # shellcheck disable=SC2086
    while iptables -D FORWARD $r -j ACCEPT 2>/dev/null; do :; done
  done
  for t in /sys/class/net/cbtap*; do [ -e "$t" ] && ip link del "${t##*/}"; done
  return 0
}

down
[ "$action" = up ] || exit 0

# The firewall exists before any tap does.
nft -f - <<'EOF'
table inet counting_bot {
  set blocked {
    type ipv4_addr; flags interval
    elements = { 0.0.0.0/8, 10.0.0.0/8, 100.64.0.0/10, 127.0.0.0/8, 169.254.0.0/16, 172.16.0.0/12,
                 192.0.0.0/24, 192.168.0.0/16, 198.18.0.0/15, 224.0.0.0/3 }
  }
  chain input {
    type filter hook input priority -10; policy accept;
    iifname "cbtap*" drop
  }
  chain forward {
    type filter hook forward priority -10; policy accept;
    oifname "cbtap*" ct state established,related accept
    oifname "cbtap*" drop
    iifname "cbtap*" jump egress
  }
  chain egress {
    meta nfproto != ipv4 drop
    ip saddr != 10.201.0.0/16 drop
    ip daddr @blocked drop
    tcp dport { 25, 465, 587 } drop
    ct state new limit rate over 50/second burst 100 packets drop
  }
  chain postrouting {
    type nat hook postrouting priority 100; policy accept;
    ip saddr 10.201.0.0/16 oifname != "cbtap*" masquerade
  }
}
EOF
# Docker sets the FORWARD policy to drop; the table above has already filtered this traffic.
rule FORWARD -i cbtap+ -j ACCEPT
rule FORWARD -o cbtap+ -j ACCEPT
sysctl -qw net.ipv4.ip_forward=1
for ((i = 0; i < slots; i++)); do
  ip tuntap add "cbtap$i" mode tap user "$owner"
  sysctl -qw "net.ipv6.conf.cbtap$i.disable_ipv6=1"
  ip addr add "10.201.$i.1/30" dev "cbtap$i"
  ip link set "cbtap$i" up
done
