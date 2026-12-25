#!/bin/bash
# Build the VM image, the Python environment and the systemd units. Needs sudo, docker, uv and KVM.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
here=$PWD me=$(id -un)
FC=v1.19.0
KERNEL=firecracker-ci/20261223-b7cee793f541-0/x86_64/vmlinux-6.1.188
KERNEL_SHA=9cb9fd35172f639bbdf0ccde6274e0a13175efb8278117fc5d1b0db1f039afef
work=$(mktemp -d); trap 'sudo rm -rf "$work"' EXIT
mkdir -p vm

if [ ! -x vm/firecracker ]; then
  tgz=firecracker-$FC-x86_64.tgz
  url=https://github.com/firecracker-microvm/firecracker/releases/download/$FC/$tgz
  (cd "$work" && curl -fsSLO "$url" && curl -fsSLO "$url.sha256.txt" && sha256sum -c "$tgz.sha256.txt" && tar xzf "$tgz")
  install -m755 "$work/release-$FC-x86_64/firecracker-$FC-x86_64" vm/firecracker
fi
if ! echo "$KERNEL_SHA  vm/vmlinux" | sha256sum -c --status 2>/dev/null; then
  curl -fsSL -o "$work/vmlinux" "https://s3.amazonaws.com/spec.ccfc.min/$KERNEL"
  echo "$KERNEL_SHA  $work/vmlinux" | sha256sum -c
  install -m644 "$work/vmlinux" vm/vmlinux
fi

sudo docker build -q -t counting-bot-guest guest
cid=$(sudo docker create counting-bot-guest)
mkdir "$work/root"
sudo docker export "$cid" | sudo tar -x -C "$work/root"
sudo docker rm "$cid" >/dev/null
printf 'nameserver 1.1.1.1\nnameserver 8.8.8.8\noptions timeout:2\n' | sudo tee "$work/root/etc/resolv.conf" >/dev/null
printf '127.0.0.1 localhost counting-vm\n' | sudo tee "$work/root/etc/hosts" >/dev/null
echo 'counter:x:1000:1000::/tmp:/bin/bash' | sudo tee -a "$work/root/etc/passwd" >/dev/null
sudo mke2fs -q -t ext4 -O ^has_journal -m 0 -d "$work/root" "$work/rootfs.ext4" 600M
sudo chown "$me" "$work/rootfs.ext4"
mv -f "$work/rootfs.ext4" vm/rootfs.ext4  # rename: running VMs keep the old image
chmod 444 vm/rootfs.ext4

uv venv -q --allow-existing .venv
uv pip install -q -p .venv/bin/python -r requirements.txt
[ -e .env ] || install -m600 .env.example .env

sudo tee /etc/systemd/system/counting-bot-net.service >/dev/null <<EOF
[Unit]
Description=Counting bot VM network
After=network-online.target docker.service
Wants=network-online.target
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/bash $here/network.sh up $me 2
ExecStop=/bin/bash $here/network.sh down
[Install]
WantedBy=multi-user.target
EOF
sudo tee /etc/systemd/system/counting-bot.service >/dev/null <<EOF
[Unit]
Description=Discord counting bot
Requires=counting-bot-net.service
After=counting-bot-net.service
StartLimitIntervalSec=300
StartLimitBurst=5
[Service]
User=$me
SupplementaryGroups=kvm
WorkingDirectory=$here
EnvironmentFile=$here/.env
ExecStart=$here/.venv/bin/python bot.py
Restart=on-failure
RestartSec=10
MemoryMax=1500M
NoNewPrivileges=yes
CapabilityBoundingSet=
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=$here
DevicePolicy=closed
DeviceAllow=/dev/kvm rw
DeviceAllow=/dev/net/tun rw
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable -q counting-bot-net
sudo systemctl restart counting-bot-net
echo "Done. Put the token in $here/.env, then: sudo systemctl enable --now counting-bot"
