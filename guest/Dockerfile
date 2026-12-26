FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-requests libstdc++6 libatomic1 ca-certificates curl bc jq gawk iproute2 iputils-ping procps \
 && rm -rf /var/lib/apt/lists/* /usr/share/doc /usr/share/man && mkdir -p /proc /sys /dev /tmp
COPY --from=node:26-trixie-slim /usr/local/bin/node /usr/bin/node
COPY --chmod=755 agent.py /agent
