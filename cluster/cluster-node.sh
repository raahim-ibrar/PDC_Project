#!/bin/sh
set -eu
umask 077

if [ "${MPI_KEY_OWNER:-0}" = 1 ] && [ ! -s /run/mpi-keys/id_ed25519.pub ]; then
    ssh-keygen -q -t ed25519 -N '' -f /run/mpi-keys/id_ed25519
fi

install -d -m 700 -o mpi -g mpi /home/mpi/.ssh
install -m 600 -o mpi -g mpi /run/mpi-keys/id_ed25519 /home/mpi/.ssh/id_ed25519
install -m 600 -o mpi -g mpi /run/mpi-keys/id_ed25519.pub /home/mpi/.ssh/authorized_keys
cat > /home/mpi/.ssh/config <<'EOF'
Host node1 node2 node3 node4
    BatchMode yes
    ConnectTimeout 5
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new
EOF
chown mpi:mpi /home/mpi/.ssh/config
install -d -m 755 /run/sshd
ssh-keygen -A
exec /usr/sbin/sshd -D -e -o PasswordAuthentication=no \
    -o KbdInteractiveAuthentication=no -o PermitRootLogin=no -o AllowUsers=mpi
