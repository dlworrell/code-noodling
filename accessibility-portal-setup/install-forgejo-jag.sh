#!/usr/bin/env bash
#
# install-forgejo-jag.sh
# Stand up a private, self-hosted GitHub-style portal (Forgejo) on "JAG":
# a VPS you control, reachable at your own domain over HTTPS.
#
# Forgejo (https://forgejo.org) is the open-source engine behind Codeberg:
# a single Go binary with a full web UI -- user accounts, private repos,
# pull requests (merge tracking), issues, and comments.
#
# WHAT THIS SCRIPT DOES  (run it ON the JAG server, as root)
#   1. Checks prerequisites (root, Debian/Ubuntu, systemd, a real OS -- not
#      shared/cPanel hosting).
#   2. Creates a dedicated 'git' service user and data directories.
#   3. Downloads the Forgejo binary for this machine's CPU architecture.
#   4. Installs Forgejo as a systemd service with a minimal, PRIVATE config
#      (closed registration, sign-in required to view anything).
#   5. Installs Caddy as a reverse proxy so your DOMAIN gets automatic HTTPS.
#   6. Prints the exact next steps (create the admin account, create the
#      private repo, optionally mirror the public GitHub repo).
#
# WHAT IT WILL NOT DO
#   It does not open the site to the public, does not create accounts, and
#   does not upload any documents. You do those steps deliberately, after.
#
# PHI WARNING -- READ THIS
#   A private, login-gated Forgejo CAN technically hold your filled letters
#   and records. That does NOT make it a safe medical-records store: you are
#   now the one responsible for backups, patching, access control, and breach
#   risk, with no HIPAA safety net. Recommendation: keep medical records in
#   Dropbox. Use this portal for advocacy/legal/policy collaboration only.
#   If you choose to put PHI here anyway, do it knowingly.
#
# PREREQUISITES
#   - JAG is a VPS (root/SSH) running Debian 11+ or Ubuntu 20.04+.
#   - A domain name with a DNS A/AAAA record pointing at JAG's public IP.
#   - Ports 80 and 443 reachable from the internet (for HTTPS certificates).
#
# USAGE
#   Edit the CONFIG block (at minimum DOMAIN and ADMIN_EMAIL), copy this file
#   to the server, then:
#       sudo DRY_RUN=true  bash install-forgejo-jag.sh      # preview only
#       sudo               bash install-forgejo-jag.sh      # do it
#
set -euo pipefail

# ===========================================================================
# CONFIG -- edit these (or pass as environment variables)
# ===========================================================================
DOMAIN="${DOMAIN:-portal.example.org}"          # <-- your JAG domain
ADMIN_EMAIL="${ADMIN_EMAIL:-you@example.org}"   # <-- for HTTPS + admin
SITE_TITLE="${SITE_TITLE:-Accessible Diabetes Advocacy Portal}"

# Keep the portal private: sign-in required, no open sign-ups.
PRIVATE_MODE="${PRIVATE_MODE:-true}"            # true => REQUIRE_SIGNIN_VIEW
OPEN_REGISTRATION="${OPEN_REGISTRATION:-false}" # false => admin invites only

# Pin a version for reproducibility; bump as new releases ship.
FORGEJO_VERSION="${FORGEJO_VERSION:-9.0.3}"

# System layout (sensible defaults; change only if you must).
GIT_USER="${GIT_USER:-git}"
INSTALL_BIN="${INSTALL_BIN:-/usr/local/bin/forgejo}"
DATA_DIR="${DATA_DIR:-/var/lib/forgejo}"
CONFIG_DIR="${CONFIG_DIR:-/etc/forgejo}"
HTTP_PORT="${HTTP_PORT:-3000}"                  # Forgejo listens here; Caddy fronts it

INSTALL_CADDY="${INSTALL_CADDY:-true}"          # false => you run your own proxy
DRY_RUN="${DRY_RUN:-false}"

# ===========================================================================
# Helpers
# ===========================================================================
say()  { printf '\n\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\n\033[33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
run()  { if [ "$DRY_RUN" = "true" ]; then printf '   (dry-run) %s\n' "$*"; else eval "$*"; fi; }
writef() { # writef <path> ; heredoc on stdin
  local p="$1"
  if [ "$DRY_RUN" = "true" ]; then printf '   (dry-run) would write %s\n' "$p"; cat >/dev/null
  else mkdir -p "$(dirname "$p")"; cat > "$p"; printf '   wrote %s\n' "$p"; fi
}

# ===========================================================================
# 1. Preflight
# ===========================================================================
say "Preflight checks"
[ "$(id -u)" = "0" ] || die "Run as root (use sudo)."
command -v systemctl >/dev/null 2>&1 || die "systemd not found. This needs a VPS, not shared/cPanel hosting."
command -v apt-get   >/dev/null 2>&1 || die "This installer targets Debian/Ubuntu (apt). For other distros, adapt the package steps."
[ "$DOMAIN" = "portal.example.org" ] && warn "DOMAIN is still the placeholder -- edit CONFIG before a real run."
[ "$ADMIN_EMAIL" = "you@example.org" ] && warn "ADMIN_EMAIL is still the placeholder -- edit CONFIG before a real run."

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64)  FJ_ARCH="amd64" ;;
  aarch64|arm64) FJ_ARCH="arm64" ;;
  *) die "Unsupported CPU architecture: $ARCH (expected x86_64 or arm64)." ;;
esac
say "Target: $DOMAIN   Forgejo $FORGEJO_VERSION ($FJ_ARCH)   Private: $PRIVATE_MODE"
[ "$DRY_RUN" = "true" ] && warn "DRY-RUN: nothing will be installed or changed."

# ===========================================================================
# 2. Dependencies
# ===========================================================================
say "Installing base packages (git, curl, ca-certificates)"
run "apt-get update -qq"
run "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl ca-certificates"

# ===========================================================================
# 3. Service user + directories
# ===========================================================================
say "Creating service user '$GIT_USER' and directories"
if ! id "$GIT_USER" >/dev/null 2>&1; then
  run "adduser --system --shell /bin/bash --gecos 'Forgejo' --group --disabled-password --home /home/$GIT_USER $GIT_USER"
else
  printf '   user %s already exists\n' "$GIT_USER"
fi
run "mkdir -p $DATA_DIR/{custom,data,log} $CONFIG_DIR"
run "chown -R $GIT_USER:$GIT_USER $DATA_DIR"
run "chmod 750 $DATA_DIR"
run "chown root:$GIT_USER $CONFIG_DIR"
run "chmod 770 $CONFIG_DIR"

# ===========================================================================
# 4. Download the Forgejo binary
# ===========================================================================
say "Downloading Forgejo binary"
FJ_URL="https://codeberg.org/forgejo/forgejo/releases/download/v${FORGEJO_VERSION}/forgejo-${FORGEJO_VERSION}-linux-${FJ_ARCH}"
run "curl -fsSL '$FJ_URL' -o '$INSTALL_BIN'"
run "chmod 755 '$INSTALL_BIN'"
if [ "$DRY_RUN" != "true" ]; then
  "$INSTALL_BIN" --version | head -n1 || die "Downloaded binary did not run."
fi

# ===========================================================================
# 5. Minimal PRIVATE config (app.ini)
# ===========================================================================
say "Writing Forgejo config (app.ini)"
SECRET_KEY="PLACEHOLDER"; INTERNAL_TOKEN="PLACEHOLDER"
if [ "$DRY_RUN" != "true" ]; then
  SECRET_KEY="$("$INSTALL_BIN" generate secret SECRET_KEY)"
  INTERNAL_TOKEN="$("$INSTALL_BIN" generate secret INTERNAL_TOKEN)"
fi
REQUIRE_SIGNIN="false"; [ "$PRIVATE_MODE" = "true" ] && REQUIRE_SIGNIN="true"

writef "$CONFIG_DIR/app.ini" <<EOF
APP_NAME = $SITE_TITLE
RUN_USER = $GIT_USER
RUN_MODE = prod

[server]
DOMAIN           = $DOMAIN
ROOT_URL         = https://$DOMAIN/
HTTP_ADDR        = 127.0.0.1
HTTP_PORT        = $HTTP_PORT
DISABLE_SSH      = false
START_SSH_SERVER = false

[database]
DB_TYPE = sqlite3
PATH    = $DATA_DIR/data/forgejo.db

[repository]
ROOT = $DATA_DIR/data/repositories

[service]
REQUIRE_SIGNIN_VIEW            = $REQUIRE_SIGNIN
DISABLE_REGISTRATION           = $([ "$OPEN_REGISTRATION" = "true" ] && echo false || echo true)
REGISTER_EMAIL_CONFIRM         = true
ENABLE_NOTIFY_MAIL             = false
DEFAULT_KEEP_EMAIL_PRIVATE     = true
DEFAULT_ALLOW_CREATE_ORGANIZATION = true

[openid]
ENABLE_OPENID_SIGNIN = false

[security]
INSTALL_LOCK    = true
SECRET_KEY      = $SECRET_KEY
INTERNAL_TOKEN  = $INTERNAL_TOKEN

[log]
ROOT_PATH = $DATA_DIR/log
MODE      = file
LEVEL     = Info

[session]
PROVIDER = file

[other]
SHOW_FOOTER_VERSION = false
EOF
run "chown root:$GIT_USER $CONFIG_DIR/app.ini"
run "chmod 640 $CONFIG_DIR/app.ini"

# ===========================================================================
# 6. systemd service
# ===========================================================================
say "Installing systemd service"
writef "/etc/systemd/system/forgejo.service" <<EOF
[Unit]
Description=Forgejo (accessible-diabetes-advocacy portal)
After=network.target

[Service]
Type=simple
User=$GIT_USER
Group=$GIT_USER
WorkingDirectory=$DATA_DIR
ExecStart=$INSTALL_BIN web --config $CONFIG_DIR/app.ini
Restart=always
Environment=USER=$GIT_USER HOME=/home/$GIT_USER GITEA_WORK_DIR=$DATA_DIR
# Hardening
NoNewPrivileges=true
ProtectSystem=full
PrivateDevices=true
ProtectHome=true
ReadWritePaths=$DATA_DIR

[Install]
WantedBy=multi-user.target
EOF
run "systemctl daemon-reload"
run "systemctl enable --now forgejo"

# ===========================================================================
# 7. Caddy reverse proxy (automatic HTTPS)
# ===========================================================================
if [ "$INSTALL_CADDY" = "true" ]; then
  say "Installing Caddy for automatic HTTPS on $DOMAIN"
  if ! command -v caddy >/dev/null 2>&1; then
    run "apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https"
    run "curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg"
    run "curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list"
    run "apt-get update -qq && apt-get install -y -qq caddy"
  fi
  writef "/etc/caddy/Caddyfile" <<EOF
$DOMAIN {
    reverse_proxy 127.0.0.1:$HTTP_PORT
    encode gzip
}
EOF
  run "systemctl reload caddy || systemctl restart caddy"
else
  warn "Skipping Caddy. Point your own reverse proxy at 127.0.0.1:$HTTP_PORT and terminate TLS for $DOMAIN."
fi

# ===========================================================================
# Done -- next steps
# ===========================================================================
say "Done."
if [ "$DRY_RUN" = "true" ]; then
  echo "   (dry-run complete -- nothing was changed)"
  exit 0
fi
cat <<EOF

   Forgejo is running and fronted by HTTPS at:  https://$DOMAIN/

   NEXT STEPS (do these once):
   1. Create the admin account from the command line (registration is closed):
        sudo -u $GIT_USER $INSTALL_BIN admin user create \\
          --admin --username youradmin --email "$ADMIN_EMAIL" \\
          --config $CONFIG_DIR/app.ini --random-password
      (copy the printed password, then sign in and change it)

   2. In the web UI: create a PRIVATE repository, e.g. "advocacy-docs".

   3. Push the documents into it (from a machine that has your synced docs):
        git remote add jag https://$DOMAIN/youradmin/advocacy-docs.git
        git push jag main

   4. OPTIONAL -- mirror the public GitHub repo so commits/merges there also
      appear here: New Migration -> This server -> paste the GitHub repo URL
      -> check "This repository will be a mirror". Forgejo pulls updates on a
      schedule, giving you merge/commit tracking in both places.

   5. Invite stakeholders: Site Administration -> Users (registration is
      closed, so you add them), or share the repo with specific accounts.

   REMEMBER: keep medical records (PHI) in Dropbox, not here, unless you have
   deliberately accepted the responsibility described at the top of this file.
EOF
