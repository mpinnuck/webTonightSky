#!/usr/bin/env bash
set -euo pipefail

SSH_KEY="/Users/markpinnuck/OCI/Key/mpoci.key"
REMOTE="ubuntu@168.138.106.96"
DEST="/var/www/tonightsky/"

DRY_RUN=""
RESTART=false
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN="--dry-run" ;;
    --restart) RESTART=true ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--dry-run] [--restart]" >&2
      exit 2
      ;;
  esac
done

if [[ -n "$DRY_RUN" ]]; then
  echo "DRY RUN - no files will be transferred."
fi

if ! command -v rsync >/dev/null 2>&1; then
  echo "Local rsync is missing. Install it first (macOS: brew install rsync)."
  exit 127
fi

if [[ ! -f "$SSH_KEY" ]]; then
  echo "SSH key not found: $SSH_KEY"
  exit 1
fi

if ! ssh -i "$SSH_KEY" -o BatchMode=yes "$REMOTE" "command -v rsync >/dev/null 2>&1"; then
  echo "Remote rsync is missing on $REMOTE."
  echo "Install it with: sudo apt update && sudo apt install -y rsync"
  exit 127
fi

rsync -avz --delete $DRY_RUN \
  --chmod=D755,F644 \
  --exclude='.git/' \
  --exclude='.vscode/' \
  --exclude='venv/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='*.pyo' \
  --exclude='*.zip' \
  --exclude='.DS_Store' \
  --exclude='logs/' \
  --exclude='test/' \
  --exclude='.gitignore' \
  --exclude='Makefile' \
  --exclude='README.md' \
  --exclude='TonightSky.code-workspace' \
  --exclude='zip_source.sh' \
  --exclude='deploy.sh' \
  -e "ssh -i $SSH_KEY" \
  ./ "$REMOTE:$DEST"

if [[ -n "$DRY_RUN" ]]; then
  echo "Dry run complete; no files were transferred."
  if [[ "$RESTART" == true ]]; then
    echo "Dry run: skipping TonightSky service restart."
  fi
else
  echo "Deploy complete to $REMOTE:$DEST"
  if [[ "$RESTART" == true ]]; then
    echo "Restarting TonightSky on $REMOTE..."
    if ! ssh -t -i "$SSH_KEY" "$REMOTE" \
      "sudo systemctl restart tonightsky && systemctl is-active --quiet tonightsky"; then
      echo "TonightSky restart or service check failed on $REMOTE." >&2
      exit 1
    fi
    echo "TonightSky restarted and is active."
  fi
fi