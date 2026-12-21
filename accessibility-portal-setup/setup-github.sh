#!/usr/bin/env bash
#
# setup-github.sh
# Create and populate the PUBLIC advocacy repo for the
# "Accessibility for Diabetes Management" project on GitHub.com.
#
# WHAT IT DOES
#   1. Verifies that git and the GitHub CLI (gh) are installed and logged in.
#   2. Stages ONLY the public-safe documents (never PHI).
#   3. Generates README.md, CONTRIBUTING.md, LICENSE (CC BY 4.0), .gitignore,
#      and a stakeholder comment issue template.
#   4. Creates the GitHub repo, commits, and pushes.
#   5. Enables Discussions (stakeholder comments) and, optionally, Pages.
#
# WHAT IT WILL NOT DO
#   It refuses to stage any known PHI file (supporting-documentation.md,
#   accommodation letters, PDFs). Those stay in Dropbox / Google Drive.
#
# PHI WARNING
#   GitHub provides no HIPAA Business Associate Agreement. Never place medical
#   records or personal identifiers in this repo -- public OR private.
#
# USAGE
#   1. Install gh:   https://cli.github.com/     then:  gh auth login
#   2. Point SRC_DIR at your local (synced) Dropbox project folder.
#   3. Review, then run:   bash setup-github.sh
#      Preview without changing anything:   DRY_RUN=true bash setup-github.sh
#
set -euo pipefail

# ---------------------------------------------------------------------------
# CONFIG -- edit here, or override as environment variables.
# ---------------------------------------------------------------------------
REPO_NAME="${REPO_NAME:-accessible-diabetes-advocacy}"
VISIBILITY="${VISIBILITY:-public}"              # public | private
ENABLE_DISCUSSIONS="${ENABLE_DISCUSSIONS:-true}"
ENABLE_PAGES="${ENABLE_PAGES:-false}"           # true => publish a Pages site
DEFAULT_BRANCH="${DEFAULT_BRANCH:-main}"
DRY_RUN="${DRY_RUN:-false}"

# Local copy of your Dropbox project folder (the one holding the .md files).
SRC_DIR="${SRC_DIR:-$HOME/Dropbox/repo/accessibility for diabetes management}"

# Local build/clone location for the new repo.
WORK_DIR="${WORK_DIR:-$HOME/${REPO_NAME}}"

# ---------------------------------------------------------------------------
# FILE POLICY
# ---------------------------------------------------------------------------
# Allow-list: the only files that may be published.
PUBLIC_FILES=(
  "advocacy-outreach.md"
  "legal-landscape.md"
  "model-law-framework.md"
  "accessibility-toolkit.md"
  "allies-and-targets.md"
  "schrier-one-pager.md"
  "CHANGELOG.md"
)
# Deny-list: PHI / identifiers. Blocked even if present in SRC_DIR.
# (The accommodation letters are templates now but WILL be filled with your
#  name/DOB/IDs, so they are denied by default to prevent an accidental push.)
PHI_DENY=(
  "supporting-documentation.md"
  "accommodation-letter.md"
  "accommodation-letter-v2.md"
  "accommodation-letter-v3.md"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
say()  { printf '\n\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\n\033[33m[warn]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
run()  { if [ "$DRY_RUN" = "true" ]; then printf '   (dry-run) %s\n' "$*"; else eval "$*"; fi; }

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
say "Preflight checks"
command -v git >/dev/null 2>&1 || die "git is not installed."
command -v gh  >/dev/null 2>&1 || die "GitHub CLI (gh) is not installed -> https://cli.github.com/"
gh auth status >/dev/null 2>&1 || die "Not logged in. Run:  gh auth login"
[ -d "$SRC_DIR" ] || die "SRC_DIR not found: $SRC_DIR  (point it at your synced Dropbox folder)"

OWNER="$(gh api user --jq .login)"
say "GitHub user: $OWNER   Repo: $OWNER/$REPO_NAME   Visibility: $VISIBILITY"
[ "$DRY_RUN" = "true" ] && warn "DRY-RUN: no repo will be created and nothing will be pushed."

# ---------------------------------------------------------------------------
# Stage files (allow-list only, with PHI guard)
# ---------------------------------------------------------------------------
say "Staging public-safe files into: $WORK_DIR"
if [ "$DRY_RUN" != "true" ]; then
  [ -e "$WORK_DIR" ] && die "WORK_DIR already exists: $WORK_DIR (move or delete it first)."
  mkdir -p "$WORK_DIR"
fi

for f in "${PUBLIC_FILES[@]}"; do
  # Hard guard: never allow a deny-listed name through.
  for bad in "${PHI_DENY[@]}"; do
    [ "$f" = "$bad" ] && die "Refusing to stage PHI file: $f"
  done
  if [ -f "$SRC_DIR/$f" ]; then
    printf '   + %s\n' "$f"
    run "cp \"$SRC_DIR/$f\" \"$WORK_DIR/$f\""
  else
    warn "Public file not found in SRC_DIR (skipping): $f"
  fi
done

# Final safety sweep: abort if any deny-listed file slipped into WORK_DIR.
if [ "$DRY_RUN" != "true" ]; then
  for bad in "${PHI_DENY[@]}"; do
    [ -e "$WORK_DIR/$bad" ] && die "PHI file present in staging ($bad). Aborting before push."
  done
fi

# ---------------------------------------------------------------------------
# Generate repo scaffolding
# ---------------------------------------------------------------------------
say "Generating README, CONTRIBUTING, LICENSE, .gitignore, issue template"

gen() { # gen <relative-path> ; reads heredoc from stdin
  local path="$1"
  if [ "$DRY_RUN" = "true" ]; then
    printf '   (dry-run) would write %s\n' "$path"; cat >/dev/null
  else
    mkdir -p "$WORK_DIR/$(dirname "$path")"; cat > "$WORK_DIR/$path"
    printf '   wrote %s\n' "$path"
  fi
}

gen "README.md" <<'EOF'
# Accessible Diabetes Advocacy

A public, collaborative record of a disability-access problem in connected
insulin-pump technology, and the legal and policy work to fix it.

**The short version:** an insulin-dependent, partially blind user with a
reading/math learning disorder cannot safely hand-enter blood-glucose numbers,
yet the only approved no-manual-entry meter for the pump was discontinued with
no replacement -- and no clear law requires the device's app to be accessible
or the data to be portable.

## What's here
| File | What it is |
|---|---|
| `legal-landscape.md` | Federal + Washington laws on accessibility, PHI, and device interoperability |
| `model-law-framework.md` | A model bill: condition DMCA/right-to-repair/procurement protections on accessibility + interoperability |
| `accessibility-toolkit.md` | What works today for blind / low-vision diabetics |
| `advocacy-outreach.md` | Ready-to-send messages (EFF, PIRG/Repair.org, etc.) |
| `allies-and-targets.md` | Organizations and legislators who may champion this |
| `schrier-one-pager.md` | A targeted legislative ask |
| `CHANGELOG.md` | How these documents have evolved |

## Privacy boundary (please read)
This repository contains **no personal health information**. Medical records,
evaluations, and any filled-in medical-necessity letters are kept in private
storage and are **deliberately excluded** here. Please do not open issues or
pull requests that add personal health data.

## How to participate
- **Comment / discuss:** open an **Issue** or use **Discussions**.
- **Propose a change, add, or remove:** open a **Pull Request**.
- Everything is tracked in version history; see `CHANGELOG.md` for the
  human-readable summary.

## License
Documents are licensed **CC BY 4.0** (see `LICENSE`). Reuse with attribution.
EOF

gen "CONTRIBUTING.md" <<'EOF'
# Contributing

Thank you for helping. This project is intentionally open so advocates,
lawyers, clinicians, and people with disabilities can improve it together.

## Ground rules
1. **No personal health information.** Do not add anyone's medical records,
   diagnoses tied to a name, dates of birth, member/student IDs, or filled-in
   medical-necessity letters. PRs that include PHI will be closed unmerged.
2. **Cite sources** for legal/factual claims where you can.
3. Keep documents screen-reader friendly: clear headings, plain links.

## How to propose a change
- **Discuss first (optional):** open an Issue or a Discussion.
- **Change text:** edit the file in the GitHub web editor, or clone and edit,
  then open a Pull Request. Describe what changed and why.
- **Add a document:** open a PR adding the file, and add a row to `CHANGELOG.md`.
- **Remove / retire a document:** open a PR; explain the reason in the PR body.

## Review
A maintainer reviews each PR. Merges and comments are visible in the repo's
history, so every change is attributable and reversible.
EOF

gen "LICENSE" <<'EOF'
Creative Commons Attribution 4.0 International (CC BY 4.0)

Copyright (c) 2026 the project contributors.

You are free to share and adapt this material for any purpose, even
commercially, provided you give appropriate credit.

Full license text: https://creativecommons.org/licenses/by/4.0/legalcode
Summary: https://creativecommons.org/licenses/by/4.0/
EOF

gen ".gitignore" <<'EOF'
# --- PHI / personal records: never commit ---
supporting-documentation.md
accommodation-letter*.md
*.pdf
*.rtf
*blue*button*
*BlueButton*
*mhv_*
# --- secrets / junk ---
.env
.env.*
*.key
*.pem
.DS_Store
Thumbs.db
EOF

gen ".github/ISSUE_TEMPLATE/comment.md" <<'EOF'
---
name: Comment or suggestion
about: Share feedback, a correction, or an idea (no personal health info)
title: "[comment] "
labels: ["discussion"]
---

**Which document?**
<!-- e.g. legal-landscape.md -->

**Your comment / suggestion**


**Source (if a factual/legal point)**


> Reminder: do not post anyone's personal health information here.
EOF

# ---------------------------------------------------------------------------
# Init git, commit, create remote, push
# ---------------------------------------------------------------------------
say "Initializing git and committing"
run "cd \"$WORK_DIR\""
if [ "$DRY_RUN" != "true" ]; then
  cd "$WORK_DIR"
  git init -q -b "$DEFAULT_BRANCH"
  git add .
  git -c user.name="$OWNER" commit -qm "Initial import: public advocacy documents"
fi

say "Creating GitHub repo and pushing"
VIS_FLAG="--public"; [ "$VISIBILITY" = "private" ] && VIS_FLAG="--private"
run "gh repo create \"$REPO_NAME\" $VIS_FLAG --source=\"$WORK_DIR\" --remote=origin --push --description \"Accessible diabetes advocacy (public docs; no PHI)\""

# ---------------------------------------------------------------------------
# Optional: Discussions + Pages
# ---------------------------------------------------------------------------
if [ "$ENABLE_DISCUSSIONS" = "true" ]; then
  say "Enabling Discussions"
  run "gh api -X PATCH \"repos/$OWNER/$REPO_NAME\" -F has_discussions=true >/dev/null" || warn "Could not enable Discussions (enable it in Settings)."
fi

if [ "$ENABLE_PAGES" = "true" ]; then
  say "Enabling GitHub Pages (branch $DEFAULT_BRANCH, root)"
  run "gh api -X POST \"repos/$OWNER/$REPO_NAME/pages\" -f \"source[branch]=$DEFAULT_BRANCH\" -f \"source[path]=/\" >/dev/null" \
    || warn "Could not enable Pages automatically (enable it in Settings > Pages)."
fi

say "Done."
if [ "$DRY_RUN" = "true" ]; then
  echo "   (dry-run complete -- nothing was created)"
else
  echo "   Repo:  https://github.com/$OWNER/$REPO_NAME"
  echo "   Next:  invite stakeholders under Settings > Collaborators,"
  echo "          and keep PHI in Dropbox / Google Drive (never here)."
fi
