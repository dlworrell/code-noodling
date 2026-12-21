# Dose With Dignity — Portal, Domain & Email Setup Runbook

> Status: **plan locked, not yet executed.** This is the decision record + the
> step-by-step checklist. Work through Part 4 at your own pace; nothing here is
> urgent and nothing is irreversible until you register the domain.

Last updated: 2026-12-21

---

## 1. The decision, in one line

Publish the advocacy documents as a **static website** at **`dosewithdignity.org`**,
built automatically from a **GitHub** repository, hosted on **Google (Firebase
Hosting / Google Cloud)**, with **Google Workspace** handling email on the domain.
No PHP, no database, no server to patch.

The finished stack:

```
GitHub repo ─────────────▶ GitHub Action ─────────▶ Firebase Hosting ──▶ dosewithdignity.org
(docs, versions, PRs)      (rebuilds static HTML      (Google Cloud,        (.com / .net
                            on every change)           free, auto-HTTPS)     redirect here)

Google Workspace ──▶ email on the domain (Gmail spam filtering, SPF/DKIM/DMARC)
```

One Google console runs the site, the email, and the cloud. GitHub stays the
"forge" (version history + comments). Nothing runs on a server you maintain.

---

## 2. Why this shape (the short rationale)

**Why not self-host a GitHub-clone (Forgejo/Gitea) or a forge in another language?**
Every full git forge — in Go, Python, Ruby, Node, or Perl — needs a database +
background workers + persistent services + system libraries that all require
**root**. The JAG cPanel box is shared hosting, 512 MB RAM, no root, so none of
them can run there. The language was never the blocker; the environment is. A
read-only repo *viewer* (GitWeb, Klaus, Gitlist) can run, but it has no accounts,
issues, pull requests, or comments — so it buys nothing over GitHub, which you
already run well.

**Why not a wiki / Drupal / WordPress / CiviCRM on JAG?**
Those are PHP + MySQL and carry exactly the maintenance + security-patching
burden you want to avoid (Drupal especially — frequent security advisories, a
prime hacking target when unpatched). A campaign CRM (CiviCRM, the descendant of
the old CivicSpace distribution) is also built to run an *organization* you don't
have yet. Premature.

**Why static?**
No database to back up or breach, no PHP version roulette, nothing to patch.
**Git is the database** — every doc is a file, every change a versioned commit,
the history is the audit trail. Comments come from **Giscus** (a JavaScript widget
backed by GitHub Discussions) — runs in the visitor's browser, not on a server.

**Why "update from GitHub" needs no server-side language.**
The auto-update is a **build pipeline**, not a running script. When a doc changes
in the repo, a **GitHub Action** (running on GitHub's servers, free) rebuilds the
HTML and pushes it to the host. Visitors always get finished static files.

**Why Google specifically?**
You wanted easy email + admin, strong spam handling, and Google Cloud
integration. Firebase Hosting *is* Google Cloud, and you already run Google
Workspace on just-a-geek.com — so site + email + cloud all sit under one Google
login and one admin console.

---

## 3. Findings that drove this (as of 2026-12-21)

- **JAG (just-a-geek.com) hosting is alive**, not gone: GoDaddy cPanel **Deluxe**,
  Apache 2.4.72, MariaDB 10.11, PHP selectable, SSL active. But it's shared /
  512 MB / no root — fine for static or PHP, impossible for a self-hosted forge.
- **The domain points away from its own hosting.** Its A record was moved to a
  GoDaddy "Website Builder / parking" IP, so visitors currently get a 404. (Not
  relevant to the new plan — we're using Google, not JAG.)
- **Domain portfolio (GoDaddy, live DNS):** just-a-geek.com, donovanworrell.com,
  justageek.us, akyellowcabsucks.com, technodada.com, 4thave.net,
  cuisine-review.com, wirelessalaska.com. All auto-renewed and current; three
  (4thave, cuisine-review, wirelessalaska) sit on dead parking nameservers.
- **Deliverability gaps found elsewhere** (just-a-geek.com had no SPF/DMARC for a
  while; technodada.com had a malformed SPF) — which is why Part 4 sets up
  `dosewithdignity.org` with SPF/DKIM/DMARC correct from day one.
- **`dosewithdignity.org`, `.com`, `.net` are all available** to register.

---

## 4. The setup checklist

Do these in order. Account-specific values (marked **[from console]**) are copied
from the screen in front of you at that step — don't guess them.

### Step 1 — Register the domains
- Register **`dosewithdignity.org`** (the canonical home).
- Register **`dosewithdignity.com`** and **`.net`** as defensive grabs.
- Simplest at **GoDaddy** (your DNS + forwarding live there already). Cloudflare
  Registrar or Porkbun are ~half the price if you don't mind a second account;
  the `.org` is the one that matters.
- ⚠️ Naming note to decide knowingly: "Dose with Dignity" echoes "Death with
  Dignity" (the assisted-dying movement). Probably fine/poignant for this cause —
  just go in aware of it.

### Step 2 — Redirect .com / .net → .org
- In the registrar, set **Domain Forwarding** on `dosewithdignity.com` and
  `dosewithdignity.net`:
  - Forward to: `https://dosewithdignity.org`
  - Type: **301 (permanent)**
  - Masking: **off**
- No hosting needed for the extras — forwarding is a registrar setting.

### Step 3 — Add the domain to Google Workspace
You already run Workspace on just-a-geek.com, so **add `dosewithdignity.org` to
that same Workspace** — no new account, same admin console, same Gmail spam
filtering. Pick one:
- **Domain alias (free, no new seat):** every address you already have also
  receives at `@dosewithdignity.org`, in your current inbox. *Recommended to
  start.* Admin console → Account → Domains → Manage domains → Add a domain →
  **"User alias domain."**
- **Secondary domain (~$7/user/mo per mailbox):** distinct logins like
  `hello@` / `press@dosewithdignity.org`. Same place → **"Separate domain."**

### Step 4 — DNS records for email (in the domain's DNS at your registrar)
Add these to `dosewithdignity.org`. (Workspace's guided setup will offer to add
them for you if GoDaddy is connected; otherwise add by hand.)

**MX — delivery to Gmail** (classic set, universally valid):
```
@   MX   1    aspmx.l.google.com.
@   MX   5    alt1.aspmx.l.google.com.
@   MX   5    alt2.aspmx.l.google.com.
@   MX   10   alt3.aspmx.l.google.com.
@   MX   10   alt4.aspmx.l.google.com.
```
*(Newer Workspace accounts may instead show a single `@ MX 1 smtp.google.com.` —
either is fine; use whatever the Admin console tells you.)*

**SPF — authorize Google to send** (one TXT at the apex; never more than one SPF):
```
@   TXT   "v=spf1 include:_spf.google.com ~all"
```

**DKIM — sign outgoing mail** (generate first, then publish):
- Admin console → Apps → Google Workspace → Gmail → **Authenticate email** →
  select `dosewithdignity.org` → **Generate new record** (choose **2048-bit**).
- It gives you a host like `google._domainkey` and a long value **[from console]**:
```
google._domainkey   TXT   "v=DKIM1; k=rsa; p=<LONG KEY FROM CONSOLE>"
```
- Back in the console, click **Start authentication** after the record is live.

**DMARC — monitoring, then enforcement** (start gentle):
```
_dmarc   TXT   "v=DMARC1; p=none; rua=mailto:dmarc@dosewithdignity.org; adkim=s; aspf=s; pct=100"
```
- Leave at `p=none` for ~2–4 weeks, read the reports, then tighten to
  `p=quarantine` and finally `p=reject` once SPF+DKIM are confirmed passing.

### Step 5 — Firebase Hosting (the static site host)
- Create a **Firebase project** (console.firebase.google.com) under your Google
  account — it's also a Google Cloud project, so this is the "Google Cloud
  integration."
- Enable **Hosting**.
- **Hosting → Add custom domain → `dosewithdignity.org`.** Firebase shows you:
  - a **TXT** verification record **[from console]** → add it in DNS, then verify;
  - **A records** (two IPv4 addresses) for the apex **[from console]** → add them.
  - Repeat **Add custom domain** for `www.dosewithdignity.org` (Firebase gives a
    record for it too, or set `www` to redirect to the apex).
- HTTPS certs are issued automatically once DNS propagates.

### Step 6 — The GitHub repo + auto-deploy
- Use the **public advocacy repo** created by `setup-github.sh` (public-safe docs
  only; PHI stays in Dropbox).
- Add a **GitHub Action** that, on every push to `main`:
  1. builds the markdown docs into accessible static HTML,
  2. deploys the result to Firebase Hosting.
- Deploy auth: a **Firebase service-account key** stored as the repo secret
  `FIREBASE_SERVICE_ACCOUNT` (generated in Firebase → Project settings → Service
  accounts). *Claude will generate the workflow file and the build config when we
  build the site — this runbook just records the shape.*

### Step 7 — Comments (no server)
- Enable **Discussions** on the repo (the `setup-github.sh` script already does).
- Add **Giscus** (giscus.app) to the site pages — it maps each page to a GitHub
  Discussion. Readers comment in the browser; it lands in GitHub. Pure
  client-side JavaScript; nothing to host.

### Step 8 — Accessibility baseline (build the site to these)
Because the cause *is* accessibility, the site should model it:
- Semantic HTML headings, skip-to-content link, visible focus states.
- High contrast (WCAG AA minimum), large resizable text, no text-in-images.
- Full keyboard navigation; tested with VoiceOver.
- `prefers-reduced-motion` respected; alt text on every image.

---

## 5. Costs (so there are no surprises)
- Domains: ~$12–20/yr each at GoDaddy (×3), or ~$10 each at Cloudflare/Porkbun.
- Email: **$0** if you use a **domain alias** on your existing Workspace;
  ~$7/user/mo only if you want separate mailboxes on the new domain.
- Hosting: **$0** — Firebase Hosting free (Spark) tier covers a docs site easily.
- GitHub: **$0** — public repo, Actions, Pages/Discussions all free.
- **Free email alternative** (if you ever want to skip Workspace entirely):
  **ImprovMX** forwards `you@dosewithdignity.org` → your Gmail for $0 (just MX
  records); reply via Gmail "send as."

---

## 6. Nonprofit question (parked, on purpose)
- Forming your own **501(c)(3)** now is premature — big overhead (IRS filing,
  3-person board, bylaws, annual 990s) for a project still being written. You
  don't need it to publish, advocate, meet legislators, or testify.
- The "ride someone's coattails" instinct is right: **fiscal sponsorship** (an
  existing nonprofit holds the tax-exempt status and lets your project operate
  under it) or **partnering** with an established disability/diabetes org.
- If a nonprofit ever does form, **Google for Nonprofits** gives Workspace free —
  one more reason the all-Google stack ages well.
- *(Organizational info, not legal/tax advice — worth a one-line check with Jay
  before forming anything.)*

---

## 7. Open decisions (what's still yours to make)
1. **Email mode:** domain alias (free) vs. secondary domain (separate mailboxes)?
2. **Registrar:** GoDaddy (simplest) vs. Cloudflare/Porkbun (cheaper)?
3. **The name:** final go on `dosewithdignity.org`, given the "Death with Dignity"
   echo?
4. Then: Claude builds the static site + the GitHub Action, and you do the
   registrar/Workspace/Firebase clicks from Part 4.

---

## Change log
- **2026-12-21 — v1.0.** Initial runbook. Captures the locked plan (static site on
  Firebase, `dosewithdignity.org`, Google Workspace email), the rationale for
  ruling out self-hosted forges and PHP/wiki/CMS options, the 2026-12-21 audit
  findings, the full setup checklist with DNS records, costs, and the parked
  nonprofit question.
