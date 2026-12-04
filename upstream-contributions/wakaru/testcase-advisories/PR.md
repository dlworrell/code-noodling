# fix(deps): update vulnerable packages in the browserify and webpack5 testcases

- Fork branch: `dlworrell/wakaru:upstream/testcase-advisories` (1 commit on `pionxzh/wakaru` `main` @ 28e5b77)
- Compare / open PR: https://github.com/pionxzh/wakaru/compare/main...dlworrell:wakaru:upstream/testcase-advisories
- Patch: `0001-fix-deps-update-vulnerable-packages-in-the-browserif.patch` in this folder

---

## Summary

`pnpm audit` reports critical and high advisories in two testcase lockfiles:
`testcases/browserify` has 6 critical and 10 high, and `testcases/webpack5` has
1 critical and 4 high. Every fix is within the existing version ranges, so only
the `pnpm-lock.yaml` files change. Both lockfiles were updated with the pinned
`pnpm@8.15.2`, using `pnpm update --depth Infinity --lockfile-only <packages>`,
so they keep lockfile format 6.0. The built `dist/index.js` of each testcase is
unchanged.

Found while maintaining a vendored copy of wakaru.

## Changes

- **browserify**
  - pbkdf2 3.1.2 → 3.1.7
  - sha.js 2.4.11 → 2.4.12
  - cipher-base 1.0.4 → 1.0.7
  - elliptic 6.5.4 → 6.6.1
  - browserify-sign 4.2.1 → 4.2.6
  - shell-quote 1.8.1 → 1.12.0
  - minimatch 3.1.2 → 3.1.5
  - brace-expansion 1.1.11 → 1.1.22
  - plus the helper packages the newer pbkdf2, sha.js and browserify-sign releases depend on (to-buffer, call-bound, es-errors, …)
- **webpack5**
  - cross-spawn 7.0.3 → 7.1.2 (GHSA-ghv9-86vm-4v8m, critical)
  - browserslist 4.21.10 → 4.29.6
  - terser-webpack-plugin 5.3.9 → 5.6.1, which no longer depends on serialize-javascript (6.0.1 had high advisories)
  - webpack stays at 5.88.2.

`testcases/webpack4` is not touched. Its lockfile has many critical advisories,
and Babel 6's babel-traverse has no patched 6.x release, so it needs a toolchain
decision rather than a lockfile refresh.

## Checks run

- `pnpm audit` after the change:
  - browserify: 2 low and 6 moderate, no high or critical.
  - webpack5: 2 low and 2 moderate, no high or critical.
- Rebuild with `pnpm install --frozen-lockfile && pnpm run build`:
  - browserify: `dist/index.js` is byte-identical.
  - webpack5: `dist/index.js` is byte-identical. `dist/index.js.map` differs only in `sourcesContent` line endings, because the committed map has CRLF sources. A rebuild from the unchanged `main` lockfile shows the same difference.
- The Rust tests were not rerun; the bundles they read are unchanged.

Prepared with the help of Claude Code
