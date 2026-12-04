# fix(deps): update cross-spawn and zod in the docs site lockfiles

- Fork branch: `dlworrell/wakaru:upstream/docs-site-advisories` (1 commit on `pionxzh/wakaru` `main` @ 28e5b77)
- Compare / open PR: https://github.com/pionxzh/wakaru/compare/main...dlworrell:wakaru:upstream/docs-site-advisories
- Patch: `0001-fix-deps-update-cross-spawn-and-zod-in-the-docs-site.patch` in this folder

---

## Summary

`npm audit` reports a critical and a high advisory in `docs-site/package-lock.json`
and a critical one in `docs-site/examples/shop-demo/package-lock.json`. All are
fixed within the existing version ranges, so only the two lockfiles change.

Found while maintaining a vendored copy of wakaru.

## Changes

- `docs-site/package-lock.json`
  - cross-spawn 7.0.6 → 7.1.2, through eslint (GHSA-ghv9-86vm-4v8m, critical).
  - zod 4.5.4 → 4.6.7, through fumadocs-core, fumadocs-mdx and eslint-plugin-react-hooks (GHSA-mrhx-c7xc-m3w5, high).
- `docs-site/examples/shop-demo/package-lock.json`
  - cross-spawn 7.0.6 → 7.1.2, through webpack-cli (GHSA-ghv9-86vm-4v8m, critical).

Both were updated with `npm update <pkg> --package-lock-only` using Node.js 24 /
npm 11.19, the versions the docs-site workflow uses. npm 11 also records six
bundled dependencies of `@tailwindcss/oxide-wasm32-wasi` that the previous
lockfile left out. No other package changes.

Not included: moderate advisories that remain.
- docs-site: next 16.4.3 (`next build` prints its upgrade reminder), typescript-eslint, minimatch.
- shop-demo: fast-uri, terser, webpack.

## Checks run

- `npm audit --package-lock-only` after the change:
  - docs-site: 8 moderate, no high or critical.
  - shop-demo: 1 low and 2 moderate, no high or critical.
- docs-site, Node.js 24.22 / npm 11.19:
  - `npm ci`: OK.
  - `npm test`: 2 files, 7 tests passed.
  - `npm run types:check`: OK.
  - `npm run build`: 64 static pages generated. The first attempt in this environment ended in an esbuild service error; a rerun succeeded.
- shop-demo: `npm ci && npm run build`. webpack 5.101.3 compiled successfully.

Prepared with the help of Claude Code
