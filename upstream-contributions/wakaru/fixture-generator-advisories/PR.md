# fix(deps): patch high-severity advisories in the fixture generators

- Fork branch: `dlworrell/wakaru:upstream/fixture-generator-advisories` (3 commits on `pionxzh/wakaru` `main` @ 28e5b77)
- Compare / open PR: https://github.com/pionxzh/wakaru/compare/main...dlworrell:wakaru:upstream/fixture-generator-advisories
- Patch series: `0001-…Metro.patch`, `0002-…Rollup…patch`, `0003-…Vite…patch` in this folder (`git am` onto `main`)

---

## Summary

`npm audit --package-lock-only` reports high-severity advisories in the
lockfiles of three fixture generators under `crates/core/tests/bundles/`.
This PR updates them. The checked-in bundles that the Rust tests read are
unchanged: each generator reproduces its `dist/` byte for byte with the new
lockfile.

Found while maintaining a vendored copy of wakaru.

## Changes

One commit per generator:

- **metro-gen**
  - browserslist 4.28.6 → 4.29.6 (GHSA-73wf-gq98-2v4g, GHSA-c83g-rgw3-j3cx), with its data packages.
  - ws 7.5.13 → 7.5.14 (GHSA-37g9-w4hg-h9qr).
  - image-size 1.2.1 → 2.0.3 (GHSA-5p2g-fcmc-qvqq, GHSA-w3rx-r6r6-pgpr).
  - browserslist and ws stay within their existing ranges. metro 0.87.0 requires `image-size ^1.0.2` and no 1.x release is patched, so `package.json` gains `"overrides": { "image-size": "2.0.3" }`. Metro uses image-size only for image assets, which the fixture source does not have. metro stays at 0.87.0, because 0.88 would change the generated bundles.
- **rollup-gen**
  - `@rollup/plugin-terser` `^0.4.4` → `^1.0.2`. 0.4.4 pulled in serialize-javascript 6.0.2 (GHSA-5c6j-r48x-rmvq, GHSA-m5mm-p8h7-m29v, GHSA-qj8w-gfj5-8c6v); 1.0.2 resolves serialize-javascript 7.1.4.
  - Plugin 1.x needs Node.js ≥ 20.
- **vite-gen** (lockfile only, all within existing ranges)
  - vite 6.3.5 → 6.4.6 (12 advisories, including GHSA-4w7w-66w2-5vf9 and GHSA-v6wh-96g9-6wx3).
  - postcss 8.5.14 → 8.5.34.
  - nanoid 3.3.12 → 3.3.20.
  - source-map-js 1.2.1 → 1.3.0.

Not included: a moderate terser advisory in metro-gen (GHSA-6jpm-p5cq-9q44).
Updating terser could change the minified fixture.

## Checks run

- `npm audit --package-lock-only` after the change:
  - metro-gen: 1 moderate (terser), no high or critical.
  - rollup-gen: 0 vulnerabilities.
  - vite-gen: 0 vulnerabilities.
- Fixture reproduction (Node.js 22.23 / npm 10.9): `npm ci && npm run generate` (metro-gen) and `npm ci && bash generate.sh` (rollup-gen, vite-gen). `git status` showed no change under any `dist/`.
- The lockfiles were regenerated with both npm 10 and npm 11; the results are identical.
- The Rust suites were not rerun. They read only `dist/`, which is unchanged.

Prepared with the help of Claude Code
