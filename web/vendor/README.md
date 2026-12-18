# Vendored frontend libraries

The website has no build step and is served by FastAPI from `web/`, so these third-party files are copied here.
That way it works offline and inside the Docker image. Nothing here is modified.

| Path | Package (npm) | Version | License |
| --- | --- | --- | --- |
| `three/three.module.js`, `three/three.core.js` | `three` | 0.187.0 | MIT (`licenses/three.LICENSE`) |
| `three/addons/postprocessing/*`, `three/addons/shaders/*` | `three` (examples/jsm) | 0.187.0 | MIT |
| `gsap/gsap.min.js`, `gsap/ScrambleTextPlugin.min.js` | `gsap` | 3.15.1 | GSAP standard "no charge" license (https://gsap.com/standard-license) |
| `icons.svg` (37-symbol sprite built from `svg/*.svg`) | `pixelarticons` | 2.4.2 | MIT (`licenses/pixelarticons.LICENSE`) |
| `fonts/departure-mono-*` | `@fontsource/departure-mono` | 5.2.2 | SIL OFL 1.1 |
| `fonts/jetbrains-mono-*` | `@fontsource/jetbrains-mono` | 5.3.1 | SIL OFL 1.1 |

## Updating

```sh
npm i three gsap pixelarticons @fontsource/departure-mono @fontsource/jetbrains-mono   # in a scratch folder
```

Copy the same files listed above. To use a new icon, add a `<symbol id="i-NAME" viewBox="0 0 24 24">` to
`icons.svg`, holding the inner `<path>` of `pixelarticons/svg/NAME.svg`. Then reference it as
`<use href="vendor/icons.svg#i-NAME"/>` (HTML) or `icon("NAME")` (app.js).

## Which file uses what

- `lung.js`: three.js and the post-processing addons. It is resolved through the import map in `index.html`.
- `fx.js`, `app.js`: GSAP (optional; every effect falls back to plain behaviour without it).
- `style.css`: the fonts.
