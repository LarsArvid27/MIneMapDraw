# Doodleseed

**[doodleseed.app](https://doodleseed.app/)**

Paint a rough Minecraft world map and find real seeds that look like it.

- Ocean, land and biome brushes, with a brush size slider, fill, undo and starter shapes
- Quick search (1 minute) or deep search (10 minutes to 8 hours, or until you stop it), which you can pause and resume
- Can also try the shape smaller or bigger, from half to double the map width
- Can look for the painted islands and lakes (an island in a lake on an island, four separate islands) instead of the exact outline
- Save a picture of up to 4 worlds with their seeds
- English and Spanish
- Java Edition 1.12.2 to 26.4
- Runs entirely in the browser, with no server

## Put it online

The site is plain files, with no build step.

- **GitHub Pages:** Settings > Pages > Deploy from a branch > `main`, `/ (root)`
- **Cloudflare:** connect this repository, leave the build command empty and use `/` as the output folder

## Files

| File | What it is |
| --- | --- |
| `index.html` | The page, its styles and its code |
| `engine.js` | The compiled seed search engine |
| `fonts.css` | The font, embedded |
| `icon.svg`, `icon-32.png`, `icon-180.png` | The site icon |
| `share-2.png` | Preview image for shared links |
| `engine/engine.c` | Source of the search engine |
| `engine/build.sh` | Rebuilds `engine.js` after changing `engine.c` |
| `engine/test.mjs` | Checks the engine for every Minecraft version: `node engine/test.mjs` |

## Credits

Biome generation uses [cubiomes](https://github.com/xpple/cubiomes) (MIT, © 2020 Cubitect). The font is Rubik (SIL Open Font License). Licence texts are in `licenses/`.

Not an official Minecraft product. Not approved by or associated with Mojang or Microsoft.
