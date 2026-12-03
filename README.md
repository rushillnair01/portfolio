# Rushill Nair — portfolio

Astro static site with a hand-written WebGL2 hero (about 5 KB gzipped). No frameworks run in the browser apart from that one script.

## Run it

    npm install
    npm run dev       # http://localhost:4321
    npm run build     # static site in dist/, deploy anywhere (Vercel, Netlify, GitHub Pages)

Pushes to `main` build and publish to GitHub Pages (`.github/workflows/deploy.yml`):
https://rushillnair01.github.io/portfolio/. Needs Node 22.23+ locally (Astro 7).

Design: Index direction. Bone paper, black ink, one cobalt accent, Archivo throughout.
Layout in `src/components/IndexPage.astro`, colours and type in `src/styles/global.css`.

## Put your own photo in the hero

The site currently uses stand-in data. To swap in the real model run on your photo:

    pip install torch timm pillow numpy
    python tools/extract_dino.py path/to/your-photo.jpg

Add `--model dinov2` for DINOv2 with registers. This runs the model once (CPU is fine, a few seconds) and writes `public/model/portrait.webp`
and `public/model/data.json`. Rebuild and the animation plays the real attention maps,
embeddings and patch similarities. Best results: facing the camera, plain background, even light.
If your face sits high or low in the frame, adjust `--focus-y` (0 = top, 1 = bottom).

Until then the hero runs on stand-in data from `tools/make_standin_cnn.py`, built from the internal
features of a person-segmentation CNN (U2-Net via rembg). It looks the part, but it is not a transformer.

## Detection boxes in the hero

    curl -L -o tools/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
    python tools/detect_boxes.py

Runs YOLOX-s (COCO objects) and OpenCV's face detector on the portrait and stores the boxes in data.json.
Run it after any script that rewrites data.json.

## The name and the other attention maps

    pip install torch timm pillow numpy fonttools brotli scikit-image
    python tools/extract_name.py "Rushill Nair"   # public/model/name.json: DINO's maps of the name, set in Archivo
    python tools/extract_gallery.py               # public/model/gallery.json: maps of other images

Each letter of the name at the top is cut out of a live DINO attention map from the portrait or the gallery
(`src/scripts/name.ts`). Attention colours come from one ramp in the page's palette (`src/scripts/palette.ts`),
used by the name and by the hero's live similarity view. (`extract_name.py` maps the lettering itself; the page
no longer draws it.)
The small maps across the page (`src/scripts/maps.ts`) mix the portrait with the gallery images; the
reading map in the corner always walks the drum kit. Drum photo: "A drum kit made by Mapex Drums",
Cacon Photos, CC BY 4.0, Wikimedia Commons (`tools/images/drums.jpg`).

## Underwater demo scenes

`public/demos/uie-<n>-raw.webp` and `uie-<n>-enhanced.webp` (16:10), listed in `profile.uie.scenes`.
The demo cycles through them; the thumbnails jump between them.

## The ForceCast scene

`src/scripts/forcecast.ts`: an SUV on procedurally generated terrain with a simple spring-damper suspension;
the camera zooms into the front wheel, where a simulated "measured" load plays against the "predicted" one.
All signals are simulated, not Mahindra data.

## Edit the content

Everything written on the page lives in `src/data/profile.ts`.

## What's where

- `src/components/Hero.astro`: hero layout and the name reveal
- `src/scripts/hero/`: WebGL renderer, timeline and shaders; `intro.ts` draws the panels around the portrait
  during the intro (patchify, feature PCA, self-attention matrix, heads, layers; no captions).
  While it plays the page carries `hero-intro`: the stage is centred and large, the name and text wait, and at
  the end the stage morphs into its column (View Transitions where supported).
- `src/scripts/uie.ts`, `src/scripts/forcecast.ts`: the two project demos
- `src/scripts/palette.ts`: the shared colour ramp (navy, violet, burgundy, crimson, ember, peach)
- `src/pages/index.astro`: sections and their layout
- `src/styles/global.css`: colours, type scale
- `tools/`: data pipeline (real model + stand-in)
