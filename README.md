# Omoikane-50M-A27M — project page

A one-page technical-report site for **Omoikane-50M-A27M**, a hybrid Gated DeltaNet + multi-head latent attention
mixture-of-experts language model (48.3M parameters, 27.1M active per token) trained from scratch with MLX on a
single Mac mini M4.

The look follows the [JOSIE model family page](https://goekdeniz-guelmez.github.io/JOSIE-Model-Family/) (same colour
tokens, Space Grotesk + Instrument Serif, section patterns, light and dark mode), rebuilt as plain static files: no
build step, no framework, no dependencies.

```
index.html          the page (all content and numbers live here)
assets/site.css     styles
assets/site.js      scroll edge, reveal on scroll, code tabs, copy buttons (works without JS too)
assets/viz.css      styles of the animated explainers
assets/viz.js       the four animations in “Inside the model” (no dependencies)
assets/landscape3d.js  the interactive 3D loss landscape at the top (WebGL, no dependencies)
assets/omoikane-engine.js  the model in plain JavaScript: tokenizer, Gated DeltaNet / MLA / MoE decode, sampling
assets/omoikane-worker.js  Web Worker that downloads a checkpoint from Hugging Face and generates
assets/playground.js, playground.css  the playground UI (Complete and Chat)
assets/data/landscapes.json  its data: the measured 25 × 25 loss grids and snapshot paths of Base, Base-4K, Instruct
assets/favicon.svg
assets/img/         web-sized figures from paper/figures and the Blender loss-landscape renders
.nojekyll           tells GitHub Pages to serve the files as they are
```

## Preview locally

```sh
cd omoikane-site
python3 -m http.server 8765
# open http://localhost:8765
```

## The playground (runs the model in the browser)

The “Playground” section runs Omoikane locally in the visitor's browser; no server is involved. When a visitor
clicks *Load*, a Web Worker (`assets/omoikane-worker.js`) asks the Hugging Face API for the repository's current
commit, downloads `config.json`, `tokenizer.json` and `model.safetensors` (193 MB, float32) from that commit, and
keeps them in the browser's Cache Storage, so a second visit loads in a moment. `assets/omoikane-engine.js` is a
token-by-token JavaScript port of `modeling_omoikane_mlx.py`: the byte-level BPE tokenizer, Gated DeltaNet layers
with their recurrent state and convolution buffer, MLA layers with a latent cache of 112 numbers per token (weight
absorption), group-limited top-4 MoE routing with the shared expert, and the tied head (the MTP layer is skipped).

Checked against the MLX implementation on the final Base and Instruct checkpoints: identical token ids on test
strings (Unicode, code, contractions, whitespace), logits within 5 × 10⁻⁵, and identical greedy continuations. It
generates about 45 tokens per second in the browser on an Apple M4 (one thread).

- **Complete**: Base and Base-4K continue a prompt (optionally starting with `<|begin|>`, as in pre-training).
  Hover a generated token to see the model's top 5 at that step.
- **Chat**: Instruct with the JOSIE chat template (ChatML, persona system prompt, optional extra instruction).
  Turns reuse the model's state, so only new tokens are processed. **Chat** turns itself on as soon as
  `Goekdeniz-Guelmez/Omoikane-50M-A27M-Chat` exists on Hugging Face; nothing on the site needs to change.

## The 3D landscape at the top

The hero is a live WebGL rendering of the measured loss landscapes from `runs/landscape/*/landscape.json`, exported to
`assets/data/landscapes.json` (17 KB): for Base, Base-4K and Instruct, the next-token loss on a 25 × 25 grid of the
plane spanned by the two directions the weight snapshots moved most, and the snapshots projected onto it. It is drawn
like the Blender render in the paper (log-scale viridis, contour lines, direction 1 stretched 1.35×, relief 0.42× the
widest extent) and starts from the same camera.

Drag to turn it (swipe sideways on a phone), pinch or ⌘/Ctrl + scroll to zoom, double-click or ↺ to reset, and use
the arrow keys, + / − and 0 when it has focus. The buttons switch between the three phases (the surface morphs) and
show or hide the training path; hovering a snapshot or the surface reads out the loss there. It drifts slowly when
left alone (not with reduced motion) and stops rendering when it is off screen. Without WebGL the static render
(`assets/img/hero.jpg`) stays in place.

## The animations

The “Inside the model” section has four animations, built by `assets/viz.js` from plain HTML and CSS:

1. **Forward pass**: one token from id to logits through the ten layers, block by block, with each block's shape,
   parameters and cache; the *Positions* button shows the three blocks that use rotary positions.
2. **Decoding cache**: the numbers each layer holds as the context grows to 4,096 tokens, against an all-attention
   model with the same heads (fixed 28,032 per GDN layer, 112 per token per MLA layer, 768 per token per attention
   layer).
3. **Gated delta rule**: a toy 8 × 8 head computed live: decay by α, recall Sᵀk, write β k (v − Sᵀk)ᵀ.
4. **Routing**: sigmoid scores, the best 2 of 4 groups, top-4 experts plus the shared one, and the bias update
   that balances the load (simulated scores, exaggerated bias step).

Each plays only while it is on screen, can be paused, stepped and scrubbed, and does not autoplay when the visitor
asks for reduced motion. Shapes, counts and cache sizes are the model's; the words, chosen experts, toy state and
router scores are illustrative, and each panel says so.

## Publish with GitHub Pages

The repository is [Goekdeniz-Guelmez/Omoikane](https://github.com/Goekdeniz-Guelmez/Omoikane); the page will live at
<https://goekdeniz-guelmez.github.io/Omoikane/>, which `index.html` already uses for its canonical and link-preview
URLs.

1. Push this folder to the (empty) repository's `main` branch:

   ```sh
   cd omoikane-site
   git init -b main
   git add .
   git commit -m "Omoikane-50M-A27M project page"
   git remote add origin https://github.com/Goekdeniz-Guelmez/Omoikane.git
   git push -u origin main
   ```

2. On GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch**, branch `main`, folder
   `/ (root)`. The site is live a minute or two later.
3. Optional: set the repository's *Website* field to <https://goekdeniz-guelmez.github.io/Omoikane/>.

Page links and images are relative, so the page itself also works under another name or a custom domain; only the
`og:url`, `og:image`, `twitter:image` and `canonical` tags in the `<head>` name the Pages URL.

## Technical report

The compiled report is at the root of this folder as **`Omoikane_technical_report.pdf`** (86 pages, compiled
2 December 2026). On load, `assets/site.js` asks the
server whether that file exists, and if it does it switches on every report link on the page:

- **Paper ↓** in the navigation
- **Read the technical report ↗** in the model-family section
- **Download report ↓** under the headline numbers
- **Download the report (PDF) ↓** under the BibTeX entry
- **Technical report (PDF) ↓** in the closing links

With JavaScript off they read “coming soon”. To publish a new version of the report, replace the PDF under the same
name and push; if the page count or size changes, update them in the report section of `index.html`. To use another
file name or a path such as `paper/omoikane.pdf`, change `data-report` on the `<html>` tag and the `howpublished` URL
in the BibTeX entry.

## When Chat is public

The Chat results are on the page: the released Chat model is step 250 of the preference run, and the reward-hacking
finding (step 500) is in the Chat phase of the training section. Only the release is missing, because the
`Goekdeniz-Guelmez/Omoikane-50M-A27M-Chat` repository is still private. The playground's **Chat** button turns itself on
as soon as the repository is public. By hand: link the Chat model card in the model-family section and the closing
links (search `index.html` for `Coming soon`), and change the card's “Coming soon” pill.

## Sources

Every number comes from the technical report (`Omoikane_technical_report.pdf` in this folder), the benchmark files
of the training runs, or the public model cards of Omoikane-50M-A27M-Base, -Base-4K and -Instruct. The training
repository is not needed to build or change the site: everything the page uses is in this folder. Figures were
exported from the report's figures (PNG diagrams
resized to WebP, result PDFs rendered with PyMuPDF) and from the Blender renders of the loss landscapes. Fonts load
from Google Fonts; self-host them under `assets/` if you prefer no third-party requests.
