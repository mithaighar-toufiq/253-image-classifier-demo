# 253 Image Classifier Demo - AI

Built by MITHAIGHAR TOUFIQ

## What it is

A local image classification demo. Upload a photo, draw on the canvas, or load one of eight built-in sample scenes (Sky, Ocean, Forest, Desert, Sunset, Night, Snow, City), and the page labels the image with the closest of eight broad scene categories.

Honest limits: this is a demo heuristic, not a real neural network and not deep learning. There is no trained model, no object recognition and no measured accuracy. A green wall will be labelled Forest and a blue shirt may be labelled Ocean, because only colors and edge density are measured. Percentages shown are relative vote shares between categories, never accuracy. Images are processed locally on a canvas and are never uploaded or stored.

## Features

- Upload an image file (validated: image type only, 8 MB maximum), drawn to fill the canvas
- Eight built-in sample scenes drawn with code, so the demo works with zero image files
- Freehand drawing tools: brush color, brush size, solid fill, clear canvas, mouse and touch support
- Canvas feature extraction: mean red / green / blue, brightness, saturation, edge density, warm / green / blue pixel shares, dark and bright pixel shares (11 features)
- Color histogram with 8 bins per channel
- k-nearest-neighbours classifier (k selectable: 1, 3, 5 or 7) against 24 embedded hand-made sample feature vectors, 3 per category
- Ranked category match shares, feature bars, and a nearest-neighbours table with distances
- Classification history in localStorage (label, source and time only, never the image)
- Fully offline: open index.html from disk, no CDN, no fonts, no external images, no network

## How to run

Open `index.html` in any modern browser. No server or install step is needed. Quick test: load the Forest sample and classify, then fill the canvas solid blue and classify again to watch the label flip to a water or sky category.

## How the algorithm works

1. Feature extraction: the canvas pixels are scanned once. Channel means, brightness and saturation describe overall color; warm, green-dominant and blue-dominant pixel shares describe which hues dominate; dark and bright shares describe exposure; edge density counts how often neighbouring pixels differ in brightness by more than 40, a rough texture measure.
2. The result is an 11-number feature vector. All shape and object information is discarded at this step, which is exactly why this is a heuristic demo rather than real image understanding.
3. k-NN voting: Euclidean distance is computed to each of the 24 sample vectors. The k closest samples vote for their category with weight 1 / (distance + 0.01), so closer samples count more.
4. The winning category, the relative vote shares and the nearest samples are displayed so the decision is fully inspectable.

## Files

- `index.html` - page structure and inline SVG logo
- `style.css` - dark slate and lime lab design, responsive
- `script.js` - feature extraction, k-NN, sample scenes, drawing and UI wiring
- `README.md` - this file

Built by MITHAIGHAR TOUFIQ
