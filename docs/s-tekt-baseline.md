# S-TEKT Recognition — baseline

This branch is an independent development baseline based on Lipla-jp. Upstream code and its MIT license remain intact.

- Upstream: https://github.com/ikeboo/Lipla-jp
- Baseline source commit: `4f796a37aa39b75c7ca46cbe34c746ccefe9aa75`
- Package version: 0.4.1; Python >=3.11; ONNX Runtime >=1.24.4.

## Reproducible evaluation

1. Install the locked dependencies in an isolated environment (`uv sync --locked`); keep upstream source unmodified for the first comparison.
2. Run the existing `pytest` suite and record the execution environment, source commit and results.
3. Verify the license and provenance of each detector/OCR weight, dictionary and conversion before redistribution; record the model revision and SHA-256 separately. The upstream code license is not a blanket license for model assets.
4. Run the same authorized evaluation images using OpenOCRv2 CTC, OpenOCRv2 AR and PP-OCRv6. Record detection failures separately from field recognition errors and measure initialization, warm inference and per-image latency separately.
5. Evaluate area, classification number, kana and serial number independently and as an exact full-plate match against verified labels. Do not silently coerce missing or uncertain results to a successful match.

## Data boundary

Use upstream samples only within their permitted scope and synthetic or expressly authorized test images. Do not commit real-world private plate images, credentials or personal data. Keep the evaluation outputs local unless reviewed for disclosure. Production integrations are out of scope for this baseline.

Status: baseline specification committed; actual inference and acceptance measurements pending.
