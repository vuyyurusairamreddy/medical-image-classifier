# Medical vs Non-Medical Image Classifier

Nihin Media K.K. Competency Assessment

A Python tool to classify images extracted from URLs or PDFs as medical or non-medical using a pre-trained vision transformer and rule-based enhancement.

---

## Features
- Extract images from website URLs (HTML `<img>` tags)
- Extract images from PDF files (embedded images)
- Classify images as "medical" or "non-medical" using:
  - Pre-trained ResNet-50 (ImageNet) via HuggingFace Transformers
  - Custom enhancement: contrast, grayscale, edge density, and keyword matching
- Outputs results as a JSON file with confidence scores

---

## Installation

1. Clone this repository and navigate to the project folder.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

**Required packages:**
- torch
- transformers
- numpy
- opencv-python
- pillow
- requests
- PyMuPDF
- beautifulsoup4

---

## Usage

### Command Line

```bash
python medical_image_classifier.py --input <URL or PDF path> --output <results.json> [--model <huggingface-model>]
```

- `--input/-i`: Required. URL or path to PDF file.
- `--output/-o`: Output JSON file (default: results.json)
- `--model/-m`: HuggingFace model name (default: microsoft/resnet-50)

**Examples:**

Classify images from a website:
```bash
python medical_image_classifier.py --input https://example.com --output results.json
```

Classify images from a PDF:
```bash
python medical_image_classifier.py --input document.pdf --output results.json
```

---

## Output Format

The output JSON will contain:
- `input_source`: Input URL or PDF path
- `total_images`: Number of images processed
- `medical_count`: Number classified as medical
- `non_medical_count`: Number classified as non-medical
- `average_confidence`: Average confidence score
- `results`: List of image results, each with:
  - `image_path`, `filename`, `classification`, `confidence`

---

## How It Works

1. **Image Extraction:**
   - From URL: Downloads images from `<img>` tags (common formats only)
   - From PDF: Extracts embedded images using PyMuPDF
2. **Classification:**
   - Preprocesses each image
   - Runs through ResNet-50 (ImageNet, HuggingFace)
   - Applies rule-based enhancement (contrast, grayscale, edge, keywords)
   - Assigns "medical" or "non-medical" label
3. **Results:**
   - Saves all results and statistics in a JSON file

---

## Limitations
- Not fine-tuned on medical datasets (uses ImageNet classes)
- Heuristic enhancement, not a certified medical tool
- Performance may vary with image quality and content

---

## Author
ML Engineer Candidate  
August 2025

---

For more details, see the code in `medical_image_classifier.py`.
