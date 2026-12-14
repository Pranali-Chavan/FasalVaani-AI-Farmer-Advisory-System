import fitz
import os
import json

PDF_FOLDER = "pdfs"
OUTPUT_FOLDER = "extracted"

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Check if PDF folder exists
if not os.path.exists(PDF_FOLDER):
    print(f"Error: '{PDF_FOLDER}' folder not found.")
    exit()

# Process every PDF
for filename in os.listdir(PDF_FOLDER):

    if not filename.lower().endswith(".pdf"):
        continue

    pdf_path = os.path.join(PDF_FOLDER, filename)

    print(f"Processing: {filename}")

    try:
        doc = fitz.open(pdf_path)

        pages = []

        for page_number, page in enumerate(doc, start=1):

            # Extract text
            text = page.get_text("text")

            # Clean unnecessary whitespace
            text = " ".join(text.split())

            # Skip empty pages
            if not text:
                continue

            pages.append({
                "page": page_number,
                "text": text
            })

        # Create final JSON object
        output = {
            "source": filename,
            "pages": pages
        }

        # Create output filename
        output_filename = os.path.splitext(filename)[0] + ".json"
        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_filename
        )

        # Save JSON
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                output,
                f,
                ensure_ascii=False,
                indent=2
            )

        doc.close()

        print(f"✓ Saved: {output_filename}")

    except Exception as e:
        print(f"✗ Error processing {filename}: {e}")

print("\nAll PDFs extracted!")