from io import BytesIO
from pypdf import PdfReader


def extract_text_from_pdf(pdf_bytes):

    pdf = PdfReader(BytesIO(pdf_bytes))

    extracted_text = []

    for page in pdf.pages:

        text = page.extract_text()

        if text:
            extracted_text.append(text)

    return "\n".join(extracted_text)


def chunk_text(text, chunk_size=700, overlap=100):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks