"""Read resume text from PDF, DOCX or TXT files."""

import io
from pathlib import Path


def _as_bytes_and_suffix(file):
    """Return (bytes, suffix) for a path, an uploaded file or raw bytes."""

    if isinstance(file, (bytes, bytearray)):

        return bytes(file), ""

    name = getattr(file, "name", None)

    if name:
        suffix = Path(name).suffix.lower()
    elif isinstance(file, (str, Path)):
        suffix = Path(file).suffix.lower()
    else:
        suffix = ""

    if hasattr(file, "getvalue"):

        return file.getvalue(), suffix

    if isinstance(file, (str, Path)):

        return Path(file).read_bytes(), suffix

    if hasattr(file, "read"):

        data = file.read()
        file.seek(0)

        return data, suffix

    raise ValueError("Unsupported resume input.")


def _sniff_suffix(data):
    """Detect the file type from its signature when the name is missing."""

    if data.startswith(b"%PDF"):
        return ".pdf"

    if data.startswith(b"PK\x03\x04"):
        return ".docx"

    return ""


def _read_pdf(data):

    try:
        import pdfplumber

    except ImportError as error:
        raise RuntimeError(
            "pdfplumber is not installed. Run: pip install pdfplumber"
        ) from error

    pages = []

    with pdfplumber.open(io.BytesIO(data)) as pdf:

        for page in pdf.pages:

            text = page.extract_text()

            if text:
                pages.append(text)

    return "\n".join(pages)


def _read_docx(data):

    try:
        import docx

    except ImportError as error:
        raise RuntimeError(
            "python-docx is not installed. Run: pip install python-docx"
        ) from error

    document = docx.Document(io.BytesIO(data))

    parts = [paragraph.text for paragraph in document.paragraphs]

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)

    # Contact details often sit in the page header or footer.
    for section in document.sections:

        for container in (section.header, section.footer):

            parts.extend(
                paragraph.text
                for paragraph in container.paragraphs
            )

            for table in container.tables:
                for row in table.rows:
                    for cell in row.cells:
                        parts.append(cell.text)

    return "\n".join(part for part in parts if part.strip())


def _read_txt(data):

    for encoding in ("utf-8", "utf-16", "latin-1"):

        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue

    return data.decode("utf-8", errors="ignore")


def extract_resume_text(resume_file):
    """Extract plain text from a resume file.

    Accepts a Streamlit UploadedFile, a file path or raw bytes. The type comes
    from the file name, or from the file signature when there is no name.
    """

    data, suffix = _as_bytes_and_suffix(resume_file)

    if not data:
        raise ValueError("The uploaded file is empty.")

    if suffix not in (".pdf", ".docx", ".txt", ".md"):
        suffix = _sniff_suffix(data) or ".pdf"

    if suffix == ".docx":
        text = _read_docx(data)
    elif suffix in (".txt", ".md"):
        text = _read_txt(data)
    else:
        text = _read_pdf(data)

    text = text.strip()

    if not text:
        raise ValueError(
            "No readable text was found. The resume may be a scanned image."
        )

    return text


if __name__ == "__main__":

    import sys

    if len(sys.argv) > 1:
        print(extract_resume_text(sys.argv[1])[:1000])
    else:
        print("Usage: python resume_parser.py path/to/resume.pdf")
