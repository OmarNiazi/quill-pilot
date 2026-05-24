"""Clean and preprocess raw text files for training.

Streams the cleaned corpus directly to disk to keep RAM usage low
even for multi-GB datasets.
"""

import re
from pathlib import Path

from tqdm import tqdm


DOC_SEP = "\n\n<|endoftext|>\n\n"


def clean_text(text: str) -> str:
    """Clean a single text document."""
    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove page numbers / headers that sneak through
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)

    # Normalize quotes
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")

    # Normalize dashes
    text = text.replace("\u2014", " -- ")
    text = text.replace("\u2013", " - ")

    # Remove excessive blank lines (keep paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def extract_epub(epub_path: Path) -> str:
    """Extract plain text from an epub file."""
    from bs4 import BeautifulSoup
    import zipfile

    text_parts = []
    with zipfile.ZipFile(epub_path, "r") as z:
        for name in z.namelist():
            if name.endswith((".xhtml", ".html", ".htm")):
                with z.open(name) as f:
                    soup = BeautifulSoup(f.read(), "html.parser")
                    text_parts.append(soup.get_text(separator="\n"))

    return "\n\n".join(text_parts)


def append_cleaned_document(out_f, text: str) -> int:
    """Clean a document and append to the corpus output file. Returns bytes written."""
    cleaned = clean_text(text)
    if len(cleaned) < 500:
        return 0
    out_f.write(cleaned)
    out_f.write(DOC_SEP)
    return len(cleaned)


def process_hf_file_streaming(hf_path: Path, out_f, chunk_mb: int = 50) -> tuple[int, int]:
    """Stream-process a large HF dataset file without loading fully into RAM.

    HF files are already newline-separated with our DOC_SEP markers.
    We read in chunks, split on DOC_SEP, clean each doc, write out.
    """
    total_chars = 0
    n_docs = 0

    file_size = hf_path.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    n_chunks = (file_size + chunk_bytes - 1) // chunk_bytes

    leftover = ""
    with open(hf_path, "r", encoding="utf-8", errors="replace") as in_f:
        for _ in tqdm(range(n_chunks), desc=f"  {hf_path.name}", unit="chunk"):
            raw = in_f.read(chunk_bytes)
            if not raw:
                break
            buf = leftover + raw

            # Split on doc separators and process all but last incomplete doc
            parts = buf.split(DOC_SEP.strip())
            leftover = parts[-1]
            for doc in parts[:-1]:
                written = append_cleaned_document(out_f, doc)
                if written:
                    total_chars += written
                    n_docs += 1

        # Final leftover
        if leftover.strip():
            written = append_cleaned_document(out_f, leftover)
            if written:
                total_chars += written
                n_docs += 1

    return total_chars, n_docs


def process_all(raw_dir: str, output_file: str):
    """Stream-clean all sources into a single training corpus."""
    raw_path = Path(raw_dir)
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_chars = 0
    total_docs = 0

    with open(out_path, "w", encoding="utf-8") as out_f:
        # ── Gutenberg .txt files ──
        txt_files = sorted(raw_path.glob("pg*.txt"))
        print(f"Found {len(txt_files)} Gutenberg files")
        for f in tqdm(txt_files, desc="Gutenberg"):
            text = f.read_text(encoding="utf-8", errors="replace")
            written = append_cleaned_document(out_f, text)
            if written:
                total_chars += written
                total_docs += 1

        # ── HuggingFace streaming sources ──
        hf_files = [
            "fineweb_edu.txt",
            "wikipedia.txt",
            "subtitles.txt",
            "wikitext103.txt",   # legacy v1
            "bookcorpus.txt",    # legacy v1
        ]
        for hf_file in hf_files:
            hf_path = raw_path / hf_file
            if hf_path.exists():
                size_mb = hf_path.stat().st_size / (1024 * 1024)
                print(f"\nStreaming {hf_file} ({size_mb:.0f} MB)...")
                chars, docs = process_hf_file_streaming(hf_path, out_f)
                total_chars += chars
                total_docs += docs
                print(f"  Added {docs:,} docs ({chars / 1024**2:.0f} MB cleaned)")

        # ── Custom books ──
        custom_dir = raw_path / "custom"
        if custom_dir.exists():
            custom_files = sorted(
                list(custom_dir.glob("*.txt")) +
                list(custom_dir.glob("*.epub"))
            )
            if custom_files:
                print(f"\nFound {len(custom_files)} custom book(s)")
                for f in tqdm(custom_files, desc="Custom"):
                    if f.suffix == ".epub":
                        text = extract_epub(f)
                    else:
                        text = f.read_text(encoding="utf-8", errors="replace")
                    written = append_cleaned_document(out_f, text)
                    if written:
                        total_chars += written
                        total_docs += 1

    size_mb = total_chars / (1024 * 1024)
    file_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nCorpus: {total_docs:,} documents, {size_mb:.0f} MB cleaned content")
    print(f"File size on disk: {file_mb:.0f} MB -> {output_file}")


if __name__ == "__main__":
    process_all("data/raw", "data/processed/corpus.txt")
