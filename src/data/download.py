"""Download training data from multiple sources for QuillPilot v2."""

import re
from pathlib import Path

from gutenbergpy.textget import get_text_by_id, strip_headers
from tqdm import tqdm

# ─── Gutenberg: Fantasy & Adventure (core signal) ──────────────────────
FANTASY_BOOK_IDS = [
    # George MacDonald
    1933, 34339, 3028, 4263,
    # William Morris
    3172, 169, 3265, 6471,
    # Lord Dunsany
    8129, 7477, 13642, 8190, 12574, 11232, 8419,
    # H. Rider Haggard
    2166, 2727, 2764, 5174, 5228, 5746, 2841,
    # Edgar Rice Burroughs
    62, 64, 68, 63, 81, 72, 1401, 615, 149, 1340,
    # L. Frank Baum (Oz series)
    55, 54, 517, 419, 30852, 33361, 18264, 26624,
    # Lewis Carroll
    11, 12,
    # E.R. Eddison
    61345,
    # James Branch Cabell
    6053, 9498, 11498,
    # Robert E. Howard
    42664, 42183,
    # H.P. Lovecraft
    68283, 70912, 73233, 68532, 70652,
    # Abraham Merritt
    16331, 6988, 21854, 11694,
    # Andrew Lang (Fairy Books)
    640, 3082, 2892, 3312, 4357, 3435, 7449, 4093, 5765, 12901,
    # Norse/Celtic mythology
    699, 14368, 24268, 49010, 14264,
    # Jonathan Swift
    829,
    # Homer
    3160, 6130,
    # Gothic / Supernatural
    600, 696, 345, 84, 35, 36, 159, 5230, 16, 910,
]

# ─── Gutenberg: Classic & General Fiction ──────────────────────────────
CLASSIC_FICTION_IDS = [
    # Dickens
    98, 1400, 766, 580, 730, 1023, 963, 700, 883, 564,
    # Austen
    1342, 161, 158, 105, 121, 141,
    # Twain
    76, 74, 86, 1837, 102, 245, 3176,
    # Dostoevsky
    2554, 28054, 600, 8117,
    # Tolstoy
    2600, 1399, 243, 985,
    # Hugo
    135, 2610,
    # Melville
    2701, 15,
    # Bronte
    768, 1260, 767, 969,
    # Hardy
    110, 153, 3043, 542,
    # Wilde
    174, 854, 844, 301,
    # Conrad
    219, 927, 526, 974, 2021,
    # Dumas
    1184, 1257,
    # Defoe
    521, 370,
    # Stevenson
    120, 45, 421, 331,
    # Doyle
    1661, 108, 139, 244, 834, 2097, 2852,
    # Kipling
    35997, 1937, 2226, 236, 142,
    # London
    215, 910, 1164, 1056,
    # Fitzgerald
    64317,
    # Alcott
    514, 37106,
    # Eliot
    145, 550, 2437,
    # Hawthorne
    33, 77, 508, 9226,
    # Cooper
    3285, 940, 543,
    # Virgil
    228,
    # Cervantes
    996,
    # Scott
    82, 1208, 6916, 4814,
    # Trollope
    815, 5764, 3746, 3170,
    # Collins
    583, 526, 1628,
    # James
    209, 432, 2833, 2999,
    # Wharton
    541, 284, 306, 4305,
    # Crane
    73, 1434,
    # Austen-era
    5200,  # The Metamorphosis (Kafka)
    # Chekhov
    13415, 7986, 1883,
    # Turgenev
    8597, 6900,
    # Gogol
    1197, 36255,
    # Flaubert
    2413, 28129,
    # Zola
    5154, 8431,
    # Maupassant
    3077, 21327,
    # Balzac
    1237, 23060,
    # Stendhal
    44747,
    # More Russian
    4217, 28054,  # Karamazov parts
]

# ─── Gutenberg: Broader literature (drama, essays, history) ────────────
BROADER_LIT_IDS = [
    # Shakespeare (plays are a great dialogue corpus)
    1524, 1112, 1533, 2242, 1777, 2265, 2261, 1129, 1128, 1127,
    1540, 1538, 1535, 2240, 2253, 1795, 2243, 1790, 1793,
    # Milton
    26, 20, 1745,
    # Chaucer
    2383, 43089,
    # Poe
    25525, 2147, 2148, 2149, 2150, 2151,
    # Essays / non-fiction prose
    41, 408,  # Sketches, American Notes
    # Plato
    1497, 1656, 1572, 1497, 1750,
    # Aristotle
    8438, 6762,
    # Nietzsche
    1998, 4363, 7205, 38145,
    # Marcus Aurelius
    2680,
    # Carroll's Sylvie & Bruno
    651, 620,
    # More adventure/travel
    103, 164,  # 20k Leagues, Journey to Center
    18857, 83,  # Around World in 80 Days
    # War
    4217,  # War & Peace (partial already)
    # Science fiction precursors
    5230, 1250,  # Invisible Man, First Men in Moon
    6424,  # When the Sleeper Wakes
    # Mystery
    863,  # Mysterious Affair at Styles
    244,  # Study in Scarlet
    # Adventures
    6593, 1287,
    # Romance / social
    145, 4276, 3600,
    # American
    2488, 1257,  # Call of the Wild etc
    # Poetry collections (prose-adjacent)
    1322,  # Leaves of Grass
    10,    # The King James Bible (excellent archaic English!)
    8800,  # The Divine Comedy
]


def download_book(book_id: int) -> str | None:
    """Download a single book by Gutenberg ID, return cleaned text or None."""
    try:
        raw = get_text_by_id(book_id)
        text = strip_headers(raw).decode("utf-8", errors="replace")
        text = re.sub(r"\r\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        if len(text) < 1000:
            return None
        return text
    except Exception as e:
        # Silent skip — some IDs are duplicates or unavailable
        return None


def download_gutenberg(output_dir: str):
    """Download all curated Gutenberg books."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_ids = sorted(set(FANTASY_BOOK_IDS + CLASSIC_FICTION_IDS + BROADER_LIT_IDS))
    print(f"Downloading {len(all_ids)} Gutenberg books to {output_path}")

    downloaded = 0
    skipped = 0
    for book_id in tqdm(all_ids, desc="Gutenberg"):
        out_file = output_path / f"pg{book_id}.txt"
        if out_file.exists():
            downloaded += 1
            continue

        text = download_book(book_id)
        if text:
            out_file.write_text(text, encoding="utf-8")
            downloaded += 1
        else:
            skipped += 1

    print(f"Gutenberg: {downloaded}/{len(all_ids)} books downloaded ({skipped} skipped)")


def download_fineweb_edu(output_dir: str, target_gb: float = 2.0):
    """Download a subset of FineWeb-Edu (high-quality filtered web text)."""
    from datasets import load_dataset

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / "fineweb_edu.txt"

    if out_file.exists():
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"FineWeb-Edu: already downloaded ({size_mb:.0f} MB)")
        return

    print(f"Downloading FineWeb-Edu (target ~{target_gb:.1f} GB)...")
    target_bytes = int(target_gb * 1024 * 1024 * 1024)

    try:
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )

        total_bytes = 0
        with open(out_file, "w", encoding="utf-8") as f:
            pbar = tqdm(ds, desc="FineWeb-Edu", unit="doc")
            for row in pbar:
                text = row["text"].strip()
                if not text:
                    continue
                f.write(text + "\n\n<|endoftext|>\n\n")
                total_bytes += len(text.encode("utf-8"))
                if total_bytes % (50 * 1024 * 1024) < 1024:
                    pbar.set_postfix(mb=f"{total_bytes / 1024**2:.0f}")
                if total_bytes >= target_bytes:
                    break

        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"  FineWeb-Edu: {size_mb:.0f} MB saved")
    except Exception as e:
        print(f"  FineWeb-Edu failed: {e}")


def download_wikipedia(output_dir: str, target_gb: float = 0.7):
    """Download a chunk of English Wikipedia."""
    from datasets import load_dataset

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / "wikipedia.txt"

    if out_file.exists():
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"Wikipedia: already downloaded ({size_mb:.0f} MB)")
        return

    print(f"Downloading Wikipedia EN (target ~{target_gb:.1f} GB)...")
    target_bytes = int(target_gb * 1024 * 1024 * 1024)

    try:
        ds = load_dataset(
            "wikimedia/wikipedia",
            "20231101.en",
            split="train",
            streaming=True,
        )

        total_bytes = 0
        with open(out_file, "w", encoding="utf-8") as f:
            pbar = tqdm(ds, desc="Wikipedia", unit="article")
            for row in pbar:
                text = row["text"].strip()
                if len(text) < 200:
                    continue
                f.write(text + "\n\n<|endoftext|>\n\n")
                total_bytes += len(text.encode("utf-8"))
                if total_bytes >= target_bytes:
                    break

        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"  Wikipedia: {size_mb:.0f} MB saved")
    except Exception as e:
        print(f"  Wikipedia failed: {e}")


def download_subtitles(output_dir: str, target_mb: float = 500):
    """Download OpenSubtitles for dialogue training data."""
    from datasets import load_dataset

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    out_file = output_path / "subtitles.txt"

    if out_file.exists():
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"Subtitles: already downloaded ({size_mb:.0f} MB)")
        return

    print(f"Downloading OpenSubtitles (target ~{target_mb:.0f} MB)...")
    target_bytes = int(target_mb * 1024 * 1024)

    try:
        # Try a few known subtitle dataset sources in order
        candidates = [
            ("Helsinki-NLP/open_subtitles", {"lang1": "en", "lang2": "fr"}),
            ("open_subtitles", {"lang1": "en", "lang2": "fr"}),
        ]

        ds = None
        for name, kwargs in candidates:
            try:
                ds = load_dataset(name, split="train", streaming=True, **kwargs)
                print(f"  Using source: {name}")
                break
            except Exception as e:
                continue

        if ds is None:
            print("  OpenSubtitles unavailable on Hub, skipping")
            return

        total_bytes = 0
        lines_buffer = []
        with open(out_file, "w", encoding="utf-8") as f:
            pbar = tqdm(ds, desc="Subtitles", unit="line")
            for row in pbar:
                # Different schemas — extract English side
                text = None
                if "translation" in row and isinstance(row["translation"], dict):
                    text = row["translation"].get("en", "")
                elif "en" in row:
                    text = row["en"]

                if not text or len(text.strip()) < 3:
                    continue

                lines_buffer.append(text.strip())

                # Every 50 lines, flush as a "scene" block
                if len(lines_buffer) >= 50:
                    block = "\n".join(lines_buffer)
                    f.write(block + "\n\n<|endoftext|>\n\n")
                    total_bytes += len(block.encode("utf-8"))
                    lines_buffer = []

                if total_bytes >= target_bytes:
                    break

            # Flush remainder
            if lines_buffer:
                block = "\n".join(lines_buffer)
                f.write(block + "\n\n<|endoftext|>\n\n")

        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"  Subtitles: {size_mb:.0f} MB saved")
    except Exception as e:
        print(f"  Subtitles failed: {e}")


def download_all(output_dir: str):
    """Download from all sources for v2 training."""
    print("=" * 60)
    print("QuillPilot v2 — data download")
    print("=" * 60)

    download_gutenberg(output_dir)
    print()
    download_fineweb_edu(output_dir, target_gb=2.0)
    print()
    download_wikipedia(output_dir, target_gb=0.7)
    print()
    download_subtitles(output_dir, target_mb=500)
    print()

    # Custom books folder
    custom_dir = Path(output_dir) / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    n_custom = len(list(custom_dir.glob("*")))
    if n_custom:
        print(f"Custom books: {n_custom} file(s) found in {custom_dir}")
    else:
        print(f"Custom books: drop .txt / .epub files in {custom_dir} (optional)")


if __name__ == "__main__":
    download_all("data/raw")
