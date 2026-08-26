import os
import pickle
import re

import pymupdf
import chromadb

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DOC_PATH = os.path.join(
    BASE_DIR,
    "data",
    "documents",
    "constitution_of_india.pdf"
)

CHROMA_PATH = os.path.join(
    BASE_DIR,
    "chroma_db_structural"
)

CHUNKS_PATH = os.path.join(
    BASE_DIR,
    "chunks_structural.pkl"
)

COLLECTION_NAME = "documents_structural"


# ============================================================
# CHUNKING CONFIG
# ============================================================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


# ============================================================
# MODELS
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# ARTICLE DETECTION
# ============================================================

# Matches actual numbered starts such as:
#
# 1. (1) India...
# 5. At the commencement...
# 52. There shall be a President...
# 51A. ...
# 300A. ...
#
# It does NOT match:
#
# "article 5"
# "articles 2 and 3"
#
# because those don't start the line with the Article number.

ARTICLE_HEADING_PATTERN = re.compile(
    r"^\s*(\d+[A-Z]?)\.\s+"
)


# ============================================================
# ARTICLE NUMBER VALIDATION
# ============================================================

def is_possible_article_number(number):
    """
    Determine whether a numbered heading is likely
    to represent a constitutional Article.

    The Constitution contains Articles roughly within
    the range 1-395, including inserted Articles such as
    21A, 39A, 300A, etc.
    """

    match = re.fullmatch(
        r"(\d+)([A-Z]?)",
        number
    )

    if not match:
        return False

    numeric_part = int(
        match.group(1)
    )

    # Constitutional Article range.
    #
    # This prevents ordinary numbered content from
    # automatically becoming an Article.
    if numeric_part < 1 or numeric_part > 395:
        return False

    return True


# ============================================================
# DETECT ARTICLE
# ============================================================

def detect_article_from_line(line):

    match = ARTICLE_HEADING_PATTERN.match(
        line
    )

    if not match:
        return None

    number = match.group(1)

    if not is_possible_article_number(
        number
    ):
        return None

    return f"Article {number}"


# ============================================================
# SPLIT PAGE INTO LINES
# ============================================================

def process_page_lines(
    text,
    page_number,
    current_article,
    splitter,
    global_chunk_number,
    chunks
):
    """
    Process one page while preserving the Article
    currently active from previous pages.
    """

    lines = text.splitlines()

    current_text = []

    article = current_article

    # --------------------------------------------------------
    # Flush current accumulated text
    # --------------------------------------------------------

    def flush_text(
        accumulated_text,
        article_name
    ):

        nonlocal global_chunk_number

        text_block = "\n".join(
            accumulated_text
        ).strip()

        if not text_block:
            return

        parts = splitter.split_text(
            text_block
        )

        for local_chunk_number, part in enumerate(
            parts,
            start=1
        ):

            global_chunk_number += 1

            chunks.append({

                "chunk_id": (
                    f"chunk_"
                    f"{global_chunk_number:06d}"
                ),

                "text": part,

                "page_number": page_number,

                "document": DOC_PATH,

                "article": article_name

            })

    # --------------------------------------------------------
    # Process lines
    # --------------------------------------------------------

    for line in lines:

        detected_article = (
            detect_article_from_line(
                line
            )
        )

        # ----------------------------------------------------
        # New Article detected
        # ----------------------------------------------------

        if detected_article:

            # Save previous content first.
            flush_text(
                current_text,
                article
            )

            current_text = []

            # Start new Article.
            article = detected_article

            current_text.append(
                line
            )

        else:

            current_text.append(
                line
            )

    # --------------------------------------------------------
    # Flush remaining page content
    # --------------------------------------------------------

    flush_text(
        current_text,
        article
    )

    return (
        article,
        global_chunk_number
    )


# ============================================================
# LOAD + CHUNK DOCUMENT
# ============================================================

def load_and_chunk_document(
    file_path
):

    print("Loading document...")

    doc = pymupdf.open(
        file_path
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []

    global_chunk_number = 0

    current_article = None

    # --------------------------------------------------------
    # Process every page
    # --------------------------------------------------------

    for page_number, page in enumerate(
        doc,
        start=1
    ):

        text = page.get_text()

        if not text.strip():
            continue

        (
            current_article,
            global_chunk_number
        ) = process_page_lines(

            text=text,

            page_number=page_number,

            current_article=current_article,

            splitter=splitter,

            global_chunk_number=global_chunk_number,

            chunks=chunks
        )

    doc.close()

    return chunks


# ============================================================
# CREATE EMBEDDINGS
# ============================================================

def create_embeddings(
    chunks
):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    return embedding_model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True
    )


# ============================================================
# STORE IN CHROMA
# ============================================================

def store_in_chroma(
    chunks,
    embeddings
):

    print("Loading Chroma...")

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if len(ids) != len(set(ids)):

        duplicates = [
            chunk_id
            for chunk_id in set(ids)
            if ids.count(chunk_id) > 1
        ]

        raise ValueError(
            "Duplicate chunk IDs detected: "
            f"{duplicates}"
        )

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    collection.upsert(

        ids=ids,

        documents=[
            chunk["text"]
            for chunk in chunks
        ],

        embeddings=embeddings.tolist(),

        metadatas=[

            {
                "page_number": chunk[
                    "page_number"
                ],

                "document": chunk[
                    "document"
                ],

                "chunk_id": chunk[
                    "chunk_id"
                ],

                "article": (
                    chunk["article"]
                    or ""
                )

            }

            for chunk in chunks

        ]

    )

    return collection


# ============================================================
# SHOW SAMPLE CHUNKS
# ============================================================

def print_sample_chunks(
    chunks
):

    print(
        "\n================ SAMPLE CHUNKS "
        "================\n"
    )

    for chunk in chunks[:15]:

        print(
            f"ID: {chunk['chunk_id']}"
        )

        print(
            f"Page: {chunk['page_number']}"
        )

        print(
            f"Article: {chunk['article']}"
        )

        print(
            "Text:"
        )

        print(
            chunk["text"][:500]
        )

        print(
            "-" * 80
        )


# ============================================================
# SHOW ARTICLE 58
# ============================================================

def show_article_58(
    chunks
):

    print(
        "\n================ ARTICLE 58 "
        "CHECK ================\n"
    )

    found = False

    for chunk in chunks:

        if chunk["article"] == "Article 58":

            found = True

            print(
                f"ID: {chunk['chunk_id']}"
            )

            print(
                f"Page: {chunk['page_number']}"
            )

            print(
                f"Article: {chunk['article']}"
            )

            print(
                "Text:"
            )

            print(
                chunk["text"]
            )

            print(
                "-" * 80
            )

    if not found:

        print(
            "WARNING: Article 58 was not detected."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n================ STRUCTURAL "
        "INGESTION ================\n"
    )

    # --------------------------------------------------------
    # Load + chunk
    # --------------------------------------------------------

    chunks = load_and_chunk_document(
        DOC_PATH
    )

    print(
        f"Total structural chunks: "
        f"{len(chunks)}"
    )

    # --------------------------------------------------------
    # Validate IDs
    # --------------------------------------------------------

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    unique_ids = set(ids)

    print(
        f"Unique chunk IDs: "
        f"{len(unique_ids)}"
    )

    if len(ids) != len(unique_ids):

        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    print(
        "Chunk ID validation: PASSED"
    )

    # --------------------------------------------------------
    # Print samples
    # --------------------------------------------------------

    print_sample_chunks(
        chunks
    )

    # --------------------------------------------------------
    # Specifically inspect Article 58
    # --------------------------------------------------------

    show_article_58(
        chunks
    )

    # --------------------------------------------------------
    # Create embeddings
    # --------------------------------------------------------

    print(
        "\nCreating embeddings..."
    )

    embeddings = create_embeddings(
        chunks
    )

    print(
        f"Embedding dimensions: "
        f"{len(embeddings[0])}"
    )

    # --------------------------------------------------------
    # Store in Chroma
    # --------------------------------------------------------

    print(
        "\nStoring embeddings in Chroma..."
    )

    store_in_chroma(
        chunks,
        embeddings
    )

    # --------------------------------------------------------
    # Save chunks
    # --------------------------------------------------------

    print(
        "\nSaving chunks..."
    )

    with open(
        CHUNKS_PATH,
        "wb"
    ) as file:

        pickle.dump(
            chunks,
            file
        )

    print(
        f"Chunks saved to: "
        f"{CHUNKS_PATH}"
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print(
        "\n================ COMPLETE "
        "================\n"
    )

    print(
        "Structural document ingestion "
        "completed successfully."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()