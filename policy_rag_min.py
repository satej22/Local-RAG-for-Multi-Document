import os, argparse, re, shutil, subprocess, sys
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---- Minimal deps ----
# pip install llama-cpp-python scikit-learn pypdf
# For optional OCR: pip install pytesseract pillow
# And install Tesseract for Windows if using --ocr:
#  https://github.com/UB-Mannheim/tesseract/wiki

# PDF text (native) -> pypdf
from pypdf import PdfReader

# ---- Defaults (can be overridden by CLI) ----
DEFAULT_PDF = "policy.pdf"
DEFAULT_MODEL = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
TOP_K = 5
N_CTX = 4096
N_GPU_LAYERS = 0  # keep 0 for CPU-only; increase only if you built GPU llama.cpp

_llm = None
_vectorizer = None
_corpus_chunks: List[str] = []
_sources: List[Tuple[str, int]] = []


def _get_llm(model_path: str):
    global _llm
    if _llm is not None:
        return _llm
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing GGUF at {model_path}")
    from llama_cpp import Llama
    _llm = Llama(
        model_path=model_path,
        n_ctx=N_CTX,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=N_GPU_LAYERS,
        verbose=False,
    )
    return _llm


def _is_pdf_file(path: str) -> Tuple[bool, str]:
    """Check first bytes for %PDF magic header."""
    try:
        with open(path, "rb") as f:
            head = f.read(5)
        return (head.startswith(b"%PDF-"), head.decode(errors="replace"))
    except Exception as e:
        return (False, f"read_error:{e}")


def _pdf_text_native(path: str) -> str:
    try:
        pdf = PdfReader(path)
        out = []
        for p in pdf.pages:
            out.append(p.extract_text() or "")
        return "\n".join(out).strip()
    except Exception:
        return ""


def _pdf_text_ocr(path: str) -> str:
    """Very small OCR helper (per-page rasterization via pdftoppm if available; else Pillow fallback)."""
    try:
        import pytesseract
        from PIL import Image
    except Exception:
        return ""

    # If poppler is installed, pdftoppm is best. Otherwise user should rely on another route.
    poppler = shutil.which("pdftoppm")
    texts = []

    if poppler:
        # Render all pages to PNGs in temp dir
        import tempfile, glob
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "page")
            # -r 300 for decent OCR
            subprocess.run([poppler, "-r", "300", path, base], check=False, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            for png in sorted(glob.glob(base + "-*.ppm")):
                try:
                    im = Image.open(png)
                    texts.append(pytesseract.image_to_string(im))
                except Exception:
                    pass
    else:
        # Try single-image fallback (works only if 1-page & some readers can rasterize)
        try:
            from PIL import Image
            im = Image.open(path)  # often won't work for PDFs; included as a last-resort
            texts.append(pytesseract.image_to_string(im))
        except Exception:
            pass

    return "\n".join(t.strip() for t in texts if t).strip()


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _paragraph_chunks(text: str, min_chars=300, max_chars=1000) -> List[str]:
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks = []
    buf = ""
    for p in paras:
        if not buf:
            buf = p
        elif len(buf) + 1 + len(p) <= max_chars:
            buf = buf + " " + p
        else:
            if len(buf) >= min_chars:
                chunks.append(_clean(buf))
                buf = p
            else:
                # force a chunk if still too small
                chunks.append(_clean(buf))
                buf = p
        if len(buf) >= min_chars:
            chunks.append(_clean(buf))
            buf = ""
    if buf:
        chunks.append(_clean(buf))
    if not chunks and text.strip():
        chunks = [_clean(text)]
    return chunks


def build_index(pdf_path: str, use_ocr: bool):
    global _vectorizer, _corpus_chunks, _sources

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")

    ok, head = _is_pdf_file(pdf_path)
    if not ok:
        raise RuntimeError(
            f"'{pdf_path}' is not a valid PDF (first bytes: {repr(head)[:40]}). "
            "Did you accidentally save code as .pdf or corrupt the file?"
        )

    txt = _pdf_text_native(pdf_path)
    if not txt and use_ocr:
        txt = _pdf_text_ocr(pdf_path)

    if not txt:
        raise RuntimeError(
            "No extractable text found. If this is a scanned PDF, re-run with --ocr (and install Tesseract)."
        )

    _corpus_chunks = _paragraph_chunks(txt)
    _sources = [(os.path.basename(pdf_path), i) for i in range(len(_corpus_chunks))]
    _vectorizer = TfidfVectorizer(stop_words="english").fit(_corpus_chunks)


def retrieve(query: str, k: int = TOP_K) -> List[Tuple[str, Tuple[str, int], float]]:
    X = _vectorizer.transform(_corpus_chunks)
    q = _vectorizer.transform([query])
    sims = linear_kernel(q, X).ravel()
    top_idx = sims.argsort()[::-1][:k]
    return [(_corpus_chunks[i], _sources[i], float(sims[i])) for i in top_idx if sims[i] > 0]


def ask_llm(question: str, context: str, model_path: str) -> str:
    prompt = f"""You are a precise RAG assistant. Use ONLY the context to answer.

Context:
{context}

Question: {question}

If the answer isn't in the context, say "I couldn't find that in the provided document."
Be concise and include exact facts when present."""
    llm = _get_llm(model_path)
    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "Answer strictly from the provided context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    try:
        return out["choices"][0]["message"]["content"].strip()
    except Exception:
        return "I couldn't produce a response."


def main():
    ap = argparse.ArgumentParser(description="Ultra-minimal local RAG on a PDF")
    ap.add_argument("question", type=str, nargs="+", help="Question to ask")
    ap.add_argument("--pdf", type=str, default=DEFAULT_PDF, help="Path to the PDF (default: policy.pdf)")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to GGUF model (default: model.gguf)")
    ap.add_argument("--ocr", action="store_true", help="Enable OCR fallback for scanned PDFs (requires Tesseract)")
    args = ap.parse_args()

    question = " ".join(args.question).strip()

    try:
        build_index(args.pdf, args.ocr)
    except Exception as e:
        print(f"[Indexing error] {e}")
        sys.exit(2)

    hits = retrieve(question, TOP_K)
    if not hits:
        print("No relevant passages found in the document.")
        sys.exit(0)

    ctx_parts, used = [], 0
    for text, (fname, cid), _ in hits:
        part = f"[{fname}#{cid}] {text}"
        ctx_parts.append(part)
        used += len(part)
        if used > 12000:
            break
    context = "\n\n".join(ctx_parts)

    answer = ask_llm(question, context, args.model)
    sources = ", ".join([f"{fn}#{cid}" for _, (fn, cid), _ in hits])
    print("\n--- ANSWER ---\n" + answer)
    print("\n--- SOURCES ---\n" + sources)


main()
