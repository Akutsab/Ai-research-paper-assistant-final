"""Pure text helpers (no heavy dependencies)."""
import re


def clean_research_text(text: str) -> str:
    """Fix PDF artefacts: special tokens, hyphenated line breaks, wrapped lines, repeated sentences.
    Paragraph breaks are kept so the splitter can still use them."""
    text = re.sub(r"\\?<\s*(?:EOS|PAD|UNK|BOS)\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"-\n(?=[a-z])", "", text)           # "learn-\ning" -> "learning"
    text = re.sub(r"(?<=\w)\n(?=[a-z])", " ", text)    # join mid-sentence wraps

    seen, out = set(), []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        kept = []
        for s in re.split(r"(?<=[.!?])\s+", para):
            if s and s not in seen:
                kept.append(s)
                seen.add(s)
        if kept:
            out.append(" ".join(kept))
    return "\n\n".join(out)


def extract_abstract(first_page_text: str, max_chars: int = 2000) -> str:
    """Best-effort abstract from a paper's first page; falls back to its first characters."""
    text = re.sub(r"\s+", " ", first_page_text)
    m = re.search(
        r"\babstract\b[\s:.\-\u2014\u2013]*(.+?)"
        r"(?=\b(?:1\.?\s+introduction|introduction|keywords?|index terms)\b|$)",
        text,
        re.IGNORECASE,
    )
    if m and len(m.group(1)) > 200:
        return m.group(1).strip()[:max_chars]
    return text[:max_chars]


def guess_title(first_page_text: str, meta_title: str, fallback: str) -> str:
    if meta_title and len(meta_title.strip()) > 5:
        return meta_title.strip()
    for line in first_page_text.splitlines()[:8]:
        line = line.strip()
        if len(line.split()) >= 3:
            return line
    return fallback


def tokenize(text: str):
    """Lower-cased word tokens, used for BM25."""
    return re.findall(r"\w+", text.lower())


def msg_text(msg) -> str:
    """Plain text of an LLM message (content can be a string or a list of parts)."""
    c = getattr(msg, "content", msg)
    if isinstance(c, str):
        return c
    parts = []
    for p in c:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") == "text":
            parts.append(p.get("text", ""))
    return "".join(parts)


def format_context(docs) -> str:
    """Numbered context block for the answer prompt, e.g. '[1] (paper, p.3)'."""
    context = ""
    for i, d in enumerate(docs, 1):
        context += f"[{i}] ({d.metadata['paper']}, p.{d.metadata['page']})\n"
        context += d.page_content + "\n\n"
    return context
