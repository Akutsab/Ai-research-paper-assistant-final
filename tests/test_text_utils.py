from app.utils.text import clean_research_text, extract_abstract, guess_title, tokenize, msg_text


def test_clean_rejoins_hyphenated_words_and_drops_special_tokens():
    out = clean_research_text("We study learn-\ning methods <EOS> for vision.\n\nSecond paragraph here.")
    assert "learning methods" in out and "EOS" not in out
    assert "\n\n" in out  # paragraph break preserved


def test_clean_removes_repeated_sentences():
    out = clean_research_text("Same sentence. Same sentence. Different one.")
    assert out.count("Same sentence.") == 1


def test_extract_abstract():
    page = "Title of Paper\nAbstract\n" + "We propose a new method. " * 20 + "\n1 Introduction\nBody text."
    abstract = extract_abstract(page)
    assert abstract.startswith("We propose") and "Introduction" not in abstract


def test_extract_abstract_fallback():
    assert extract_abstract("short page without keyword") == "short page without keyword"


def test_guess_title_prefers_metadata_then_first_long_line():
    assert guess_title("x", "A Real Title From Metadata", "f") == "A Real Title From Metadata"
    assert guess_title("1\nAttention Is All You Need\nfoo", "", "f") == "Attention Is All You Need"
    assert guess_title("a\nb", "", "fallback") == "fallback"


def test_tokenize_and_msg_text():
    assert tokenize("Hello, World-2!") == ["hello", "world", "2"]

    class M:
        content = [{"type": "text", "text": "ab"}, {"type": "other"}, "cd"]

    assert msg_text(M()) == "abcd"
