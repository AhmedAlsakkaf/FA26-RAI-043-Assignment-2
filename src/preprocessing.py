"""
Text preprocessing that follows Section "Basic text processing operations" of
Khan et al. (2025), Scientific Reports 15:7538.

Pipeline (in order):
    1. Twitter clean-up  : HTML entities, @mentions, URLs, '#' sign
    2. Emoji handling    : depends on the variant
         Variant I   -> remove emojis and emoticons (treated as noise)
         Variant II  -> replace with in-built CLDR tag words (emoji.demojize)
         Variant III -> replace with sentiment words from our EMOJIXT-R dictionary
    3. Lower-casing, removal of digits, punctuation and special symbols
    4. Tokenisation (NLTK)
    5. Stop-word removal (NLTK list, negation words kept)
    6. Lemmatisation (WordNet) followed by stemming (Porter)

Steps 1-2 produce the text fed to BERT (BERT needs natural sentences, so it
gets the emoji-handled text without stemming / stop-word removal).
Steps 1-6 produce the text fed to the TF-IDF / Word2Vec + ML classifiers.
"""
import html
import re

import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from emoji_dictionary import EMOJIXT, EMOTICON_SENTIMENT, EMOTICON_TAGS

for _res, _path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"),
                    ("omw-1.4", "corpora/omw-1.4"), ("punkt", "tokenizers/punkt"),
                    ("punkt_tab", "tokenizers/punkt_tab")]:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_res, quiet=True)

VARIANTS = ("I", "II", "III")

# ---------------------------------------------------------------- regexes
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
# Emoticons: must be surrounded by whitespace / string edge so that URLs or
# times such as "10:30" are not mistaken for faces.
_EMOTICONS = sorted(EMOTICON_TAGS, key=len, reverse=True)
EMOTICON_RE = re.compile(
    r"(?:(?<=\s)|^)(" + "|".join(re.escape(e) for e in _EMOTICONS) + r")+(?=\s|$|[.,!?])"
)
# One "face" repeated (":)))" or ":(((") is normalised to the base face first
REPEAT_FACE_RE = re.compile(r"([:;=])(-?)([\)\(DPp/|])\3+")
VARIATION_RE = re.compile("[️︎‍]")    # emoji variation selectors / joiners
NON_ALPHA_RE = re.compile(r"[^a-z_\s]")              # keep letters, '_' (tag words) and spaces
MULTISPACE_RE = re.compile(r"\s+")

# Negations carry sentiment ("not good"), so we keep them out of the stop list
NEGATIONS = {"no", "not", "nor", "don't", "didn't", "doesn't", "isn't", "wasn't",
             "aren't", "weren't", "won't", "wouldn't", "couldn't", "shouldn't",
             "can't", "cannot", "haven't", "hasn't", "hadn't", "never"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS

_lemmatizer = WordNetLemmatizer()
_stemmer = PorterStemmer()


# ------------------------------------------------------------------ helpers
def has_emoji_or_emoticon(text: str) -> bool:
    return bool(emoji.emoji_list(text)) or bool(EMOTICON_RE.search(text))


def twitter_cleanup(text: str) -> str:
    text = html.unescape(text)          # &amp; -> &, &gt; -> >
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)    # @united etc. (airline handles leak the label-free airline name)
    text = text.replace("#", " ")       # keep hashtag word, drop the sign
    text = REPEAT_FACE_RE.sub(r"\1\2\3", text)
    return text


def _replace_emoticons(text: str, mapping: dict) -> str:
    return EMOTICON_RE.sub(lambda m: f" {mapping.get(m.group(1), '')} ", text)


def handle_emojis(text: str, variant: str) -> str:
    """Step 2 - the only step that differs between the three variants."""
    text = VARIATION_RE.sub("", text)
    if variant == "I":            # remove emojis + emoticons
        text = emoji.replace_emoji(text, replace=" ")
        text = _replace_emoticons(text, {})
    elif variant == "II":         # in-built dictionary: CLDR tag words
        text = emoji.demojize(text, delimiters=(" ", " "))
        text = _replace_emoticons(text, EMOTICON_TAGS)
    elif variant == "III":        # customised dictionary: sentiment words
        def _swap(ch, data):
            return " " + EMOJIXT.get(ch, data["en"].strip(":").replace("_", " ")) + " "
        text = emoji.replace_emoji(text, replace=_swap)
        text = _replace_emoticons(text, EMOTICON_SENTIMENT)
    else:
        raise ValueError(variant)
    # demojize can create tags like "flag_United_States" -> lower-case later
    return MULTISPACE_RE.sub(" ", text).strip()


def text_for_bert(text: str, variant: str) -> str:
    """Steps 1-2 only (natural text, emojis handled)."""
    return handle_emojis(twitter_cleanup(text), variant)


def text_for_ml(text: str, variant: str) -> str:
    """Steps 1-6 (full classical NLP preprocessing)."""
    text = text_for_bert(text, variant).lower()
    text = text.replace("’", "'")
    tokens = nltk.word_tokenize(text)                    # 4. tokenisation
    out = []
    for tok in tokens:
        if tok in STOP_WORDS:                            # 5. stop words
            continue
        if tok in NEGATIONS or tok in {"n't"}:
            out.append("not")
            continue
        tok = NON_ALPHA_RE.sub("", tok).strip("_")       # 3. digits / punctuation / symbols
        if len(tok) < 2 or tok in STOP_WORDS:
            continue
        if "_" in tok:                                   # emoji tag word: keep intact
            out.append(tok)
            continue
        tok = _lemmatizer.lemmatize(tok)                 # 6a. lemmatisation
        tok = _stemmer.stem(tok)                         # 6b. stemming
        out.append(tok)
    return " ".join(out)


if __name__ == "__main__":
    s = "I ❤️ flying @VirginAmerica. ☺️👍 :) http://t.co/x"
    for v in VARIANTS:
        print(v, "| BERT:", text_for_bert(s, v), "| ML:", text_for_ml(s, v))
