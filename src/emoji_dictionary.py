"""
Emoji / emoticon dictionaries used by Variant II and Variant III.

Variant II  -> "in-built" dictionary: every emoji is replaced by its official
               CLDR short-name tag word (e.g. ❤️ -> red_heart, 👍 -> thumbs_up).
               We use the `emoji` Python package (emoji.demojize), which is the
               same CLDR name list the paper's Kaggle "emoji dictionary" is built on.

Variant III -> "customised" dictionary (our re-creation of the paper's EMOJIXT).
               The authors' EMOJIXT is copyrighted and not published, so we built
               an equivalent: ~250 emojis, each mapped to one or more *sentiment
               words* (e.g. ❤️ -> love, 😊 -> happiness, 👍 -> like, 👏 -> great),
               following the examples given in Fig. 1 of the paper.

Emoticons (text faces such as :) :( ;) <3) are handled by both variants too.
"""

# --------------------------------------------------------------------------
# EMOJIXT-R : customised emoji -> sentiment-word dictionary (Variant III)
# Grouped by feeling so that it is easy to read and to defend in the viva.
# --------------------------------------------------------------------------
_GROUPS = {
    # ---------------- positive: joy / happiness ----------------
    "happiness": "😊☺😀😃😄😁🙂😺😸🤗",
    "laughter funny": "😂🤣😆😹😅",
    "playful happy": "😜😝😛🤪😋",
    "wink happy": "😉",
    "cool great": "😎🆒",
    "love": "❤♥💙💜💚💛🧡🤍🖤💗💓💞💕💖💝💘💌😍😻🥰😘😗😙😚💏💑",
    "excited celebration": "🎉🎊🥳🎈🎆🎇✨🎁🎀",
    "great": "👏🙌💯⭐🌟🏆🥇🎖🏅",
    "like good": "👍👌✔✅☑🆗🤙",
    "peace good": "✌☮🕊",
    "thanks grateful": "🙏",
    "strong good": "💪👊✊🤜🤛",
    "beautiful": "🌸🌺🌹🌷🌻🌼💐🌈🦋💎👸👑💅👠👗",
    "sunny happy": "☀🌞🌤⛅🌴🏖🏝🌊",
    "relaxed calm": "😌😇😴💤🛌",
    "hope": "🤞🍀",
    "delicious good": "🍷🍸🍹🍺🍻🥂🍾☕🍕🍔🍟🍩🍪🍰🎂🍫🍦🍅🍎🍓🍒🍌",
    "fun": "🎵🎶🎤🎧🎮🎲🎯🎸💃🕺🙈🙉🙊",
    "hello friendly": "👋🤝🤗",
    "kiss love": "💋",
    "smart good": "🤓🧐",

    # ---------------- negative: sadness ----------------
    "sad": "😢😞😔😟🙁☹😿😓😥😪",
    "very sad crying": "😭",
    "heartbroken sad": "💔",
    "disappointed": "😕😒😩😫😖😣🫤",
    "tired annoyed": "😑😐😶🥱",
    "awkward uncomfortable": "😬",

    # ---------------- negative: anger / disgust ----------------
    "angry": "😡😠🤬😤👿💢👺🖕",
    "evil bad": "😈👹☠💀",
    "disgust bad": "🤢🤮💩🤧😷🤒🤕",
    "bad dislike": "👎🚫⛔❌✖❎🆖",
    "help emergency": "🆘🚨⚠❗❕‼⁉",

    # ---------------- negative: fear / shock ----------------
    "shocked surprise": "😱😲😮😯😳😵🤯😦😧😨😰🙀",
    "confused": "🤔❓❔🤷",
    "lie bad": "🤥",
    "facepalm frustrated": "🤦🙅🙆🙎🙍",
    "cold bad": "❄⛄☃🌨🌧⛈🌩🌪☔",
    "late time": "⌚⏰⏳⌛🕐🕑🕒",
    "eyes watching": "👀",
    "sick bad": "🤒",

    # ---------------- neutral-ish objects (kept as plain words) ----------------
    "flight": "✈🛫🛬🛩",
    "seat": "💺",
    "phone": "📱📲☎📞",
    "travel": "🧳🌍🌎🌏🗺🚶🏃🚕🚗🚌🚆🚇",
    "door": "🚪",
    "information": "ℹ💁",
    "direction": "➡⬅⬆⬇↔↕⤴⤵👉👈👆👇",
    "animal": "🐴🐩🐶🐱🐳🐬🐧🐻🐼🐨",
    "circle": "🔵🔴⚪⚫",
    "flag": "🇺🇸🇬🇧🇨🇦🇲🇽🇩🇪🇫🇷🇮🇹🇪🇸",
}

EMOJIXT = {}
for words, chars in _GROUPS.items():
    for ch in chars:
        EMOJIXT.setdefault(ch, words)

# --------------------------------------------------------------------------
# Emoticons (text faces). Two maps: tag words (Variant II) and sentiment
# words (Variant III).  Longer patterns first so ":-)" wins over ":)".
# --------------------------------------------------------------------------
EMOTICON_TAGS = {           # Variant II: descriptive tag words (like CLDR names)
    ":')": "tears_of_joy_face", ":'(": "crying_face",
    ":-)": "smiling_face", ":)": "smiling_face", "=)": "smiling_face", "(:": "smiling_face",
    ":-D": "grinning_face", ":D": "grinning_face", "xD": "laughing_face", "XD": "laughing_face",
    ";-)": "winking_face", ";)": "winking_face",
    ":-(": "frowning_face", ":(": "frowning_face", "=(": "frowning_face", ";(": "frowning_face",
    ":-/": "confused_face", ":/": "confused_face", "=/": "confused_face", ":\\": "confused_face",
    ":-P": "tongue_face", ":P": "tongue_face", ":p": "tongue_face", ";p": "tongue_face", ";P": "tongue_face",
    ":-|": "neutral_face", ":|": "neutral_face",
    ":-O": "surprised_face", ":O": "surprised_face", ":o": "surprised_face",
    ":3": "cat_face", "<3": "red_heart", "</3": "broken_heart",
    "^_^": "happy_face", "^^": "happy_face",
}
EMOTICON_SENTIMENT = {      # Variant III: sentiment words (EMOJIXT style)
    ":')": "happiness", ":'(": "sad crying",
    ":-)": "happiness", ":)": "happiness", "=)": "happiness", "(:": "happiness",
    ":-D": "laughter happiness", ":D": "laughter happiness", "xD": "laughter funny", "XD": "laughter funny",
    ";-)": "wink happy", ";)": "wink happy",
    ":-(": "sad", ":(": "sad", "=(": "sad", ";(": "sad",
    ":-/": "disappointed", ":/": "disappointed", "=/": "disappointed", ":\\": "disappointed",
    ":-P": "playful happy", ":P": "playful happy", ":p": "playful happy", ";p": "playful happy", ";P": "playful happy",
    ":-|": "tired annoyed", ":|": "tired annoyed",
    ":-O": "shocked surprise", ":O": "shocked surprise", ":o": "shocked surprise",
    ":3": "happiness", "<3": "love", "</3": "heartbroken sad",
    "^_^": "happiness", "^^": "happiness",
}

if __name__ == "__main__":
    print(f"EMOJIXT-R contains {len(EMOJIXT)} emojis and {len(EMOTICON_SENTIMENT)} emoticons")
