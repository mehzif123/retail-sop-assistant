import re


def asks_for_courier_name(question):
    text = " ".join(question.casefold().split())

    # Examples: "Which courier company ...?", "What carrier handles ...?"
    asks_which_provider = re.search(
        r"\b(?:which|what)\s+(?:delivery\s+company|carrier|courier)"
        r"(?:\s+(?:company|service|provider))?\b",
        text,
    )

    # Examples: "What is the name of the courier company?",
    #           "Can you tell me the courier's name?"
    mentions_provider = re.search(r"\b(?:courier|carrier|delivery company)\b", text)
    asks_for_name = re.search(r"\bname\b", text)

    return bool(asks_which_provider or (mentions_provider and asks_for_name))


def quote_identifies_courier(quote, section_text):
    normalized_quote = " ".join(quote.split()).casefold()

    for line in section_text.splitlines():
        label, separator, value = line.strip().partition(":")
        if separator and label.strip().casefold() == "courier company":
            company = " ".join(value.split())
            if company:
                declaration = f"courier company: {company}".casefold()
                if declaration in normalized_quote:
                    return True

    return False