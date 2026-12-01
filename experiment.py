def text_to_bytes(text):
    # Convert text into a list of UTF-8 byte values
    unicode=([ord(c) for c in text])
    unitobyte=(text.encode("utf-8"))
    return (list(unitobyte))
    pass


def bytes_to_text(tokens):
    # Convert byte values back into the original text
    bytess=bytes(tokens)
    return bytess.decode("utf-8")
    pass

text = "Hello world 😊"

tokens = text_to_bytes(text)
print(tokens)

decoded = bytes_to_text(tokens)
print(decoded)

print(text == decoded)