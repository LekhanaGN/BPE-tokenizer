def get_stats(tokens, counts=None):

    if counts is None:
        counts = {}

    for pair in zip(tokens, tokens[1:]):
        counts[pair] = counts.get(pair, 0) + 1

    return counts


def merge(tokens, pair, new_id):

    new_tokens = []
    i = 0

    while i < len(tokens):

        if (i < len(tokens) - 1
                and tokens[i] == pair[0]
                and tokens[i + 1] == pair[1]):

            new_tokens.append(new_id)
            i += 2

        else:
            new_tokens.append(tokens[i])
            i += 1

    return new_tokens