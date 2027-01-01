"""ASC-9: factor repeated expression trees into a bounded dictionary."""
from collections import Counter


def freeze(x):
    return tuple(map(freeze, x)) if isinstance(x, (tuple, list)) else x


def nodes(x):
    if isinstance(x, tuple):
        if x[0] != "modpoly":
            yield from nodes(x[1])
            yield from nodes(x[2])
        yield x


def size(x):
    return sum(map(size, x)) if isinstance(x, tuple) else 1


def encode(tasks, selected):
    names = {x: "@"+str(i) for i, x in enumerate(selected)}

    def rewrite(x, root=False):
        if not root and x in names:
            return names[x]
        if isinstance(x, tuple) and x[0] != "modpoly":
            return (x[0], rewrite(x[1]), rewrite(x[2]))
        return x

    return dict(defs={names[x]: rewrite(x, True) for x in selected},
                tasks={k: rewrite(v) for k, v in tasks.items()})


def cost(book):
    return len(book["defs"]) + sum(size(freeze(x)) for group in book.values()
                                   for x in group.values())


def unpack(book):
    """Resolve only backwards references. Missing and cyclic entries fail closed."""
    library = {}

    def resolve(x):
        if isinstance(x, str) and x.startswith("@"):
            if x not in library:
                raise ValueError("invalid macro reference")
            return library[x]
        if isinstance(x, (tuple, list)):
            return tuple(map(resolve, x))
        return x

    for name, body in book["defs"].items():
        library[name] = resolve(body)
    return library, {k: resolve(v) for k, v in book["tasks"].items()}


def compress(programs, capacity):
    if capacity < 0:
        raise ValueError("negative capacity")
    tasks = {k: freeze(v) for k, v in programs.items()}
    support = Counter(x for expr in tasks.values() for x in set(nodes(expr)))
    selected = sorted((x for x in support if support[x] >= 2), key=lambda x: (size(x), repr(x)))
    history = []
    while selected:
        current = cost(encode(tasks, selected))
        delta, i = min((cost(encode(tasks, selected[:i]+selected[i+1:]))-current, i)
                       for i in range(len(selected)))
        if len(selected) <= capacity and delta >= 0:
            break
        removed = selected.pop(i)
        history.append(dict(expr=removed, support=support[removed], marginal_tokens=delta))
    return encode(tasks, selected), history
