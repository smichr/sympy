"""Structural symbol-target experiments; NOT a general subs scheduler."""
from collections import defaultdict

def pull(root, rules, symbols=False, reverse=False):
    seen, parents = {}, defaultdict(list)
    def visit(node):
        k = id(node)
        if k not in seen:
            hit = (not symbols or node.is_Symbol) and node in rules
            for a in node.args:
                if visit(a):
                    hit = True
                    if reverse:
                        parents[id(a)].append(k)
            seen[k] = hit
        return seen[k]
    visit(root)
    return seen, parents

def push(root, rules):
    parents = defaultdict(list)
    seen, hits = set(), set()
    stack = [root]
    while stack:
        node = stack.pop()
        k = id(node)
        if k in seen:
            continue
        seen.add(k)
        if node in rules:
            hits.add(k)
        for a in node.args:
            parents[id(a)].append(k)
            stack.append(a)
    affected = hits.copy()
    stack = list(hits)
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p not in affected:
                affected.add(p)
                stack.append(p)
    return seen, affected, parents

def symbol_replace(root, rules):
    """Structural control only: no binding or specialized subs semantics."""
    memo = {}
    def visit(node):
        k = id(node)
        if k in memo:
            return memo[k]
        if node.is_Symbol:
            result = rules.get(node, node)
        else:
            result = node
            args = None
            for i, a in enumerate(node.args):
                b = visit(a)
                if b is not a:
                    if args is None:
                        args = list(node.args)
                    args[i] = b
            if args is not None:
                result = node.func(*args)
        memo[k] = result
        return result
    return visit(root)
