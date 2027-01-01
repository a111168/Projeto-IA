def rebuild(parents, node):
    """Path from the start to the node, following the parents back."""
    path = []
    while node is not None:
        path.append(node)
        node = parents[node]
    path.reverse()
    return path
