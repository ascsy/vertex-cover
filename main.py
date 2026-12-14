import glob
import sys


def max_matching(adj, left, right_set):
    match_r = {}

    def augment(u, seen):
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or augment(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    size = 0
    for u in left:
        if augment(u, set()):
            size += 1
    return size


def bipartite_cover(adj_lists, verts):
    color = {}
    for s in verts:
        if s in color:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            u = stack.pop()
            for v in adj_lists[u]:
                if v not in color:
                    color[v] = color[u] ^ 1
                    stack.append(v)
                elif color[v] == color[u]:
                    return -1
    left = [v for v in verts if color[v] == 0]
    return max_matching(adj_lists, left, None)


def max_clique(comp_adj, n):
    # Tomita MCQ: maximum clique in graph given by complement adjacency masks.
    best = [0]

    def color_sort(P):
        colors = []
        order = []
        uncolored = P[:]
        color = 0
        while uncolored:
            color += 1
            avail = uncolored[:]
            while avail:
                v = avail.pop()
                order.append(v)
                colors.append(color)
                uncolored.remove(v)
                avail = [x for x in avail if not (comp_adj[v] >> x) & 1]
        return order, colors

    def expand(depth, P):
        order, colors = color_sort(P)
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = order[i]
            new_p = [x for x in order[:i] if (comp_adj[v] >> x) & 1]
            if new_p:
                expand(depth + 1, new_p)
            elif depth + 1 > best[0]:
                best[0] = depth + 1

    # greedy initial clique for a lower bound
    cand = list(range(n))
    cand.sort(key=lambda v: -comp_adj[v].bit_count())
    clique = 0
    pool = cand
    while pool:
        v = pool[0]
        clique += 1
        pool = [x for x in pool[1:] if (comp_adj[v] >> x) & 1]
    best[0] = clique
    expand(0, list(range(n)))
    return best[0]


def branch_cover(adj, verts_mask, n):
    # Exact minimum vertex cover by branch and reduce on bitmasks.
    # adj: list of neighbour masks (component-local indices).
    # Upper bound: greedy by degree.
    def greedy(mask):
        cnt = 0
        m = mask
        while True:
            # find an edge
            mm = m
            found = False
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                if adj[v] & m:
                    found = True
                    break
                mm ^= lsb
            if not found:
                return cnt
            # take max-degree vertex in m
            best_v = -1
            best_d = -1
            mm = m
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                d = (adj[v] & m).bit_count()
                if d > best_d:
                    best_d = d
                    best_v = v
                mm ^= lsb
            cnt += 1
            m &= ~(1 << best_v)

    best = [greedy(verts_mask)]

    def matching_lb(mask):
        used = 0
        cnt = 0
        mm = mask
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm ^= lsb
            if used & lsb:
                continue
            nb = adj[v] & mask & ~used
            if nb:
                u = (nb & -nb).bit_length() - 1
                used |= (1 << v) | (1 << u)
                cnt += 1
        return cnt

    sys.setrecursionlimit(10000)

    def solve(mask, taken):
        # reductions: drop isolated, leaf -> take its neighbour
        while True:
            if taken >= best[0]:
                return
            # scan degrees
            leaf_nb = -1
            has_edge = False
            mm = mask
            iso = 0
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                mm ^= lsb
                d_mask = adj[v] & mask
                if not d_mask:
                    iso |= lsb
                elif d_mask & (d_mask - 1) == 0:
                    leaf_nb = (d_mask & -d_mask).bit_length() - 1
                    has_edge = True
                    break
                else:
                    has_edge = True
            if iso:
                mask &= ~iso
                continue
            if not has_edge:
                if taken < best[0]:
                    best[0] = taken
                return
            if leaf_nb >= 0:
                taken += 1
                mask &= ~(1 << leaf_nb)
                continue
            break
        if taken + matching_lb(mask) >= best[0]:
            return
        # branch on max-degree vertex
        best_v = -1
        best_d = -1
        mm = mask
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            mm ^= lsb
            d = (adj[v] & mask).bit_count()
            if d > best_d:
                best_d = d
                best_v = v
        v = best_v
        # take v
        solve(mask & ~(1 << v), taken + 1)
        # take all neighbours of v instead
        nb = adj[v] & mask
        solve(mask & ~nb & ~(1 << v), taken + best_d)

    solve(verts_mask, 0)
    return best[0]


def component_cover(adj_masks, verts):
    # verts: list of original indices; build local masks
    n = len(verts)
    if n == 1:
        return 0
    index = {v: i for i, v in enumerate(verts)}
    local = [0] * n
    adj_lists = [[] for _ in range(n)]
    edges = 0
    for i, v in enumerate(verts):
        m = adj_masks[v]
        lm = 0
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            j = index.get(u)
            if j is not None:
                lm |= 1 << j
                adj_lists[i].append(j)
        local[i] = lm
        edges += lm.bit_count()
    edges //= 2
    if edges == 0:
        return 0
    bip = bipartite_cover(adj_lists, list(range(n)))
    if bip >= 0:
        return bip
    avg_deg = 2.0 * edges / n
    if avg_deg >= 6.0:
        full = (1 << n) - 1
        comp = [full & ~local[i] & ~(1 << i) for i in range(n)]
        return n - max_clique(comp, n)
    return branch_cover(local, (1 << n) - 1, n)


def solve_graph(n, adj_masks):
    seen = [False] * n
    total = 0
    for s in range(n):
        if seen[s]:
            continue
        if adj_masks[s] == 0:
            seen[s] = True
            continue
        comp = []
        stack = [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            m = adj_masks[u]
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        total += component_cover(adj_masks, comp)
    return total


def main():
    files = glob.glob("/input/*.in")
    if files:
        path = files[0]
        with open(path, "rb") as fh:
            data = fh.read()
    else:
        path = None
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    it = iter(nums)
    t = next(it)
    out = []
    pos = 1
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    text = "\n".join(out) + "\n"
    if path:
        out_path = "/output/" + path[7:-2] + "out"
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
