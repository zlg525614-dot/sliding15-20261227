"""Exact 15-puzzle solver: IDA* guided by additive pattern databases.

Three disjoint partitions of the 15 tiles are used and the heuristic is the
maximum of the three partition sums:

1. blank-less 6-6-3: (1,5,2,6,3,7) / its horizontal mirror / (4,8,12).
   A table entry is the fewest slides of the group's own tiles that brings
   them home, ignoring where the blank is (a relaxation, hence admissible).
2. blank-aware 5-5-5, vertical mirror pair plus (10,11,13,14,15).
3. blank-aware 5-5-5, horizontal mirror pair plus (4,7,8,11,12).
   Blank-aware entries count only slides of the group's tiles; blank moves
   through other tiles cost 0 (classic disjoint pattern database).

Mirror groups reuse the same table: positions are reflected (xor 3 for a
left-right mirror, xor 12 for top-bottom) before ranking.  Tables are kept
in pdb_data.py as delta+LZMA compressed base64 text and are built offline
by gen_pdb.py.  Abstract-state contributions are memoised in dicts keyed by
the packed nibble code, and IDA* keeps a transposition table per bound.
"""

import base64
import lzma
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdb_data import PDB_B64

NEIGH = []
for _i in range(16):
    _r, _c = divmod(_i, 4)
    _ns = []
    if _r > 0:
        _ns.append(_i - 4)
    if _r < 3:
        _ns.append(_i + 4)
    if _c > 0:
        _ns.append(_i - 1)
    if _c < 3:
        _ns.append(_i + 1)
    NEIGH.append(tuple(_ns))


def rank3(p):
    return (p[0] * 15 + (p[1] - (p[0] < p[1]))) * 14 + (
        p[2] - (p[0] < p[2]) - (p[1] < p[2]))


def rank6(p):
    r = p[0]
    r = r * 15 + (p[1] - (p[0] < p[1]))
    r = r * 14 + (p[2] - (p[0] < p[2]) - (p[1] < p[2]))
    r = r * 13 + (p[3] - (p[0] < p[3]) - (p[1] < p[3]) - (p[2] < p[3]))
    r = r * 12 + (p[4] - (p[0] < p[4]) - (p[1] < p[4]) - (p[2] < p[4])
                  - (p[3] < p[4]))
    return r * 11 + (p[5] - (p[0] < p[5]) - (p[1] < p[5]) - (p[2] < p[5])
                     - (p[3] < p[5]) - (p[4] < p[5]))


_TABLES = [lzma.decompress(base64.b64decode("".join(parts)))
           for parts in PDB_B64]
T6, T3, TB5A, TB5C, TB5A2, TB5C2 = _TABLES

# Each group: (tiles in table order, table, mirror xor, rank fn, blank-aware)
PARTS = [
    [((1, 5, 2, 6, 3, 7), T6, 0, rank6, 0),
     ((13, 9, 14, 10, 15, 11), T6, 12, rank6, 0),
     ((4, 8, 12), T3, 0, rank3, 0)],
    [((1, 2, 5, 6, 9), TB5A, 0, rank6, 1),
     ((4, 3, 8, 7, 12), TB5A, 3, rank6, 1),
     ((10, 11, 13, 14, 15), TB5C, 0, rank6, 1)],
    [((1, 5, 2, 6, 3), TB5A2, 0, rank6, 1),
     ((13, 9, 14, 10, 15), TB5A2, 12, rank6, 1),
     ((4, 7, 8, 11, 12), TB5C2, 0, rank6, 1)],
]

_CACHES = {}


def _cache_for(tab):
    cache = _CACHES.get(id(tab))
    if cache is None:
        cache = {}
        _CACHES[id(tab)] = cache
    return cache


# TILE_MAP[tile] = one entry per partition:
# (flat group id, index in group, mirror xor, table, rank fn, blank-aware,
#  contribution cache)
TILE_MAP = [None] * 16
for _pi, _part in enumerate(PARTS):
    for _gi, (_tiles, _tab, _x, _rf, _ba) in enumerate(_part):
        for _idx, _t in enumerate(_tiles):
            if TILE_MAP[_t] is None:
                TILE_MAP[_t] = [None, None, None]
            TILE_MAP[_t][_pi] = (_pi * 3 + _gi, _idx, _x, _tab, _rf, _ba,
                                 _cache_for(_tab))
TILE_MAP = [tuple(z) if z else None for z in TILE_MAP]


def solve(board):
    pos = [0] * 16
    for i, t in enumerate(board):
        pos[t] = i
    gpos = [None] * 9
    codes = [0] * 9
    contrib = [0] * 9
    hpart = [0, 0, 0]
    for pi, part in enumerate(PARTS):
        total = 0
        for gi, (tiles, tab, x, rf, ba) in enumerate(part):
            fg = pi * 3 + gi
            ps = [pos[t] ^ x for t in tiles]
            code = 0
            for i, v in enumerate(ps):
                code |= v << (4 * i)
            codes[fg] = code
            if ba:
                ps.append(pos[0] ^ x)
            gpos[fg] = ps
            contrib[fg] = tab[rf(ps)]
            total += contrib[fg]
        hpart[pi] = total
    h0 = max(hpart)
    if h0 == 0:
        return 0
    sys.setrecursionlimit(10000)
    code0 = sum(t << (4 * i) for i, t in enumerate(board))

    def dfs(blank, g, bound, prev, h, bcode, tt):
        if h == 0:
            return -g
        seen = tt.get(bcode)
        if seen is not None and seen <= g:
            return 10 ** 9
        tt[bcode] = g
        best = 10 ** 9
        hp0, hp1, hp2 = hpart[0], hpart[1], hpart[2]
        for nb in NEIGH[blank]:
            if nb == prev:
                continue
            tile = board[nb]
            e0, e1, e2 = TILE_MAP[tile]
            fg0, idx0, x0, tab0, rf0, ba0, cache0 = e0
            ntcode0 = codes[fg0] + (((blank ^ x0) - (nb ^ x0)) << (4 * idx0))
            ncode0 = ntcode0 | (((nb ^ x0) << 20) if ba0 else 0)
            nc0 = cache0.get(ncode0)
            if nc0 is None:
                gp = gpos[fg0]
                old = gp[idx0]
                gp[idx0] = blank ^ x0
                if ba0:
                    gp[5] = nb ^ x0
                nc0 = tab0[rf0(gp)]
                gp[idx0] = old
                cache0[ncode0] = nc0
            fg1, idx1, x1, tab1, rf1, ba1, cache1 = e1
            ntcode1 = codes[fg1] + (((blank ^ x1) - (nb ^ x1)) << (4 * idx1))
            ncode1 = ntcode1 | (((nb ^ x1) << 20) if ba1 else 0)
            nc1 = cache1.get(ncode1)
            if nc1 is None:
                gp = gpos[fg1]
                old = gp[idx1]
                gp[idx1] = blank ^ x1
                if ba1:
                    gp[5] = nb ^ x1
                nc1 = tab1[rf1(gp)]
                gp[idx1] = old
                cache1[ncode1] = nc1
            fg2, idx2, x2, tab2, rf2, ba2, cache2 = e2
            ntcode2 = codes[fg2] + (((blank ^ x2) - (nb ^ x2)) << (4 * idx2))
            ncode2 = ntcode2 | (((nb ^ x2) << 20) if ba2 else 0)
            nc2 = cache2.get(ncode2)
            if nc2 is None:
                gp = gpos[fg2]
                old = gp[idx2]
                gp[idx2] = blank ^ x2
                if ba2:
                    gp[5] = nb ^ x2
                nc2 = tab2[rf2(gp)]
                gp[idx2] = old
                cache2[ncode2] = nc2
            nhp0 = hp0 + nc0 - contrib[fg0]
            nhp1 = hp1 + nc1 - contrib[fg1]
            nhp2 = hp2 + nc2 - contrib[fg2]
            nh = nhp0 if nhp0 >= nhp1 else nhp1
            if nhp2 > nh:
                nh = nhp2
            f = g + 1 + nh
            if f > bound:
                if f < best:
                    best = f
                continue
            board[blank] = tile
            board[nb] = 0
            oc0, ocode0 = contrib[fg0], codes[fg0]
            contrib[fg0] = nc0
            codes[fg0] = ntcode0
            gpos[fg0][idx0] = blank ^ x0
            oc1, ocode1 = contrib[fg1], codes[fg1]
            contrib[fg1] = nc1
            codes[fg1] = ntcode1
            gpos[fg1][idx1] = blank ^ x1
            oc2, ocode2 = contrib[fg2], codes[fg2]
            contrib[fg2] = nc2
            codes[fg2] = ntcode2
            gpos[fg2][idx2] = blank ^ x2
            hpart[0], hpart[1], hpart[2] = nhp0, nhp1, nhp2
            t = dfs(nb, g + 1, bound, blank, nh,
                    bcode ^ (tile << (4 * blank)) ^ (tile << (4 * nb)), tt)
            hpart[0], hpart[1], hpart[2] = hp0, hp1, hp2
            contrib[fg0] = oc0
            codes[fg0] = ocode0
            gpos[fg0][idx0] = nb ^ x0
            contrib[fg1] = oc1
            codes[fg1] = ocode1
            gpos[fg1][idx1] = nb ^ x1
            contrib[fg2] = oc2
            codes[fg2] = ocode2
            gpos[fg2][idx2] = nb ^ x2
            board[blank] = 0
            board[nb] = tile
            if t < 0:
                return t
            if t < best:
                best = t
        return best

    bound = h0
    while True:
        t = dfs(pos[0], 0, bound, -1, h0, code0, {})
        if t < 0:
            return -t
        bound = t


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    name = names[0]
    with open(os.path.join(in_dir, name)) as fh:
        nums = list(map(int, fh.read().split()))
    answers = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
