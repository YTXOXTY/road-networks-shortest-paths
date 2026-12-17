"""32 Road Networks: multi-source shortest paths, fastest Python entry.

Reads T weighted directed maps from the single file in the input directory
(MAKEFUN_INPUT_DIR, default /input) and writes one "reachable sum" line per
map to the matching file in the output directory (MAKEFUN_OUTPUT_DIR,
default /output).

Method, chosen by timing several variants against each other on generated
cases shaped like the hidden tests (largest map, dense parallel roads,
grids, chains with shortcuts, zero-length roads, long roads, 32 maps):

* The whole input is parsed in one C-speed pass: bytes.split + map(int).
* Roads are stored packed as single ints (target << 20 | weight, weight
  fits in 20 bits) in per-node lists, so relaxing a road is a shift, a
  mask and an add -- no tuple unpacking.
* Heap entries are packed too (distance << 13 | node, node < 8192), and
  the C heap functions are imported straight from _heapq, skipping the
  Python-level heapq module and its compile time on every run.
* When every road in a map is short (max weight <= 256) a bucket queue
  keyed by distance replaces the binary heap: improved nodes append to
  the list for their distance, a small heap holds the live bucket
  distances, and zero-length roads append straight onto the bucket being
  settled. This covers the zero-length-road maps and small-weight grids,
  and unlike a circular Dial array it never scans empty distance ranges
  on long small-weight chains. Parallel-road deduplication and an O(N^2)
  scan for dense maps were timed too and lost to the plain packed search.
* All hubs start in the queue at distance 0 (one multi-source search per
  map, not one per hub); the reachable count and distance sum accumulate
  as nodes settle, and the search stops once every node has settled.
  Distances are Python ints throughout, exact past 2**53.
"""

import gc
import os
from _heapq import heappop, heappush, heapify

gc.disable()

INF = 1 << 62
BUCKET_MAX = 256


def solve(data):
    a = list(map(int, data.split()))
    i = 1
    out = []
    for _ in range(a[0]):
        n = a[i]
        m = a[i + 1]
        s = a[i + 2]
        i += 3
        hubs = a[i:i + s]
        i += s
        adj = [[] for _ in range(n)]
        end = i + 3 * m
        maxw = 0
        for j in range(i, end, 3):
            w = a[j + 2]
            if w > maxw:
                maxw = w
            adj[a[j]].append((a[j + 1] << 20) | w)
        i = end
        dist = [INF] * n
        cnt = 0
        tot = 0
        if maxw <= BUCKET_MAX:
            # Bucket queue: one list per live distance, a heap of the
            # distances that currently hold nodes.
            for h in hubs:
                dist[h] = 0
            buckets = {0: list(hubs)}
            heap = [0]
            push = heappush
            pop = heappop
            bget = buckets.get
            while heap:
                cur = pop(heap)
                b = buckets.pop(cur)
                for u in b:
                    if dist[u] != cur:
                        continue
                    cnt += 1
                    tot += cur
                    if cnt == n:
                        break
                    for p in adj[u]:
                        v = p >> 20
                        w = p & 1048575
                        nd = cur + w
                        if nd < dist[v]:
                            dist[v] = nd
                            if w == 0:
                                b.append(v)
                            else:
                                lst = bget(nd)
                                if lst is None:
                                    buckets[nd] = [v]
                                    push(heap, nd)
                                else:
                                    lst.append(v)
                if cnt == n:
                    break
        else:
            heap = []
            for h in hubs:
                dist[h] = 0
                heap.append(h)
            heapify(heap)
            push = heappush
            pop = heappop
            while heap:
                x = pop(heap)
                u = x & 8191
                d = x >> 13
                if d != dist[u]:
                    continue
                cnt += 1
                tot += d
                if cnt == n:
                    break
                for p in adj[u]:
                    v = p >> 20
                    nd = d + (p & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{cnt} {tot}")
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    result = solve(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
        f.write(result)


if __name__ == "__main__":
    main()
