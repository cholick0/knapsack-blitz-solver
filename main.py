import os
import sys


def dp_cap(items, W, sumv):
    # SWAR packed-field DP over capacities: one big int, field c = best value
    # with total weight <= c. Field width leaves one guard bit on top.
    B = sumv.bit_length() + 1
    rep = ((1 << ((W + 1) * B)) - 1) // ((1 << B) - 1)
    H = rep << (B - 1)
    MASK = (1 << ((W + 1) * B)) - 1
    top = W * B
    fmask = (1 << B) - 1
    dp = 0
    for k, (w, v) in enumerate(items):
        cand = ((dp + v * rep) << (w * B)) & MASK
        d = (dp | H) - cand
        g = d & H
        m = g - (g >> (B - 1))
        dp = cand ^ ((dp ^ cand) & m)
        if k & 31 == 31 and (dp >> top) & fmask == sumv:
            break
    return (dp >> top) & fmask


def dp_val(items, W, sumv, maxw):
    # SWAR packed-field DP over values: field v = min weight achieving v.
    INF = W + 1
    B = (INF + maxw).bit_length() + 1
    rep = ((1 << ((sumv + 1) * B)) - 1) // ((1 << B) - 1)
    H = rep << (B - 1)
    MASK = (1 << ((sumv + 1) * B)) - 1
    dp = INF * rep - INF
    for w, v in items:
        low = rep & ((1 << (v * B)) - 1)
        cand = (((dp + w * rep) << (v * B)) | (INF * low)) & MASK
        d = (dp | H) - cand
        g = d & H
        m = g - (g >> (B - 1))
        dp = dp ^ ((dp ^ cand) & m)
    d = (dp | H) - ((W + 1) * rep)
    good = (~(d & H)) & H
    return (good.bit_length() - B) // B


def mitm(items, W):
    from bisect import bisect_right

    n = len(items)
    h = n // 2
    a = items[:h]
    b = items[h:]
    ws = [0]
    vs = [0]
    for w, v in b:
        add = [(x + w, y + v) for x, y in zip(ws, vs) if x + w <= W]
        if add:
            ws.extend(p[0] for p in add)
            vs.extend(p[1] for p in add)
    pairs = sorted(zip(ws, vs))
    bw = []
    bv = []
    best = -1
    for w, v in pairs:
        if v > best:
            bw.append(w)
            bv.append(v)
            best = v
    ws = [0]
    vs = [0]
    for w, v in a:
        add = [(x + w, y + v) for x, y in zip(ws, vs) if x + w <= W]
        if add:
            ws.extend(p[0] for p in add)
            vs.extend(p[1] for p in add)
    ans = 0
    for x, y in zip(ws, vs):
        j = bisect_right(bw, W - x) - 1
        t = y + bv[j]
        if t > ans:
            ans = t
    return ans


def bnb(items, W):
    # Density-order branch and bound with fractional bound (safety fallback).
    order = sorted(items, key=lambda p: (p[1] << 96) // p[0], reverse=True)
    n = len(order)
    suf_w = [0] * (n + 1)
    suf_v = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf_w[i] = suf_w[i + 1] + order[i][0]
        suf_v[i] = suf_v[i + 1] + order[i][1]
    best = 0
    stack = [(0, W, 0)]
    while stack:
        i, cap, val = stack.pop()
        if val > best:
            best = val
        if i >= n:
            continue
        # Fractional bound from i: fill cap in density order.
        bound = val
        c = cap
        j = i
        while j < n and order[j][0] <= c:
            c -= order[j][0]
            bound += order[j][1]
            j += 1
        if j < n:
            bound += order[j][1] * c // order[j][0]
        if bound <= best:
            continue
        w, v = order[i]
        stack.append((i + 1, cap, val))
        if w <= cap:
            stack.append((i + 1, cap - w, val + v))
    return best


def group_items(items):
    # Merge identical (w, v) items by binary splitting into O(log c) bundles.
    # Returns (bundles, max_bundle_weight); total weight/value are preserved.
    items.sort()
    out = []
    maxw = 0
    i = 0
    n = len(items)
    while i < n:
        w, v = items[i]
        j = i + 1
        while j < n and items[j] == items[i]:
            j += 1
        c = j - i
        k = 1
        while c:
            if k > c:
                k = c
            bw = w * k
            out.append((bw, v * k))
            if bw > maxw:
                maxw = bw
            c -= k
            k <<= 1
        i = j
    return out, maxw


def fix_core(items, W):
    # Reduced-cost fixing from the fractional-knapsack LP bound.
    # Density order is exact: distinct densities differ by >= 1/(w1*w2)
    # relative, far above the 2^-96 scaling resolution.
    order = sorted(items, key=lambda p: (p[1] << 96) // p[0], reverse=True)
    rem = W
    pre_v = 0
    bi = -1
    for i, (w, v) in enumerate(order):
        if w <= rem:
            rem -= w
            pre_v += v
        else:
            bi = i
            break
    if bi < 0:
        return None
    bw, bv = order[bi]
    lb = 0
    r = W
    for w, v in order:
        if w <= r:
            r -= w
            lb += v
    if bv > lb:
        lb = bv
    # UB_LP * bw = pre_v * bw + rem * bv. Fix prefix item in when
    # UB_LP - (v_i - bv*w_i/bw) < lb; fix suffix item out when
    # UB_LP - (bv*w_i/bw - v_i) < lb. All comparisons in integers.
    ub = pre_v * bw + rem * bv
    lbw = lb * bw
    core = []
    fixed_v = 0
    fixed_w = 0
    shrunk = False
    for i, (w, v) in enumerate(order):
        if i < bi:
            if ub - v * bw + bv * w < lbw:
                fixed_v += v
                fixed_w += w
                shrunk = True
            else:
                core.append((w, v))
        elif i == bi:
            core.append((w, v))
        else:
            if ub + v * bw - bv * w < lbw:
                shrunk = True
            else:
                core.append((w, v))
    if not shrunk:
        return None
    return fixed_v, core, W - fixed_w


def solve_case(items, W, sumw, sumv, maxw):
    # items: usable only (w <= W, v > 0); sums/maxw computed during parsing.
    n = len(items)
    if n == 0:
        return 0
    if sumw <= W:
        return sumv
    if n == 1:
        return items[0][1]
    base = 0
    # Bound fixing pays off when the direct DP would be big; repeat while
    # the core keeps shrinking.
    while n > 34 and min(n * W, n * sumv) > 200000:
        got = fix_core(items, W)
        if got is None:
            break
        add, items, W = got
        base += add
        n = len(items)
        if n == 0:
            return base
        sumw = 0
        sumv = 0
        maxw = 0
        for w, v in items:
            sumw += w
            sumv += v
            if w > maxw:
                maxw = w
        if sumw <= W:
            return base + sumv
    items, maxw = group_items(items)
    n = len(items)
    We = W if W < sumw else sumw
    B = sumv.bit_length() + 1
    Bw = (W + 1 + maxw).bit_length() + 1
    cap_cost = n * We * B
    val_cost = n * sumv * Bw
    mitm_cost = (1 << (n // 2 + 1)) * 6000 if n <= 40 else 1 << 62
    if mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return base + mitm(items, W)
    if cap_cost <= val_cost and We <= 8000000:
        return base + dp_cap(items, We, sumv)
    if val_cost < cap_cost and sumv <= 8000000:
        return base + dp_val(items, W, sumv, maxw)
    if We <= 8000000:
        return base + dp_cap(items, We, sumv)
    if sumv <= 8000000:
        return base + dp_val(items, W, sumv, maxw)
    return base + bnb(items, W)


def main():
    names = [f for f in os.listdir("/input") if f.endswith(".in")]
    name = names[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    out = []
    i = 1
    T = nums[0] if nums else 0
    for _ in range(T):
        N = nums[i]
        W = nums[i + 1]
        i += 2
        items = []
        sumw = 0
        sumv = 0
        maxw = 0
        for _ in range(N):
            w = nums[i]
            v = nums[i + 1]
            i += 2
            if w <= W and v:
                items.append((w, v))
                sumw += w
                sumv += v
                if w > maxw:
                    maxw = w
        out.append(str(solve_case(items, W, sumw, sumv, maxw)))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
