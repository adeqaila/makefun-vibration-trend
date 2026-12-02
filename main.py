import math
import json
import os

CFG = {
    "kfac": 2.5,
    "glim": 1.9,
    "nbins": 300,
    "minw": 0.5,
    "lamp": 3.5,
    "marg": 2.0,
    "efl": 0.12,
    "ekm": 3.0,
    "sret": 0.5,
}


def med(vals):
    ordered = sorted(vals)
    count = len(ordered)
    if count == 0:
        return 0.0
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def mad(vals):
    if len(vals) < 2:
        return 0.0
    center = med(vals)
    return 1.4826 * med([abs(x - center) for x in vals])


def trim(times, values):
    n = len(values)
    if n == 0:
        return []
    logs = [math.log(x) if x > 0 else math.log(1e-12) for x in values]
    ordered = sorted(logs)
    gap_thr = None
    biggest = 0.0
    for i in range(n - 1):
        gap = ordered[i + 1] - ordered[i]
        if gap > biggest and i + 1 >= 3 and n - (i + 1) >= 3:
            biggest = gap
            gap_thr = 0.5 * (ordered[i] + ordered[i + 1])
    if biggest < 0.41:
        gap_thr = None
    k = min(8, max(3, n // 20))
    floor = med(ordered[:k])
    high = ordered[int(0.9 * (n - 1))]
    cut_thr = None
    if floor <= high - 0.69 and sum(1 for x in ordered if x <= floor + 0.69) >= 3:
        cand = floor + math.log(CFG["kfac"])
        j = next((m for m, x in enumerate(ordered) if x > cand), None)
        if j is not None and j > 0 and ordered[j] - ordered[j - 1] >= 0.3:
            cut_thr = cand
    cands = [x for x in (gap_thr, cut_thr) if x is not None]
    if not cands:
        return list(range(n))
    thr = max(cands)
    low = [i for i in range(n) if logs[i] <= thr]
    high_idx = [i for i in range(n) if logs[i] > thr]
    if (
        len(high_idx) < 15
        and high_idx
        and times[high_idx[-1]] - times[high_idx[0]] < 14.0
        and times[high_idx[0]] >= times[-1] - 14.0
    ):
        if biggest >= 1.4:
            span = (
                (max(logs[i] for i in low) - min(logs[i] for i in low))
                if low
                else 99.0
            )
            if span <= 1.2:
                return high_idx
    if len(high_idx) < 5 or len(high_idx) < 0.05 * n:
        return list(range(n))
    if low and high_idx and len(low) >= 15:
        top = max(times[i] for i in low)
        if sum(1 for i in high_idx if times[i] < top) <= 2:
            window = [i for i in range(n) if times[i] <= top]
            low_set = set(low)
            frac = (
                sum(1 for i in window if i in low_set) / len(window)
                if window
                else 0.0
            )
            if frac >= 0.9:
                cover = (
                    (top - times[0]) / (times[-1] - times[0])
                    if times[-1] > times[0]
                    else 0.0
                )
                if 0.15 <= cover <= 0.65:
                    return list(range(n))
                if cover > 0.65:
                    return high_idx
    if len(low) >= 0.5 * n:
        if (
            len(high_idx) < 15
            and high_idx
            and times[high_idx[-1]] - times[high_idx[0]] >= 45.0
        ):
            return high_idx
        low_times = [times[i] for i in low]
        span = max(low_times) - min(low_times)
        dens = len(low) / span if span > 0 else 99.0
        avg = n / (times[-1] - times[0]) if times[-1] > times[0] else 99.0
        if dens >= 0.5 * avg:
            return list(range(n))
    return high_idx


def glitch(times, values, factor):
    n = len(values)
    flags = [False] * n
    if n < 3:
        return flags
    for j in range(n):
        near = [values[j + d] for d in (-2, -1, 1, 2) if 0 <= j + d < n]
        if len(near) < 2:
            continue
        center = med(near)
        if values[j] > factor * center:
            left_ok = j == 0 or values[j - 1] < values[j] / factor
            right_ok = j == n - 1 or values[j + 1] < values[j] / factor
            if left_ok and right_ok:
                flags[j] = True
    return flags


def binning(times, logs, glitch_flags, span):
    pts = [(times[i], logs[i]) for i in range(len(times)) if not glitch_flags[i]]
    if not pts:
        return [], [], []
    t0, t1 = pts[0][0], pts[-1][0]
    width = max(CFG["minw"], span / float(CFG["nbins"]))
    nb = int((t1 - t0) / width) + 1
    if nb < 1:
        nb = 1
    buckets = [[] for _ in range(nb)]
    for a, b in pts:
        buckets[min(int((a - t0) / width), nb - 1)].append(b)
    centers, meds, weights = [], [], []
    for j in range(nb):
        if buckets[j]:
            centers.append(t0 + (j + 0.5) * width)
            meds.append(med(buckets[j]))
            weights.append(len(buckets[j]))
    return centers, meds, weights


def prefix(weights, vals):
    n = len(weights)
    A = [0.0] * (n + 1)
    B = [0.0] * (n + 1)
    C = [0.0] * (n + 1)
    for i in range(n):
        A[i + 1] = A[i] + weights[i]
        B[i + 1] = B[i] + weights[i] * vals[i]
        C[i + 1] = C[i] + weights[i] * vals[i] * vals[i]
    return A, B, C


def segerr(A, B, C, a, b):
    W = A[b] - A[a]
    if W <= 0:
        return 0.0
    s = C[b] - C[a] - (B[b] - B[a]) ** 2 / W
    return s if s > 0.0 else 0.0


def bic(score, k, n):
    if score <= 0.0 or n <= 0:
        return float("inf")
    return n * math.log(score / n) + CFG["lamp"] * k * math.log(n)


def fitmods(centers, meds, weights):
    B = len(meds)
    A, Y, Y2 = prefix(weights, meds)
    out = {"s0": segerr(A, Y, Y2, 0, B), "B": B}
    if B < 6:
        return out
    best_step = (float("inf"), None, 0.0, 0.0)
    for s in range(3, B - 2):
        err = segerr(A, Y, Y2, 0, s) + segerr(A, Y, Y2, s, B)
        if err < best_step[0]:
            best_step = (err, s, Y[s] / A[s], (Y[B] - Y[s]) / (A[B] - A[s]))
    out["st"] = {
        "se": best_step[0],
        "sp": best_step[1],
        "pr": best_step[2],
        "po": best_step[3],
        "dl": best_step[3] - best_step[2],
    }
    T = [0.0] * (B + 1)
    T2 = [0.0] * (B + 1)
    TY = [0.0] * (B + 1)
    T3 = [0.0] * (B + 1)
    T4 = [0.0] * (B + 1)
    T2Y = [0.0] * (B + 1)
    for i in range(B):
        T[i + 1] = T[i] + weights[i] * centers[i]
        T2[i + 1] = T2[i] + weights[i] * centers[i] * centers[i]
        T3[i + 1] = T3[i] + weights[i] * centers[i] ** 3
        T4[i + 1] = T4[i] + weights[i] * centers[i] ** 4
        TY[i + 1] = TY[i] + weights[i] * centers[i] * meds[i]
        T2Y[i + 1] = T2Y[i] + weights[i] * centers[i] * centers[i] * meds[i]
    best_rise = (float("inf"), None, 0.0, 0.0, 0.0, "linear")
    for s in range(3, B - 2):
        ta = centers[s]
        pre = segerr(A, Y, Y2, 0, s)
        L0 = Y[s] / A[s] if A[s] > 0 else 0.0
        W = A[B] - A[s]
        Sy = Y[B] - Y[s]
        Su = (T[B] - T[s]) - ta * W
        Su2 = (T2[B] - T2[s]) - 2.0 * ta * (T[B] - T[s]) + ta * ta * W
        Suy = (TY[B] - TY[s]) - ta * Sy
        S2 = Y2[B] - Y2[s]
        S20 = S2 - 2.0 * L0 * Sy + L0 * L0 * W
        if Su2 > 1e-12:
            slope = (Suy - L0 * Su) / Su2
            err = S20 - slope * (Suy - L0 * Su)
            if slope > 0 and pre + max(err, 0.0) < best_rise[0]:
                best_rise = (
                    pre + max(err, 0.0),
                    s,
                    L0,
                    slope,
                    L0 + slope * (centers[-1] - ta),
                    "linear",
                )
        Su4 = (
            (T4[B] - T4[s])
            - 4.0 * ta * (T3[B] - T3[s])
            + 6.0 * ta * ta * (T2[B] - T2[s])
            - 4.0 * ta ** 3 * (T[B] - T[s])
            + ta ** 4 * W
        )
        Suy2 = (T2Y[B] - T2Y[s]) - 2.0 * ta * (TY[B] - TY[s]) + ta * ta * Sy
        if Su4 > 1e-12:
            coef = (Suy2 - L0 * Su2) / Su4
            err = S20 - coef * (Suy2 - L0 * Su2)
            if coef > 0 and pre + max(err, 0.0) < best_rise[0]:
                best_rise = (
                    pre + max(err, 0.0),
                    s,
                    L0,
                    coef,
                    L0 + coef * (centers[-1] - ta) ** 2,
                    "quadratic",
                )
    for s in range(3, B - 2):
        ta = centers[s]
        pre = segerr(A, Y, Y2, 0, s)
        L0 = Y[s] / A[s] if A[s] > 0 else 0.0
        uu = uy = yy = 0.0
        for j in range(s, B):
            u = centers[j] - ta
            r = math.sqrt(u) if u > 0 else 0.0
            uu += weights[j] * u
            uy += weights[j] * r * (meds[j] - L0)
            yy += weights[j] * (meds[j] - L0) ** 2
        if uu <= 1e-12:
            continue
        a = uy / uu
        if a <= 0:
            continue
        err = yy - a * uy
        if pre + max(err, 0.0) < best_rise[0]:
            best_rise = (
                pre + max(err, 0.0),
                s,
                L0,
                a,
                L0 + a * math.sqrt(max(centers[-1] - ta, 0.0)),
                "sqrt",
            )
    out["ri"] = {
        "se": best_rise[0],
        "sp": best_rise[1],
        "ic": best_rise[2],
        "sl": best_rise[3],
        "en": best_rise[4],
        "sh": best_rise[5],
    }
    best_spike = (float("inf"), None, None, 0.0, 0.0)
    for s1 in range(2, B - 3):
        for s2 in range(s1 + 2, B - 1):
            err = (
                segerr(A, Y, Y2, 0, s1)
                + segerr(A, Y, Y2, s1, s2)
                + segerr(A, Y, Y2, s2, B)
            )
            if err < best_spike[0]:
                l0 = (Y[s1] + (Y[B] - Y[s2])) / (A[s1] + (A[B] - A[s2]))
                l1 = (Y[s2] - Y[s1]) / (A[s2] - A[s1])
                best_spike = (err, s1, s2, l0, l1)
    out["sk"] = {
        "se": best_spike[0],
        "s1": best_spike[1],
        "s2": best_spike[2],
        "l0": best_spike[3],
        "l1": best_spike[4],
        "dl": best_spike[4] - best_spike[3],
    }
    return out


def tailclimb(times, logs, glitch_flags, eps):
    idx = [i for i in range(len(times)) if not glitch_flags[i]]
    if len(idx) < 4:
        return False
    last_t = times[idx[-1]]
    cap = max(0.6 * eps, 0.25)
    for K in (5, 4, 3, 2):
        if len(idx) <= K:
            continue
        tail = idx[-K:]
        head = idx[:-K]
        base = med([logs[i] for i in head[-12:]])
        tail_vals = [logs[i] for i in tail]
        if med(tail_vals) - base < eps:
            continue
        if sum(1 for x in tail_vals if x > base + 0.5 * eps) < K - 1:
            continue
        if tail_vals[-1] - base <= 0.35:
            continue
        if med([logs[i] for i in head[-3:]]) - base > cap:
            continue
        if last_t - 0.5 * (times[head[-1]] + times[tail[0]]) >= 7.0:
            continue
        if (
            times[tail[0]] - times[head[-1]] > 5.0
            and logs[tail[-1]] < logs[tail[0]] - 0.25
        ):
            continue
        early = [logs[i] for i in head if times[i] < times[head[-1]] - 14.0]
        if len(early) >= 5 and med(early) > base + cap:
            continue
        return True
    return False


def winbins(times, logs, glitch_flags, lo, hi, bw=0.5):
    pts = [
        (times[i], logs[i])
        for i in range(len(times))
        if not glitch_flags[i] and lo <= times[i] <= hi
    ]
    if len(pts) < 6:
        return [], [], []
    t0 = pts[0][0]
    nb = max(2, int((pts[-1][0] - t0) / bw) + 1)
    buckets = [[] for _ in range(nb)]
    for a, b in pts:
        buckets[min(int((a - t0) / bw), nb - 1)].append(b)
    centers, meds, weights = [], [], []
    for j in range(nb):
        if buckets[j]:
            centers.append(t0 + (j + 0.5) * bw)
            meds.append(med(buckets[j]))
            weights.append(len(buckets[j]))
    return centers, meds, weights


def rise_onset(times, logs, glitch_flags, target):
    centers, meds, weights = winbins(
        times, logs, glitch_flags, target - 40.0, target + 60.0
    )
    B = len(meds)
    if B < 8:
        return target
    end = times[-1]
    scored = []
    for ci in range(B):
        t2 = centers[ci]
        if abs(t2 - target) > 30.0:
            continue
        pre = [(meds[j], weights[j]) for j in range(B) if centers[j] < t2]
        post = [(centers[j], meds[j], weights[j]) for j in range(B) if centers[j] >= t2]
        if len(pre) < 3 or len(post) < 3:
            continue
        wsum = sum(x[1] for x in pre)
        level = sum(x[0] * x[1] for x in pre) / wsum
        spread = sum(x[1] * (x[0] - level) ** 2 for x in pre)
        horizon = max(end - t2, 1.0)
        best = float("inf")
        for kind in ("lin", "quad", "sqrt", "mixn"):
            dn = su = sy = 0.0
            for c, m, ww in post:
                u = c - t2
                if kind == "lin":
                    z = u
                elif kind == "quad":
                    z = u * u
                elif kind == "sqrt":
                    z = math.sqrt(max(u, 0.0))
                else:
                    q = u / horizon
                    z = 0.5 * q + 0.5 * q * q
                dn += ww * z * z
                su += ww * z * (m - level)
                sy += ww * (m - level) ** 2
            if dn <= 1e-12:
                continue
            a = su / dn
            if a <= 0:
                continue
            best = min(best, sy - a * su)
        if best < float("inf"):
            scored.append((spread + best, t2))
    if not scored:
        return target
    return min(scored)[1]


def step_onset(times, logs, glitch_flags, target, pre_level, post_level, eps):
    pts = sorted(
        (times[i], logs[i]) for i in range(len(times)) if not glitch_flags[i]
    )
    if len(pts) >= 8:
        win = [(a, y) for a, y in pts if target - 20.0 <= a <= target + 15.0]
        jump = post_level - pre_level
        if len(win) >= 8 and jump > 0:
            nw = len(win)
            sy = [0.0] * (nw + 1)
            s2 = [0.0] * (nw + 1)
            for i in range(nw):
                sy[i + 1] = sy[i] + win[i][1]
                s2[i + 1] = s2[i] + win[i][1] * win[i][1]
            best = (float("inf"), None)
            for k in range(3, nw - 2):
                mp = sy[k] / k
                mq = (sy[nw] - sy[k]) / (nw - k)
                if mq - mp < 0.5 * jump:
                    continue
                err = (s2[k] - sy[k] * sy[k] / k) + (
                    (s2[nw] - s2[k]) - (sy[nw] - sy[k]) ** 2 / (nw - k)
                )
                if err < best[0]:
                    best = (err, k)
            if best[1] is not None:
                k = best[1]
                est = 0.5 * (win[k - 1][0] + win[k][0])
                vals = [logs[i] for i in range(len(times)) if not glitch_flags[i]]
                diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
                sg = min(max(mad(diffs) / math.sqrt(2.0), 0.02), 0.6)
                thr = pre_level + max(1.5 * sg, 0.25 * jump)
                j = k - 1
                while j >= 0 and win[j][1] > thr:
                    j -= 1
                if j + 1 < k:
                    if j >= 0:
                        return 0.5 * (win[j][0] + win[j + 1][0])
                    return win[0][0]
                return est
    if len(pts) < 8:
        return target
    nw = sum(
        1
        for i in range(len(times))
        if not glitch_flags[i] and target - 15.0 <= times[i] <= target + 15.0
    )
    centers, meds, weights = winbins(times, logs, glitch_flags, target - 15.0, target + 15.0)
    if nw < 8:
        centers, meds, weights = winbins(times, logs, glitch_flags, times[0], times[-1])
    if len(meds) < 4:
        return target
    A, Y, Y2 = prefix(weights, meds)
    B = len(meds)
    best = (float("inf"), None)
    for s in range(2, B - 1):
        err = segerr(A, Y, Y2, 0, s) + segerr(A, Y, Y2, s, B)
        if err < best[0]:
            best = (err, s)
    s = best[1]
    if s is None:
        return target
    st = s
    if pre_level is not None and post_level is not None:
        thr = pre_level + max(0.25 * (post_level - pre_level), 0.5 * eps)
        j = s - 1
        while j >= 0 and meds[j] > thr:
            st = j
            j -= 1
    edge = centers[st] - 0.25 if st < s else centers[s]
    prev = nxt = None
    for a, _ in pts:
        if a < edge:
            prev = a
        elif nxt is None:
            nxt = a
            break
    if prev is not None and nxt is not None:
        return 0.5 * (prev + nxt)
    return edge


def walkback(times, logs, glitch_flags, lo, hi, base, eps):
    idx = [
        i
        for i in range(len(times))
        if not glitch_flags[i] and lo <= times[i] <= hi
    ]
    if len(idx) < 2:
        return False
    peak = max(logs[i] for i in idx)
    jump = peak - base
    if jump < eps:
        return False
    start = None
    for i in idx:
        if logs[i] > base + 0.5 * jump:
            start = i
            break
    if start is None:
        return False
    prev_times = [
        times[i]
        for i in range(len(times))
        if not glitch_flags[i] and times[i] < times[start] - 1e-9
    ]
    gap = times[start] - prev_times[-1] if prev_times else 99.0
    if gap <= 2.5:
        return False
    run = []
    on = False
    for i in idx:
        if times[i] < times[start] - 1e-9:
            continue
        if logs[i] > base + 0.25 * jump:
            on = True
            run.append((times[i], logs[i]))
        elif on:
            break
    if not run or len(run) > 5:
        return False
    if len(run) > 1 and run[-1][0] - run[0][0] > 6.0:
        return False
    vals = [v for _, v in run]
    if vals[0] < max(vals) - 0.1:
        return False
    if len(vals) >= 2 and vals[-1] > vals[0] - 0.15:
        return False
    after = [logs[i] for i in idx if times[i] > run[-1][0]][:3]
    if after and med(after) - base > 0.75 * eps:
        return False
    return True


def flat_after(centers, meds, onset, end):
    post = [(c, v) for c, v in zip(centers, meds) if c >= onset]
    if len(post) < 6:
        return False
    early = [v for c, v in post if onset + 12 <= c <= onset + 25]
    late = [v for c, v in post if c >= end - 15]
    if not early or not late:
        return False
    d1 = med(late) - med(early)
    p0 = onset + 12.0
    third = (end - p0) / 3.0
    e2 = [v for c, v in post if p0 <= c < p0 + third]
    l2 = [v for c, v in post if c >= p0 + 2 * third]
    if not e2 or not l2:
        return False
    d2 = med(l2) - med(e2)
    return d1 < 0.20 and d2 < 0.18


def classify(t, v):
    n = len(t)
    if n == 0:
        return ("insufficient_data", None)
    order = sorted(range(n), key=lambda i: t[i])
    t = [t[i] for i in order]
    v = [v[i] for i in order]
    y = [math.log(x) if x > 0 else math.log(1e-12) for x in v]
    kept = trim(t, v)
    at = [t[i] for i in kept]
    av = [v[i] for i in kept]
    ay = [y[i] for i in kept]
    na = len(kept)
    span = (at[-1] - at[0]) if na else 0.0
    if na < 15 or span < 14.0:
        return ("insufficient_data", None)
    gl = glitch(at, av, CFG["glim"])
    clean = [ay[i] for i in range(na) if not gl[i]]
    if len(clean) < 8:
        return ("no_change", None)
    diffs = [clean[i + 1] - clean[i] for i in range(len(clean) - 1)]
    noise = min(max(mad(diffs) / math.sqrt(2.0), 0.02), 0.6)
    elev = max(CFG["efl"], CFG["ekm"] * noise)
    tc, mm, w = binning(at, ay, gl, span)
    B = len(mm)
    if B < 6:
        return ("no_change", None)
    fits = fitmods(tc, mm, w)
    base_bic = bic(fits["s0"], 1, float(B))
    cands = []
    step_fit = fits.get("st")
    if step_fit and step_fit["sp"] is not None and step_fit["dl"] >= elev:
        cands.append(("step", bic(step_fit["se"], 3, float(B)), step_fit))
    rise_fit = fits.get("ri")
    if (
        rise_fit
        and rise_fit["sp"] is not None
        and rise_fit["sl"] > 0
        and rise_fit["en"] - rise_fit["ic"] >= elev
    ):
        cands.append(("rise", bic(rise_fit["se"], 3, float(B)), rise_fit))
    spike_fit = fits.get("sk")
    if spike_fit and spike_fit["s1"] is not None and spike_fit["dl"] >= elev:
        cands.append(("spike", bic(spike_fit["se"], 4, float(B)), spike_fit))
    cands.sort(key=lambda c: c[1])

    if len(cands) >= 2 and cands[0][0] == "rise":
        for j in range(1, len(cands)):
            if cands[j][0] == "step" and cands[j][1] - cands[0][1] < 5.0:
                cands[0], cands[j] = cands[j], cands[0]
                break

    def support(sb):
        after = [
            i for i in range(len(at)) if not gl[i] and at[i] >= tc[sb] - 1e-9
        ]
        before = [
            i for i in range(len(at)) if not gl[i] and at[i] < tc[sb] - 1e-9
        ]
        if not after or not before:
            return (0, 0.0, 0, 0.0)
        return (
            len(after),
            at[after[-1]] - at[after[0]],
            len(before),
            at[before[-1]] - at[before[0]],
        )

    def cover_ok(sb):
        pn, ps_, qn, qs = support(sb)
        return pn >= 7 and ps_ >= 14.0 and qn >= 6 and qs >= 10.0

    def nearest_cover(sb):
        if cover_ok(sb):
            return sb
        t0 = tc[sb]
        best = None
        for s in range(len(tc)):
            if abs(tc[s] - t0) <= 10.0 and cover_ok(s):
                if best is None or abs(tc[s] - t0) < abs(tc[best] - t0):
                    best = s
        return best

    def tail_ok(onset):
        post = [i for i in range(len(at)) if not gl[i] and at[i] >= onset - 1e-9]
        if len(post) < 7:
            return False
        return at[post[-1]] - at[post[0]] >= 14.0

    tail_flag = tailclimb(at, ay, gl, elev)
    for kind, score, fit in cands:
        if fit is None:
            continue
        if score >= base_bic - CFG["marg"]:
            break
        if kind == "step":
            s = nearest_cover(fit["sp"])
            if s is None:
                if tail_flag:
                    return ("insufficient_data", None)
                continue
            tail_vals = mm[s:]
            if len(tail_vals) >= 4:
                late = med(tail_vals[-max(2, len(tail_vals) // 3):])
                early = med(tail_vals[:max(2, len(tail_vals) // 3)])
                if (
                    late - early > max(0.15, 0.5 * fit["dl"])
                    and rise_fit is not None
                    and rise_fit["sl"] > 0
                    and rise_fit["se"] < step_fit["se"] * 1.15
                ):
                    onset = rise_onset(at, ay, gl, tc[rise_fit["sp"]])
                    if tail_ok(onset):
                        return ("sustained_rise", float(onset))
                    continue
            onset = step_onset(at, ay, gl, tc[s], fit["pr"], fit["po"], elev)
            if not tail_ok(onset):
                if tail_flag:
                    return ("insufficient_data", None)
                continue
            if walkback(at, ay, gl, tc[s] - 10.0, tc[s] + 15.0, fit["pr"], elev):
                return ("no_change", None)
            return ("step_stable", float(onset))
        elif kind == "rise":
            s = nearest_cover(fit["sp"])
            if s is None:
                if tail_flag:
                    return ("insufficient_data", None)
                continue
            onset = rise_onset(at, ay, gl, tc[s])
            if not tail_ok(onset):
                if tail_flag:
                    return ("insufficient_data", None)
                continue
            if flat_after(tc, mm, onset, at[-1]) and any(
                k == "step" for k, _, _ in cands
            ):
                continue
            return ("sustained_rise", float(onset))
        elif kind == "spike":
            s1 = nearest_cover(fit["s1"])
            if s1 is None:
                if tail_flag:
                    return ("insufficient_data", None)
                continue
            thr = fit["l0"] + 0.5 * (fit["l1"] - fit["l0"])
            window = [
                i
                for i in range(len(at))
                if not gl[i] and tc[fit["s1"]] <= at[i] <= tc[fit["s2"]]
            ]
            cnt = sum(1 for i in window if ay[i] > thr)
            if cnt <= 2 and (
                cnt < len(window) or tc[fit["s2"]] - tc[fit["s1"]] < 5.0
            ):
                continue
            tail = mm[max(fit["s2"], B - max(3, B // 5)):]
            level = med(tail) if tail else fit["l0"]
            if level - fit["l0"] > CFG["sret"] * (fit["l1"] - fit["l0"]):
                continue
            onset = step_onset(at, ay, gl, tc[s1], fit["l0"], fit["l1"], elev)
            if not tail_ok(onset):
                if tail_flag:
                    return ("insufficient_data", None)
                continue
            if walkback(
                at, ay, gl, tc[s1] - 10.0, tc[fit["s2"]] + 15.0, fit["l0"], elev
            ):
                return ("no_change", None)
            return ("spike_recovery", float(onset))
    if tail_flag:
        return ("insufficient_data", None)
    return ("no_change", None)


S = classify


if __name__ == "__main__":
    in_dir = os.environ["MAKEFUN_INPUT_DIR"] + "/"
    out_dir = os.environ["MAKEFUN_OUTPUT_DIR"] + "/"
    for name in os.listdir(in_dir):
        if ".in" in name:
            data = json.load(open(in_dir + name))
            label, onset = S(data["timestamps"], data["values"])
            json.dump(
                {"label": label, "onset_time": onset},
                open(out_dir + name[:-3] + ".out", "w"),
            )
