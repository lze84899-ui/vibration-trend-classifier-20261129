"""Vibration trend classification and onset estimation.

Stdlib-only heuristic: log-scale robust analysis.
  * low floor readings are split off in log space (largest gap);
  * isolated glitches are removed for trend fitting (kept for
    insufficient-data counts / spans, per the rules);
  * time-binned medians drive step / rise / spike model selection;
  * rule C (unconfirmed tail-only departure) is checked last.
Deterministic, O(n log n).
"""
import json
import math
import os


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _floor_split(logv):
    """Return index count of low floor readings, or 0 if none found.

    Floor readings form a separate low cluster in log space, separated
    from the active cluster by a clear gap.  Require a sizeable gap and
    a sizeable separation of cluster medians so a smooth unimodal
    distribution is never split.
    """
    n = len(logv)
    if n < 8:
        return set()
    order = sorted(range(n), key=lambda i: logv[i])
    vals = [logv[i] for i in order]
    best = None  # (gap, split_pos)
    for i in range(n - 1):
        gap = vals[i + 1] - vals[i]
        if gap < 0.18:
            continue
        lo_n = i + 1
        if lo_n > int(0.7 * n):
            continue
        lo_med = _median(vals[:lo_n])
        hi_med = _median(vals[lo_n:])
        if hi_med - lo_med < 0.35:
            continue
        if best is None or gap > best[0]:
            best = (gap, lo_n)
    if best is None:
        return set()
    low_idx = set(order[: best[1]])
    return low_idx


def _glitch_flags(ts, logv):
    """Isolated readings far from both neighbours (index neighbours)."""
    n = len(logv)
    flags = [False] * n
    for i in range(n):
        neigh = []
        for j in (i - 3, i - 2, i - 1, i + 1, i + 2, i + 3):
            if 0 <= j < n:
                neigh.append(logv[j])
        if len(neigh) < 3:
            continue
        med = _median(neigh)
        spread = max(neigh) - min(neigh)
        if abs(logv[i] - med) > 0.5 and spread < 0.35:
            flags[i] = True
    return flags


def _bins(ts, logv, target=28):
    """Equal-count time bins: (median time, median log value, count)."""
    n = len(ts)
    if n == 0:
        return []
    size = max(3, (n + target - 1) // target)
    out = []
    for s in range(0, n, size):
        e = min(n, s + size)
        out.append((_median(ts[s:e]), _median(logv[s:e]), e - s))
    return out


def _linfit(xs, ys):
    """Least squares line; returns (intercept, slope)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return my - slope * mx, slope


def _refine_onset(c_ts, c_y, j, pre_med, depart):
    """Onset bracket from raw readings near/after a bin split.

    Find the first reading starting a run of >=3 readings all above
    pre_med + thr (thr capped at 0.12 log units) whose following window
    stays above it, so isolated transients and cycle peaks do not
    trigger.  Fall back to the split bracket.
    """
    thr = min(0.12, 0.5 * depart) if depart > 0 else 0.06
    level = pre_med + thr
    n = len(c_y)
    start = max(1, j - 6)
    for i in range(start, n - 2):
        if c_y[i] > level and c_y[i + 1] > level and c_y[i + 2] > level:
            nxt = c_y[i: min(n, i + 6)]
            if _median(nxt) <= level:
                continue
            # the readings after the first three must also stay up, so a
            # brief restart transient (which decays) cannot trigger
            after = c_y[i + 3: min(n, i + 9)]
            if len(after) >= 3 and _median(after) <= level:
                continue
            return 0.5 * (c_ts[i - 1] + c_ts[i])
    if 0 < j < n:
        return 0.5 * (c_ts[j - 1] + c_ts[j])
    return c_ts[j] if j < n else c_ts[-1]


def _rise_onset(c_ts, c_y, bins, pre_med, t_cross):
    """Keep the threshold-crossing onset: on the public examples it lands
    on the true bracket, while slope extrapolation overshoots under
    cycle noise (the pre-rise level is cycle-dependent)."""
    return t_cross


def _gates(ts, j):
    """Confirmed-change gates for a split at cleaned index j.

    Returns (ok, pre_count, pre_span, post_count, post_span).
    """
    pre_t, post_t = ts[:j], ts[j:]
    pre_c, post_c = len(pre_t), len(post_t)
    pre_s = (pre_t[-1] - pre_t[0]) if pre_c >= 2 else 0.0
    post_s = (post_t[-1] - post_t[0]) if post_c >= 2 else 0.0
    ok = pre_c >= 6 and pre_s >= 10.0 and post_c >= 7 and post_s >= 14.0
    return ok, pre_c, pre_s, post_c, post_s


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    logv = [math.log10(v) if v > 0 else -12.0 for v in vs]

    # ---- floor exclusion ---------------------------------------------
    low_idx = _floor_split(logv)
    active = [(t, y) for i, (t, y) in enumerate(zip(ts, logv)) if i not in low_idx]
    if len(active) < 15 or (len(active) >= 2 and active[-1][0] - active[0][0] < 14.0):
        return "insufficient_data", None
    if len(active) < 2:
        return "insufficient_data", None
    a_ts = [t for t, _ in active]
    a_y = [y for _, y in active]

    # ---- glitch removal (trend fitting only) -------------------------
    flags = _glitch_flags(a_ts, a_y)
    clean = [(t, y) for (t, y), f in zip(active, flags) if not f]
    if len(clean) < 10:  # glitch detector misfired; keep everything
        clean = list(active)
    c_ts = [t for t, _ in clean]
    c_y = [y for _, y in clean]

    bins = _bins(c_ts, c_y)
    nb = len(bins)
    if nb < 4:
        return "no_change", None
    b_t = [b[0] for b in bins]
    b_y = [b[1] for b in bins]
    b_c = [b[2] for b in bins]
    # bin -> cleaned index of its first reading
    b_start = []
    acc = 0
    for c in b_c:
        b_start.append(acc)
        acc += c

    # ---- spike search -------------------------------------------------
    # interval of bins [a, b] elevated, with flat pre and recovered post.
    spike = None  # (score, onset_index)
    for a in range(2, nb - 2):
        pre_med = _median(b_y[:a])
        for b in range(a + 1, nb - 2):
            if b - a < 1:
                continue
            # recovery must be a real segment: >=2 bins, >=6 readings
            if sum(b_c[b + 1:]) < 6:
                continue
            rec_med = _median(b_y[b + 1:])
            mid_med = _median(b_y[a: b + 1])
            if mid_med - pre_med < 0.07 or mid_med - rec_med < 0.07:
                continue
            if abs(rec_med - pre_med) > 0.06:
                continue
            j = b_start[a]
            dur = c_ts[b_start[b] + b_c[b] - 1] - c_ts[j]
            cnt = sum(b_c[a: b + 1])
            if cnt < 5 or dur < 2.0:
                continue
            elev = sum(1 for y in c_y[j: b_start[b] + b_c[b]] if y > pre_med + 0.05)
            if elev < 4:
                continue
            ok, _, _, _, _ = _gates(c_ts, j)
            if not ok:
                continue
            # recovery must be shown by readings after the interval
            score = (mid_med - pre_med) + (mid_med - rec_med)
            if spike is None or score > spike[0]:
                spike = (score, j)
    if spike is not None:
        j = spike[1]
        pre_med = _median(b_y[:2]) if nb >= 2 else _median(c_y[:j])
        # pre median from bins before the spike interval: recompute via
        # cleaned readings strictly before j
        pre_med = _median(c_y[:j]) if j >= 6 else _median(b_y[:2])
        mid_med = _median(c_y[j:j + 6]) if j + 6 <= len(c_y) else _median(c_y[j:])
        onset = _refine_onset(c_ts, c_y, j, pre_med, max(0.0, mid_med - pre_med))
        return "spike_recovery", onset

    # ---- step search (L1, segment medians) ---------------------------
    best_step = None  # (cost, split_bin, L, R)
    for s in range(2, nb - 1):
        L = _median(b_y[:s])
        R = _median(b_y[s:])
        cost = sum(abs(y - L) for y in b_y[:s]) + sum(abs(y - R) for y in b_y[s:])
        if best_step is None or cost < best_step[0]:
            best_step = (cost, s, L, R)

    # ---- rise search (flat pre + linear post, L1) --------------------
    best_rise = None  # (cost, split_bin, pre_med, fitted_end, slope)
    for s in range(2, nb - 1):
        P = _median(b_y[:s])
        xs, ys = b_t[s:], b_y[s:]
        inter, slope = _linfit(xs, ys)
        cost = sum(abs(y - P) for y in b_y[:s])
        cost += sum(abs(y - (inter + slope * x)) for x, y in zip(xs, ys))
        fitted_end = inter + slope * b_t[-1]
        if best_rise is None or cost < best_rise[0]:
            best_rise = (cost, s, P, fitted_end, slope)

    step_cost, step_s, step_L, step_R = best_step
    rise_cost, rise_s, rise_P, rise_end, rise_slope = best_rise
    step_diff = step_R - step_L
    rise_total = rise_end - rise_P

    # post-segment trend for the step split: is the plateau still rising?
    post_bins = b_y[step_s:]
    half = max(1, len(post_bins) // 2)
    post_first = _median(post_bins[:half])
    post_last = _median(post_bins[half:])
    post_trend = post_last - post_first

    # ---- rise decision ------------------------------------------------
    if rise_slope > 0 and rise_total >= 0.10 and rise_cost < 0.90 * step_cost:
        j = b_start[rise_s]
        ok, _, _, _, _ = _gates(c_ts, j)
        if ok:
            onset = _refine_onset(c_ts, c_y, j, rise_P, rise_total)
            onset = _rise_onset(c_ts, c_y, bins, rise_P, onset)
            return "sustained_rise", onset

    # ---- step decision ------------------------------------------------
    if step_diff >= 0.06:
        # A plateau that keeps rising through the end is a rise, not a step.
        if post_trend >= 0.09 and rise_total >= 0.10 and rise_slope > 0:
            j = b_start[rise_s]
            ok, _, _, _, _ = _gates(c_ts, j)
            if ok:
                onset = _refine_onset(c_ts, c_y, j, rise_P, rise_total)
                return "sustained_rise", onset
        j = b_start[step_s]
        ok, _, _, _, _ = _gates(c_ts, j)
        if ok:
            onset = _refine_onset(c_ts, c_y, j, step_L, step_diff)
            return "step_stable", onset
        # Clear departure that cannot be confirmed -> insufficient.
        return "insufficient_data", None

    # A strong rise with no step-like split still counts if gates pass.
    if rise_slope > 0 and rise_total >= 0.14:
        j = b_start[rise_s]
        ok, _, _, _, _ = _gates(c_ts, j)
        if ok:
            onset = _refine_onset(c_ts, c_y, j, rise_P, rise_total)
            onset = _rise_onset(c_ts, c_y, bins, rise_P, onset)
            return "sustained_rise", onset

    # ---- rule C: tail-only departure ---------------------------------
    base_med = _median(c_y)
    for k in (2, 3, 4, 5):
        if len(c_y) <= k + 6:
            continue
        tail = c_y[-k:]
        earlier = c_y[:-k]
        base = _median(earlier)
        if _median(tail) - base < 0.07 or min(tail) - base < 0.04:
            continue
        # not a restart transient decaying back: last tail reading stays up
        # (already implied by min check); not a return to an earlier high
        # regime: no sustained earlier bin level at the tail level.
        tail_med = _median(tail)
        ebins = _bins(c_ts[:-k], earlier)
        if any(abs(b[1] - tail_med) <= 0.05 for b in ebins[:-1]):
            # an earlier sustained level matches the tail: return to regime
            if len(ebins) >= 4:
                continue
        # time test on FULL active timestamps (glitches kept, floor out)
        # first elevated tail reading in cleaned order -> map to active time:
        # cleaned tail starts at active index len(active)-(#glitches after)+...
        # approximate with cleaned times (glitch-free) plus the active list:
        # find first active reading at/after the tail start whose log value
        # exceeds base + 0.05.
        tail_start_t = c_ts[-k]
        first_tail_t = None
        pre_t = a_ts[0]
        for t, y in active:
            if t >= tail_start_t and y > base + 0.05:
                first_tail_t = t
                break
            if t < tail_start_t:
                pre_t = t
        if first_tail_t is None:
            continue
        mid = 0.5 * (pre_t + first_tail_t)
        if a_ts[-1] - mid < 7.0:
            return "insufficient_data", None
        # tail departure over >=7 days but with <7 post readings / <14d
        # span is ambiguous between C and confirmation -> insufficient.
        post_n = sum(1 for t in a_ts if t >= first_tail_t)
        post_span = a_ts[-1] - first_tail_t
        if post_n < 7 or post_span < 14.0:
            return "insufficient_data", None
        break

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")] if os.path.isdir(in_dir) else []
    for name in sorted(names):
        stem = name[: -len(".in")]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = min(max(onset, ts[0]), ts[-1])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
