"""Search for the smallest ef that reaches the recall target on the complete query pool, without looking at timings."""
import math

LIMIT = 8192
TARGET = .950


def window(ef):
    return max(10, ef*85//100), min(LIMIT, (115*ef+99)//100)


def calibrate(evaluate, hint, *, start_in_window=False):
    """Use a fine scan near a bracket. Only claim the minimum among evaluated ef."""
    seen = {}

    def hit(ef):
        if ef not in seen:
            r = float(evaluate(ef))
            if not math.isfinite(r) or not 0 <= r <= 1:
                raise ValueError('invalid recall')
            seen[ef] = r
        return seen[ef] >= TARGET

    if not 10 <= hint <= LIMIT:
        raise ValueError('invalid seed')
    if hint <= 128 and not start_in_window:
        for hi in range(10,129):
            if hit(hi):
                break
        lo = hi-1
    else:
        lo, hi = window(hint)
        while hit(lo):
            hi = lo
            if lo == 10:
                lo = 9
                break
            lo = max(10, lo*3//4)
    while not hit(hi) and hi < LIMIT:
        lo, hi = hi, min(LIMIT, (hi*3+1)//2)
    while hi > 128 and hi-lo > 16 and hit(hi):
        mid = (lo+hi)//2
        if hit(mid):
            hi = mid
        else:
            lo = mid
    if not hit(hi):
        lo = max(lo, hi-16)
    for ef in range(lo+1, hi+1):
        if hit(ef):
            break
    eligible = [ef for ef, rec in seen.items() if rec >= TARGET]
    ef = min(eligible) if eligible else min(seen, key=lambda e: (-seen[e], e))
    band = [e for e in seen if .945 <= seen[e] <= .955]
    return dict(seed=hint, ef=ef, recall=seen[ef], miss=not eligible, in_band=.945 <= seen[ef] <= .955,
                band_ef=min(band, key=lambda e: (abs(seen[e]-TARGET),e)) if band else None,
                window=list(window(ef)), trace=[[e,r] for e,r in seen.items()])
