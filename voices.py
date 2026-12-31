"""The sounds of this video. It is built like a film trailer: a loud first look, then quiet dread with a clock that speeds up,
no sound at all, and one enormous hit. No two hits are alike, and only the last one gets the floor-shaking boom from sound.py.
"""
import numpy as np
from sound import HZ, N, SR, T, between, boom, burst, drop, noise, since, smooth, sweep, t, tone

after = lambda at: np.maximum(since(at), 0)
on = lambda at: since(at) >= 0
saw = lambda f, start=0.: 2 * ((np.cumsum(np.broadcast_to(f, N)) / SR + start) % 1) - 1
share = lambda a, b: np.clip((t - a) / (b - a), 0, 1)
peak = lambda x: x / np.abs(x).max()
fit = lambda f: round(f * T) / T               # the nearest note that fits the loop, so the seam is silent
LOW = fit(36.75)                               # the note everything stands on


def shape(x, curve):
    """Keeps more or less of each pitch."""
    return np.fft.irfft(np.fft.rfft(x) * curve, N)


def below(f):
    return 1 / (1 + (HZ / f) ** 4)


def band(f, wide):
    return np.exp(-(np.log2(np.maximum(HZ, 1) / f) / wide) ** 2)


def room(x, long, wet, seed=90):
    """The space around a sound."""
    x = np.broadcast_to(x, (2, N))
    ring = np.random.default_rng(seed).normal(size=(2, N)) * np.exp(-3 * np.arange(N) / SR / long)
    ring /= np.sqrt((ring ** 2).sum(1, keepdims=True))
    return x + wet * np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ring) * below(5200), N)


def glass(at, notes, ring, seed=0):
    """Something hard is struck: many notes that do not belong together."""
    r, s = np.random.default_rng(seed), after(at)
    return sum(np.sin(2 * np.pi * f * s + 6 * r.random()) * np.exp(-s / (ring * (notes[0] / f) ** .6)) / (1 + .35 * i) for i, f in enumerate(notes)) * on(at)


def crackle(at, long, seed, every=.004, pitch=3600):
    r, x = np.random.default_rng(seed), np.zeros(N)
    when = np.cumsum(r.exponential(every, int(4 * long / every)))
    x[(np.round((at + when) * SR).astype(int)) % N] = r.normal(size=len(when)) * np.exp(-when / long)
    return peak(shape(x, band(pitch, 1.5)))


def dread(level):
    """The room it sits in: a dark note with two others rubbing against it. level = how loud at every moment."""
    x = np.tanh(2.2 * (saw(LOW) + saw(fit(LOW + .5), .5) + .5 * saw(fit(LOW * 1.5 - .125), .2)))
    x = shape(x, below(230) + .60 * band(430, .6))
    return np.array([x, np.roll(x, 700)]) * level


def look(at):
    """It opens its eyes: a cluster of strings torn loose at once, and two cold points of light."""
    s, r = after(at), np.random.default_rng(41)
    notes = (311, 330, 349, 466, 494, 659, 698)
    x = sum(saw(f * (1 + .012 * np.exp(-s / .05)) * (1 + .004 * np.sin(2 * np.pi * (5 + r.random()) * t)), r.random()) for f in notes)
    x = shape(np.tanh(x * .5), band(1100, 1.5)) * smooth(s / .012) * np.exp(-s / .24) * on(at)
    drum = np.sin(2 * np.pi * np.cumsum(96 + 150 * np.exp(-s / .018)) / SR) * np.exp(-s / .13) * on(at)
    out = np.array([x, np.roll(x, 260)]) * .62 + drum * .52 + burst(at, 1800, 9000, .03, 42) * .45
    points = np.zeros((2, N))
    k = np.arange(int(.5 * SR)) / SR
    for i, (d, side) in enumerate(((.13, -.7), (.17, .7))):
        drop(points, at + d, np.sin(2 * np.pi * (2794, 2960)[i] * k) * np.exp(-k / .12), side, .20)
    return room(out + points, .9, .28)


def clock(times):
    """Tick, tock. Two different sounds, one on each side, louder as time runs out."""
    out, k = np.zeros((2, N)), np.arange(int(.06 * SR)) / SR
    for i, at in enumerate(times):
        f = (1900, 1420)[i % 2]
        x = (np.sin(2 * np.pi * f * k) + .6 * np.sin(2 * np.pi * f * 2.63 * k)) * np.exp(-k / .006) + .5 * np.sin(2 * np.pi * 310 * k) * np.exp(-k / .014)
        drop(out, at, x, (-.45, .45)[i % 2], .15 + .16 * i / len(times))
    return room(out, .35, .22, 77)


def splinter(at, k):
    """The cube breaks. First a dry crack like thick ice, then the whole thing gives way."""
    s = after(at)
    if k == 0:
        x = crackle(at, .035, 50, .0015, 2600) * .85 + burst(at, 900, 7000, .012, 51) * .75 + np.sin(2 * np.pi * (170 * s + 3 * (1 - np.exp(-s / .02)))) * np.exp(-s / .055) * on(at) * .60
        return room(x + glass(at + .01, (1240, 2130, 3370), .05, 52) * .25, .4, .20, 91)
    rain = np.zeros((2, N))
    r, q = np.random.default_rng(55), np.arange(int(.2 * SR)) / SR
    for _ in range(38):
        v = r.random()
        drop(rain, at + .02 + .34 * v ** 1.5, np.sin(2 * np.pi * (1700 + 4200 * r.random()) * q) * np.exp(-q / (.012 + .03 * r.random())), r.uniform(-.9, .9), .13 * (1.15 - v))
    tear = sweep(300 + 3800 * np.exp(-s / .09), 56, .5) * np.exp(-s / .13) * on(at)
    x = crackle(at, .11, 57, .0022, 3400) * .70 + burst(at, 400, 9000, .030, 58) * .85 + tear * .5 + np.sin(2 * np.pi * np.cumsum(74 + 120 * np.exp(-s / .03)) / SR) * np.exp(-s / .12) * on(at) * .70
    return room(x + glass(at, (880, 1490, 2380, 3710), .16, 59) * .30 + rain, .8, .24, 92)


def leak(a, b):
    """The light that gets out: a thin electric whine."""
    u = share(a, b)
    x = (tone(1860 + 500 * u) + .7 * tone(1874 + 505 * u)) * (.5 + .5 * np.sin(2 * np.pi * np.cumsum(23 + 20 * u) / SR)) + noise(4000, 11000, 61) * .7
    return x * between(a, b, .08, .10) * .040


def ascend(a, places):
    """One glass note as each splinter takes its place, climbing around the head."""
    out, k = np.zeros((2, N)), np.arange(int(.9 * SR)) / SR
    for i, p in enumerate(places):
        f = 293.7 * 2 ** ((0, 1, 5, 7, 8, 12, 13, 17)[i] / 12)
        x = (np.sin(2 * np.pi * f * k) + .45 * np.sin(2 * np.pi * f * 2.76 * k) * np.exp(-k / .10) + .2 * np.sin(2 * np.pi * f * 5.4 * k) * np.exp(-k / .05)) * np.exp(-k / .30) * smooth(k / .004)
        drop(out, a + .045 * i, x, np.sin(p), .17)
    return room(out, 1.1, .35, 93)


def hoops(times, up, gain):
    """One soft whip of air for every slice, circling from side to side, each a little higher or lower than the last."""
    out, k, r = np.zeros((2, N)), np.arange(int(.30 * SR)) / SR, np.random.default_rng(65)
    for i, at in enumerate(times):
        v = i / max(len(times) - 1, 1)
        f = 190 * 2 ** (1.9 * (v if up else 1 - v))
        e = np.sin(np.pi * np.minimum(k / .24, 1)) ** 2
        hiss = np.convolve(r.normal(size=len(k)), np.hanning(int(SR / f / 5)) / (SR / f / 5) * 2, "same")
        x = hiss * e * .9 + np.sin(2 * np.pi * np.cumsum(f * (1 + .5 * k / .3)) / SR) * e * .32
        drop(out, at, x, .85 * np.sin(1.9 * i), gain * (.7 + .5 * v))
    return out


def braam(at, long):
    """2027. A wall of low brass that starts wide open and closes slowly. The grit above 250 Hz is what a phone can play."""
    s, r = after(at), np.random.default_rng(71)
    x = sum(saw(LOW * m * 2 ** (c / 1200), r.random()) * g for m, g in ((1, 1.), (2, 1.), (3, .55), (4, .60), (6, .30), (8, .28)) for c in (-11, -3, 5, 12))
    x = np.tanh(2.4 * x / np.abs(x).max() * 2)
    soft, mid, hard = (peak(shape(x, below(f))) for f in (320, 1300, 6500))
    grit = peak(shape(x, band(720, 1.0)))
    x = soft * .34 + grit * .80 * np.exp(-s / .60) + mid * .40 * np.exp(-s / .55) + hard * .70 * np.exp(-s / .16)
    ring = glass(at, (587, 881, 1319, 1976, 2960), .9, 72) * .11
    return room((x * np.exp(-s / long) + ring) * smooth(s / .004) * on(at), 1.6, .30, 94)


def glitch(at, long):
    """The picture tears for a moment, so the sound does too."""
    x = np.sign(tone(np.full(N, 1180.))) * np.sign(np.sin(2 * np.pi * 61 * t)) + noise(2000, 8000, 81)
    return x * ((t > at) & (t < at + long)) * .10


def neon(at, long, k):
    """A bad light tries to come on: a spark, a dirty hum, and one note from a music box that is slightly out of tune."""
    s, lit = after(at), (t >= at) & (t < at + long)
    hum = np.tanh(4 * (np.sin(2 * np.pi * (118, 97)[k] * t) + .6 * np.sin(2 * np.pi * (236, 291)[k] * t + 1))) * (.6 + .4 * np.abs(noise(30, 90, 86 + k)))
    x = shape(hum, below(3600)) * lit * .34 + crackle(at, .018, 87 + k, .0012, 4200) * .40 + burst(at + long - .004, 2500, 9000, .004, 89 + k) * .18
    box = sum(np.sin(2 * np.pi * f * s) * np.exp(-s / .11) for f in ((1319,), (1245, 1397))[k]) * on(at) * .13
    return room(x + box, .7, .26, 96 + k)


def shut(at):
    """The cube is whole again, and the eyes close."""
    s = after(at)
    return room(np.sin(2 * np.pi * np.cumsum(88 + 90 * np.exp(-s / .015)) / SR) * np.exp(-s / .07) * on(at) * .42 + glass(at, (980, 1730), .022, 83) * .22 + burst(at, 1200, 6000, .010, 84) * .22, .5, .2, 95)
