"""It already knows. Each beat is one short function, and the video shows these exact lines while they run.

    wait     the alien sits with its head down and its eyes shut, holding a cube
    stare    it looks up, straight at you
    crack    the cube breaks in two jerks, and light gets out
    halo     the splinters rise and take their places around its head
    peel     it comes apart from the cube up, hoop by hoop, into a disc. The face goes last and never looks away
    spiral   the disc turns to face you and drains into the hole in its middle
    hush     two eyes in the dark. No sound at all
    flicker  a face flashes on around them, twice, like a bad light. The second time it is smiling
    grin     it stays, and its teeth are the year. No sound at all
    strike   the teeth burst out of the mouth: 2027
    unwind   the numbers come off and wind back into the cube, then the alien around it

w.goal is a planned place for every speck. w.stay(.9) keeps 90% of the dust on the alien.
"""
import numpy as np
from kit import circle as disc, keys, mix, rot, smooth, spread, steps

T, FPS = 8.9, 30
BEATS = {"wait": 0., "stare": .45, "crack": 1.10, "halo": 1.95, "peel": 2.75, "spiral": 4.10, "hush": 5.22,
         "flicker": 5.50, "grin": 5.97, "strike": 6.50, "unwind": 7.40, "home": 8.62}
HITS = ("crack", "halo", "strike")
JERK = .40                                     # when the cube breaks for the second time, counted from crack
HOLE = np.array([0, .05, .25])                  # the middle of the spiral


def wait(w, u):
    w.hold = True


def stare(w, u):
    w.hold = True
    w.pose = mix("bowed", "awake", u / .16)


def crack(w, u):
    w.stay(.86)
    w.pose = mix("awake", "cracked", u / .05)
    if u > JERK:
        w.pose = mix("cracked", "broken", (u - JERK) / .06)
    w.goal = light(w, u)


def halo(w, u):
    w.stay(.86)
    w.pose = mix("broken", "crowned", u / .34)
    if u > .40:
        w.pose = mix("crowned", "turning", (u - .40) / .55)
    w.goal = crown(w, u)


def peel(w, u):
    w.pose = "turning"
    if w.first:
        w.level, w.slice = sliced(w, w.skin)
    gone = smooth((u - leaving(w)) / .04)
    w.grip = (w.r[:, :1] < .86) * (1 - gone)
    w.pull = 1 - w.grip
    w.goal = hoops(w, u)


def spiral(w, u):
    w.goal = drain(w, u)


def hush(w, u):
    w.dot = True
    w.core = eyes(w)


def flicker(w, u):
    w.dot = True
    w.core = eyes(w)
    if u < .098:
        w.core = face(w, 0.)
    if .232 < u < .331:
        w.core = face(w, .7)


def grin(w, u):
    w.dot = True
    w.core = face(w, .9 + .3 * smooth(u / .53))
    if .198 < u < .232:
        w.core[:, 0] += .07 * np.sin(31 * steps(w.core[:, 1], 12))


def strike(w, u):
    w.named = False
    w.goal = year(w) * (1 + .5 * np.exp(-u / .05))
    if .36 < u < .42 or .50 < u < .53:
        w.goal[:, 0] += .10 * np.sin(40 * steps(w.goal[:, 1], 14))
    ring = w.r[:, 3] < .11
    w.goal[ring] = circle(w, u)[ring]


def unwind(w, u):
    if w.first:
        w.start = w.here().astype(float)
        w.level, w.slice = steps(w.home[:, 1:2] / 1.9 + .56, 22) * 1.9 - 1.064, None
    left = landing(w) - w.t
    w.grip = 1 - smooth(left / .10)
    w.pull = 1 - w.grip
    w.goal = tighten(w, u, 1 - left / .42)


def home(w, u):
    w.grip = 1.0
    w.settle = smooth(u / .20)


# ---------------------------------------------------------------- the shapes, put in their places

def light(w, u):
    """Straight rays out of the cracks. The second jerk throws them further."""
    way = spread(40)[(w.r[:, 3] * 39.99).astype(int)]
    far = .50 * smooth(u / .06) + .65 * smooth((u - JERK) / .07)
    return w.at("hand_l", "hand_r") + [0, .26, 0] + way * (.06 + far * np.mod(w.r[:, 2] + 1.6 * u, 1))[:, None]


def crown(w, u):
    """The rays bend into two thin rings behind the head, turning against each other."""
    inner = w.r[:, 2] < .5
    a = 2 * np.pi * steps(w.r[:, 3], 60) + np.where(inner, 2.6, -1.7) * u
    r = np.where(inner, .36, .60) + .01 * w.r[:, 1]
    ring = np.stack([r * np.cos(a), r * np.sin(a), 0 * a - .12], 1)
    return light(w, .85) * (1 - smooth(u / .3)) + (w.at("eye_l", "eye_r") + ring) * smooth(u / .3)


def sliced(w, at):
    """Cuts the alien into flat slices. Returns the height of each speck's slice, and when it goes: the eyes last."""
    y, eye = steps(at[:, 1:2] / 1.9 + .56, 22) * 1.9 - 1.064, w.at("eye_l", "eye_r")[1]
    far = np.where(y > eye, (y - eye) / .72, (eye - y) / 1.35)
    return y, 1 - np.clip(far, 0, 1)


def leaving(w):
    return w.slice * 1.02


def saturn(w, t):
    """One flat ring per slice, the first one outside. The closer to the middle, the faster they turn."""
    r = 1.10 - .92 * w.slice[:, 0] + .008 * w.r[:, 1]
    return r, 2 * np.pi * w.r[:, 3] - 1.15 * t / r ** .8, 0 * r


def arms(r, a):
    """The nearest place on one of three spiral arms, so a ring twists into them without anyone crossing the picture."""
    c, gap = a / 2.6, 2 * np.pi / 3 / 2.6
    return np.exp(c + gap * np.round((np.log(r) - c) / gap))


def tilt(t):
    """The disc lies flat around its neck, then stands up to face you."""
    return rot(0, keys(t, (BEATS["peel"], 14), (3.7, 20), (4.6, 78), (5.2, 86)), -12)


def middle(t):
    return np.array([0, keys(t, (BEATS["peel"], -.34), (3.6, -.30), (4.5, .05)), keys(t, (3.6, .0), (4.5, .25))])


def hoops(w, u):
    """Every slice opens into a flat hoop, and the hoop drops into the disc."""
    v = (u - leaving(w))[:, 0]
    wide, drop = smooth(v / .26), smooth((v - .12) / .36)[:, None]
    r, a, up = saturn(w, w.t)
    q = w.skin - middle(w.t)
    r0, a0 = np.hypot(q[:, 0], q[:, 2]), np.arctan2(q[:, 2], q[:, 0])
    a = a0 + (np.mod(a - a0 + np.pi, 2 * np.pi) - np.pi) * smooth(v / .5)
    hoop = middle(w.t) * [1, 0, 1] + disc(r0 + (r - r0) * wide, a, 0 * r, rot(0, 14, 0)) + w.level * [0, 1, 0]
    return hoop * (1 - drop) + (middle(w.t) + disc(r, a, up, tilt(w.t))) * drop


def drain(w, u):
    """The rings twist into three arms. The inner part goes first, speeds up, and never comes back."""
    if w.first:
        r, a, _ = saturn(w, w.t)
        w.ring = r, a, arms(r, a) * (1 + .10 * (w.r[:, 1] - .5))
    r, a, r2 = w.ring
    late = .50 * np.clip((r2 - .15) / .95, 0, 1)
    x = np.clip((u - late) / (1.10 - late), 0, 1)
    last = smooth((x - .75) / .25)[:, None]
    r = (r + (r2 - r) * smooth(u / .40)) * (1 - x ** 1.6)
    a = a - 1.15 * u / r2 ** .8 - 7 * x ** 2.2
    return middle(w.t) * (1 - last) + disc(r, a, 0 * r, tilt(w.t)) + eyes(w) * last


def eyes(w):
    """Two points in the dark, exactly where it was looking from."""
    side = np.where(w.r[:, 1:2] < .5, -1, 1)
    return HOLE + side * [.105, 0, 0] + [0, .06, 0]


# ---------------------------------------------------------------- the face, and 2027

def stroke(*parts):
    """A line made of straight pieces and arcs, as evenly spaced points."""
    q = np.concatenate(parts)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    k = np.linspace(0, d[-1], 200)
    return np.stack([np.interp(k, d, q[:, 0]), np.interp(k, d, q[:, 1])], 1), d[-1]


def bend(x, y, r, a, b):
    k = np.radians(np.linspace(a, b, 30))
    return np.stack([x + r * np.cos(k), y + r * np.sin(k)], 1)


TWO = stroke(bend(0, .095, .105, 165, -20), [[-.105, -.20], [.112, -.20]])
ZERO = stroke(bend(0, .095, .105, 0, 180), bend(0, -.095, .105, 180, 360), [[.105, .095]])
SEVEN = stroke([[-.110, .20], [.110, .20], [-.030, -.20]])
YEAR = [(TWO, -.555), (ZERO, -.185), (TWO, .185), (SEVEN, .555)]
THICK, DEEP = .034, .050


def year(w):
    """Every speck gets its place on one of the four numbers: along the line, across it, and in depth."""
    a = w.r[:, 2] * 3.9999
    which, along = a.astype(int), a % 1
    q = np.zeros((len(a), 3))
    for k, ((line, _), x) in enumerate(YEAR):
        on = which == k
        i = along[on] * 198.99
        lo, f = i.astype(int), (i % 1)[:, None]
        p, way = line[lo] * (1 - f) + line[lo + 1] * f, line[lo + 1] - line[lo]
        side = np.stack([-way[:, 1], way[:, 0]], 1) / np.linalg.norm(way, axis=1, keepdims=True)
        across = np.sin(np.pi * (steps(np.mod(w.r[on, 0] * 997, 1), 7) - .5)) * THICK
        q[on, :2] = (p + side * across[:, None]) * 1.2 + [x * 1.04, 0]
        q[on, 2] = (steps(w.r[on, 0], 3) - .5) * DEEP
    return HOLE + [0, .02, 0] + q


SIDE = np.array([[0, .72], [.13, .70], [.24, .62], [.315, .48], [.335, .34], [.305, .22], [.290, .155], [.325, .09], [.335, .01],
                 [.280, -.12], [.250, -.24], [.215, -.38], [.120, -.505], [0, -.545]])


def outline():
    """Half a head and its mirror image, smoothed into one closed line: a high skull, sharp cheekbones, hollow cheeks."""
    loop = np.concatenate([SIDE, SIDE[-2:0:-1] * [-1, 1]])
    n, j = len(loop), np.linspace(0, len(loop), 400)
    gap = (j[:, None] - np.arange(n) + n / 2) % n - n / 2
    soft = np.exp(-.5 * (gap / .50) ** 2)
    return stroke(soft @ loop / soft.sum(1, keepdims=True))[0]


HEAD = outline()


def lips(x, wide, tall):
    """The upper and the lower edge of the mouth. Both curl up far too high at the ends."""
    top = -.205 + 1.9 * x ** 2
    return top, top - tall * (1 - np.minimum(np.abs(x) / wide, 1) ** 5)


def face(w, open_):
    """Only an outline, two eyes and a smile. The numbers are bent until they fill the mouth like teeth."""
    q, deal, a = eyes(w), w.r[:, 3], w.r[:, 2]
    if w.lead:
        return q
    wide, tall = .23 + .05 * open_, .19 * open_
    edge, mouth, teeth = deal < .16, (deal >= .16) & (deal < .27), (deal >= .27) & (deal < .58) & (open_ > 0)
    k = a[edge] * 198.99
    lo, f = k.astype(int), (k % 1)[:, None]
    q[edge, :2] = HOLE[:2] + HEAD[lo] * (1 - f) + HEAD[lo + 1] * f
    x = (a * 2 - 1) * wide
    top, low = lips(x, wide, tall)
    q[mouth] = HOLE + np.stack([x, np.where(w.r[:, 1] < .5, top, low), 0 * x], 1)[mouth]
    big = year(w) - HOLE - [0, .02, 0]                                 # the same place on the same number as in the big 2027
    x = big[:, 0] * wide * 1.12
    top, low = lips(x, wide, tall)
    q[teeth] = HOLE + np.stack([x, low + (top - low) * (.5 + big[:, 1] / .56 * .80), 0 * x], 1)[teeth]
    q[edge | mouth | teeth] -= .8 * w.speck[edge | mouth | teeth]      # thin, sharp lines
    return q


def circle(w, u):
    """The shock of the hit: one thin ring that races out and stops around the numbers."""
    a = 2 * np.pi * w.r[:, 2] + .5 * u
    r = .92 * (1 - np.exp(-u / .07)) + .006 * w.r[:, 1]
    return HOLE + np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)


def landing(w):
    """When each slice is home: the hands and the cube first, the crown last."""
    return BEATS["unwind"] + .52 + .64 * np.clip(w.level / 1.9 + .56, 0, 1)


def tighten(w, u, s):
    """The way back is the way out in reverse: the numbers open into hoops, and the hoops close around the alien."""
    out = smooth((u - .10 * np.abs(w.level)) / .36)
    s = smooth(s)[:, 0]
    a1 = np.arctan2(w.home[:, 2], w.home[:, 0]) - 4.5 * (1 - s)
    r1 = np.hypot(w.home[:, 0], w.home[:, 2])
    wide = .62 + .22 * np.cos(9 * w.level[:, 0]) + .008 * w.r[:, 3]
    even = np.pi * (.5 - w.start[:, 0] / .92) - 7 * u ** 2          # the row of numbers rolls up into a ring
    a = even + (np.mod(a1 - even + np.pi, 2 * np.pi) - np.pi) * s
    hoop = np.stack([(wide + (r1 - wide) * s) * np.cos(a), w.level[:, 0], (wide + (r1 - wide) * s) * np.sin(a)], 1)
    hoop[:, 1] += (w.home[:, 1] - w.level[:, 0]) * s
    return w.start * (1 - out) + hoop * out


def stand(name, u):
    """Where the alien is: how it is turned, its position, its size. The first and last beat must match."""
    t = BEATS[name] + u if name != "home" else T
    k = lambda *v: keys(t, *zip((0, .45, .62, .84, 1.08, 1.95, 2.35, 2.75, 3.80, 4.2, 7.3), v))
    return rot(k(-12, -12, 0, 2, -10, -16, 0, 0, 4, 0, -12), k(6, 6, 0, 0, 8, 11, 0, 0, -3, 0, 6), k(3, 3, 0, 0, -2, -4, 0, 0, 0, 0, 3)), \
        np.array([0, k(-.02, -.02, -.46, -.50, -.01, .0, -.12, -.14, -.34, -.34, -.02), k(0, 0, .30, .42, .62, .72, 0, 0, .35, .35, 0)]), \
        k(1., 1., 1.25, 1.28, .86, .87, 1.0, 1.01, 1.18, 1.18, 1.)


# ================ LOOKS: nothing below this line reruns the physics, so camera and sound changes are quick ================

RUMBLE = ("spiral",)                           # the camera trembles
WIDE = False                                   # draw.py turns this on for the web clip
COVER = .80                                    # second to use for the cover
ICE, BONE = (.30, .78, 1.75), (.80, .95, 1.15)


def colors(t):
    """Free dust is ice blue or nearly white. The alien itself stays white."""
    p = keys(t, (BEATS["flicker"], 0.), (BEATS["grin"], .7), (BEATS["unwind"], .7), (BEATS["unwind"] + .5, 0.))
    return [np.array(ICE) * (1 - p) + np.array(BONE) * p, np.array(BONE)]


def cipher(t):
    """How much of the code is still written in its own alphabet. It all makes sense at once, when the year lands."""
    B = BEATS
    return keys(t, (0, .85), (B["stare"], .85), (B["crack"], .45), (B["peel"], .45), (B["spiral"] + .8, 1.), (B["strike"] - .001, 1.), (B["strike"] + .12, 0.),
                (B["unwind"] + .3, 0.), (T - .1, .85))


def camera(t):
    """Yaw, pitch and roll in degrees, and zoom. Everything has to end where it began."""
    yaw = keys(t, (1.10, 0), (1.9, 12), (2.4, 0), (3.6, -26), (4.5, 0), (6.50, 0), (6.51, -9), (7.4, 9), (8.0, -14), (8.7, 0))
    pitch = keys(t, (1.10, 0), (1.9, 5), (2.4, 0), (3.5, 10), (4.5, 0), (6.50, 0), (7.4, 3), (7.9, 10), (8.7, 0))
    roll = keys(t, (1.10, 0), (1.18, -3), (1.50, 0), (1.56, 4), (1.95, 0), (3.6, -6), (4.5, 0), (6.50, 0), (6.6, 2), (7.3, 0))
    zoom = keys(t, (0, 1.), (.45, 1.05), (.62, 1.18), (.84, 1.24), (1.08, .98), (1.95, 1.06), (2.05, 1.), (2.75, 1.03), (3.9, 1.12), (4.5, .98), (5.22, 1.16), (5.50, 1.20), (5.97, 1.20), (6.50, 1.32), (6.56, .92), (7.4, 1.0), (7.9, .92), (8.8, 1.))
    if WIDE:                                   # the wide picture is less tall, so the face needs more room
        zoom *= keys(t, (5.2, 1.), (5.5, .86), (6.49, .86), (6.56, 1.))
    return yaw, pitch, roll, zoom


def exposure(t):
    """How bright the picture is. Everything falls into one place, so it is turned down as it arrives."""
    return keys(t, (0, 1.), (.44, 1.), (.48, .30), (.58, .36), (.66, 1.), (.85, 1.), (.90, .36), (1.04, .36), (1.12, .42), (1.30, .8), (1.50, .8), (1.53, .55), (1.75, .9), (1.93, .9), (1.97, .40), (2.20, 1.), (4.0, 1.), (4.6, .8), (5.15, .5), (5.22, 1.), (5.49, 1.), (5.50, 2.4), (6.49, 2.4), (6.50, .60), (6.64, .85), (6.80, 1.55), (7.35, 1.55), (7.52, .8), (7.8, .8), (8.3, 1.))


SILENCE = [("hush", "flicker"), ("grin", "strike")]   # nothing at all plays between these, so the last hit lands


def sound(s):
    """Every sound and when it plays. s = sound.py. Use the times in BEATS, never typed seconds."""
    import voices as v
    B = BEATS
    ticks, gap = [B["wait"] + .06, B["wait"] + .27], .34
    at = B["halo"] + .10
    while at < B["hush"] - .05:                # a clock that runs faster and faster
        ticks.append(at)
        at, gap = at + gap, max(gap * .90, .055)
    level = np.interp(s.t, [0, B["stare"], B["crack"], B["peel"], B["hush"] - .02, B["hush"], B["strike"], B["unwind"], B["home"], T], [.11, .13, .15, .17, .34, 0, 0, .05, .11, .11])
    return [
        v.dread(level), v.clock(ticks), v.look(B["stare"] + .03) * .80, v.splinter(B["crack"], 0) * .62, v.splinter(B["crack"] + JERK, 1) * .35, v.leak(B["crack"] + .05, B["halo"] + .1),
        v.ascend(B["halo"] + .02, np.linspace(-2.6, 2.6, 8)) * .9, s.thud(B["halo"], 92, 60, .07, .30),
        v.hoops(B["peel"] + np.linspace(0, 1.0, 15), True, .30), s.rise(B["peel"] + .4, B["hush"], 74, 590, .080), s.pull(B["spiral"], B["hush"]) * .8,
        s.suck(B["hush"], .60, 220, 4200, 140, .26),
        v.neon(B["flicker"], .10, 0), v.neon(B["flicker"] + .233, .10, 1),
        s.hit(B["strike"], 1.35, 300) * .92, v.braam(B["strike"], .85) * 1.05, v.glitch(B["strike"] + .36, .06), v.glitch(B["strike"] + .50, .03),
        v.hoops(B["unwind"] + .40 + np.linspace(0, .64, 12), True, .22), s.regroup(B["unwind"] + .4, B["home"]) * .8, v.shut(B["home"] + .02),
    ]
