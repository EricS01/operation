"""The thing in the video: a long-headed alien holding a cube that is already broken, it just has not opened yet.

    python reel.py --look        shows every pose from three sides in a few seconds, before any physics
"""
import numpy as np
from kit import Thing, ball, box, cut, join, rod, rot, unit

CUBE, HALF = np.array([0, -.485, .46]), .185                    # where the cube is, and half its width
FACE = np.array([0, .44, -.02])                                # the shards circle this point


def egg(p, at, size, roll=0.):
    """A ball with three different radii."""
    q = (p - np.array(at, np.float32)) @ rot(0, 0, roll).astype(np.float32)
    return (np.linalg.norm(q / np.array(size, np.float32), axis=1) - 1) * min(size)


def both(p):
    """The same point on the right side, so anything built once appears twice."""
    return np.abs(p) * [1, 0, 0] + p * [0, 1, 1]


def skull(p):
    m = both(p).astype(np.float32)
    dome = join(egg(p, (0, .67, -.075), (.126, .300, .175)), rod(p, (0, .62, -.02), (0, .36, .012), .116, .104), k=.03)
    jaw = rod(p, (0, .38, .020), (0, .075, .070), .096, .034)
    cheek = rod(m, (.092, .365, .050), (.026, .13, .082), .030, .016)
    brow = rod(m, (.014, .478, .108), (.112, .545, .035), .026, .018)
    nose = rod(p, (0, .44, .108), (0, .245, .128), .013, .020)
    d = join(dome, jaw, cheek, brow, nose, k=.014)
    return np.maximum(d, -egg(m, (.108, .235, .085), (.040, .095, .060), -14))         # hollow cheeks


def socket(p, grow=0.):
    return egg(both(p).astype(np.float32), (.060, .415, .118), (.046 + grow, .068 + grow, .085 + grow), -28)


def head(p):
    m = both(p).astype(np.float32)
    d = cut(skull(p), socket(p))
    d = cut(d, egg(m, (.017, .218, .160), (.0125, .034, .045), 16))                    # nostrils
    return cut(d, box(p, (0, .128, .125), (.040, .0125, .06), .003))                   # a mouth that says nothing


def lids(p):
    return np.maximum(skull(p) + .002, socket(p, -.003))


def glint(p):
    return ball(both(p), (.060, .412, .070), .010)


def body(p):
    m = both(p).astype(np.float32)
    neck = join(rod(p, (0, .20, -.045), (0, -.34, -.05), .050, .066), rod(m, (.044, .10, -.02), (.018, -.33, .022), .012, .016), k=.012)
    slope = rod(m, (.03, -.24, -.06), (.36, -.43, -.05), .050, .072)
    bone = rod(m, (.03, -.345, .035), (.33, -.385, .020), .017, .015)
    chest = np.maximum(egg(p, (0, -.68, -.06), (.31, .42, .155)), -1.02 - p[:, 1])
    ribs = np.maximum(-.012 * np.cos((p[:, 1] + .18 * m[:, 0] + .46) * 2 * np.pi / .085), 0) * (p[:, 1] < -.46)
    return join(neck, slope, bone, chest + ribs, k=.022)


def arm(p):
    upper = rod(p, (.385, -.455, -.04), (.475, -.86, .06), .054, .036)
    lower = rod(p, (.475, -.86, .06), (.235, -.785, .40), .038, .024)
    palm = egg(p, (.185, -.765, .455), (.060, .030, .055), 20)
    d = join(upper, lower, palm, k=.018)
    for base, knee, tip in FINGERS:
        d = join(d, rod(p, base, knee, .0165, .0145), rod(p, knee, tip, .0145, .0085), k=.007)
    return d


FINGERS = [((.215, -.765, .425), (.275, -.655, .455), (.225, -.500, .500)), ((.205, -.770, .480), (.262, -.690, .570), (.200, -.555, .635)),
           ((.170, -.775, .505), (.185, -.735, .630), (.125, -.625, .690)), ((.140, -.770, .480), (.070, -.745, .600), (.045, -.700, .690))]


def right(p):
    return arm(p)


def left(p):
    return arm((p * [-1, 1, 1]).astype(np.float32))


# ---------------------------------------------------------------- the cube: eight splinters that fit together

SEEDS = np.array([[x, y, z] for y in (-1, 1) for x in (-1, 1) for z in (1, -1)]) * .090 + np.random.default_rng(12).normal(0, .030, (8, 3))
MIDDLE = SEEDS * .85 + CUBE


def shard(i):
    def fn(p):
        q = p - CUBE.astype(np.float32)
        d = box(q, (0, 0, 0), (HALF,) * 3, .006)
        for j in range(8):
            if j != i:
                d = np.maximum(d, (q - ((SEEDS[i] + SEEDS[j]) / 2).astype(np.float32)) @ unit(SEEDS[j] - SEEDS[i]).astype(np.float32) + .0035)
        return d
    return fn


def core(p):
    return ball(p, CUBE, .050)


def crack(far, spin):
    """Every splinter moves out from the middle and turns a little."""
    r = np.random.default_rng(4).normal(0, 1, (8, 3))
    return {f"shard_{i}": dict(turn=tuple(r[i] * spin), move=tuple(SEEDS[i] * far)) for i in range(8)}


def around(turn, reach, spin):
    """The splinters stand in a ring around the head, like a halo."""
    r, out = np.random.default_rng(4).normal(0, 1, (8, 3)), {}
    slot = np.argsort(np.argsort(np.arctan2(SEEDS[:, 1], SEEDS[:, 0]) + .001 * np.arange(8)))
    for i in range(8):
        a = 2 * np.pi * (slot[i] / 8 - .4375) + np.radians(turn)
        to = FACE + reach * np.array([np.cos(a), np.sin(a), 0])
        out[f"shard_{i}"] = dict(turn=tuple(r[i] * spin), move=tuple(to - MIDDLE[i]), size=.92)
    return out


def pose(nod=0., tilt=0., eyes=1., arms=0., light=.4, lift=0., **shards):
    return {"skull": dict(turn=(0, nod, tilt), move=(0, 0, 0)), "lids": dict(turn=(0, nod, tilt), move=(0, .03 * eyes, -.16 * eyes)),
            "glint": dict(turn=(0, nod, tilt), size=max(eyes, .01)), "right": dict(turn=(arms, 0, -.5 * arms)), "left": dict(turn=(-arms, 0, .5 * arms)),
            "core": dict(size=light, move=(0, lift, 0)), **shards}


THING = Thing(
    name="alien",
    parts={"body": body, "skull": head, "lids": lids, "glint": glint, "right": right, "left": left, "core": core, **{f"shard_{i}": shard(i) for i in range(8)}},
    pivots={**{k: (0, .13, -.05) for k in ("skull", "lids", "glint")}, "right": (.385, -.455, -.04), "left": (-.385, -.455, -.04), "core": CUBE, **{f"shard_{i}": MIDDLE[i] for i in range(8)}},
    poses={
        "bowed": pose(nod=24, eyes=0.),                                     # the video starts and ends here
        "awake": pose(nod=-3),
        "cracked": pose(nod=2, tilt=4, light=1.0, **crack(.32, 5)),
        "broken": pose(nod=6, tilt=-3, light=1.5, **crack(.85, 15)),
        "crowned": pose(nod=-6, arms=20, light=1.7, **around(0, .47, 40)),
        "turning": pose(nod=-4, arms=26, light=1.4, **around(45, .50, 90)),
    },
    joints={
        **{f"shard_{i}": (f"shard_{i}", tuple(MIDDLE[i])) for i in range(8)},
        "hand_l": ("left", (-.185, -.765, .455)), "hand_r": ("right", (.185, -.765, .455)), "elbow_l": ("left", (-.475, -.86, .06)), "elbow_r": ("right", (.475, -.86, .06)),
        "shoulder_l": ("body", (-.385, -.44, -.04)), "shoulder_r": ("body", (.385, -.44, -.04)), "throat": ("body", (0, -.30, .02)),
        "chin": ("skull", (0, .06, .085)), "eye_l": ("skull", (-.060, .415, .10)), "eye_r": ("skull", (.060, .415, .10)), "crown": ("skull", (0, .96, -.075)),
    },
    groups={"cube": [f"shard_{i}" for i in range(8)], "head": ["chin", "eye_l", "eye_r", "crown"], "arm_l": ["shoulder_l", "elbow_l", "hand_l"], "arm_r": ["shoulder_r", "elbow_r", "hand_r"]},
    bones=[("throat", "chin"), ("chin", "eye_l"), ("chin", "eye_r"), ("eye_l", "crown"), ("eye_r", "crown"), ("throat", "shoulder_l"), ("throat", "shoulder_r"),
           ("shoulder_l", "elbow_l"), ("shoulder_r", "elbow_r"), ("elbow_l", "hand_l"), ("elbow_r", "hand_r")],
    bright={"glint": 5., "core": 2.2, "body": .40, "right": 1.2, "left": 1.2, **{f"shard_{i}": 1.9 for i in range(8)}},
    points=420_000, gap=.0112,
)

# The camera comes close to the head, so it gets the most specks. What nobody sees (backs, the inside of the cube) gets few.
_part = np.array(THING.parts)[THING._own]
_share = np.select([np.isin(_part, ["skull", "lids", "glint", "core"]), np.isin(_part, ["left", "right"]), _part == "body"], [1., .50, .30], .30)
_share = _share * np.where((_part == "body") & (THING._up[:, 2] < -.1), .3, 1)
_keep = np.random.default_rng(3).random(THING.n) < _share * 1.0
THING._own, THING._p, THING._up, THING._seen, THING.order = (x[_keep] for x in (THING._own, THING._p, THING._up, THING._seen, THING.order))
THING.n = len(THING._p)

_part = np.array(THING.parts)[THING._own]
_deep = (_part == "skull") & (skull(THING._p) < -.006)                      # the inside of the eyes, nostrils and mouth stays black
THING._seen[_deep] *= .05
THING.loose = _part == "core"                                               # the light in the cube has the color of the dust
THING.team = np.where(THING.loose, 0, -1)
THING.order[np.char.startswith(_part, "shard") | THING.loose] *= .3         # the cube comes back first, and the alien grows around it
