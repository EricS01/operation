# Operation

The Locked In Alien opens its cube and shows you 2027. It is made of about 180,000 specks of dust that come apart in hoops, drain into a spiral, and come back as a grin with the year for teeth. A 9 second video that loops, with sound, in plain Python.

![A long-headed alien made of dust opens a cube, falls apart into a spiral, and comes back as the number 2027](docs/preview.gif)

**[See it on my site](https://ericsamuel.dev/operation)**

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reel.py --draft           # half size, about a minute
python reel.py                   # full 1080x1920 video with sound, plus a cover
python reel.py --look            # just the alien, from three sides
```

Everything lands in `out/`.

## How it works

- **The alien** is a few solid shapes covered in points. The points sit in rings, so it looks like a laser scanner is sweeping over it. The cube is eight splinters that fit together exactly.
- **The movement** is a list of short functions in `scene.py`, one per beat. They run in order, and each one says where the dust should go.
- **The dust** never flies at random. Every speck has a planned place in each shape: a ray of light, a hoop, a spiral arm, a tooth, a number. It chases that place like it is on a spring.
- **The grin** uses the same places as the big 2027, bent until they fill a mouth. That is why the teeth can burst straight into the numbers.
- **The boxes** are the real positions of 84 tracked points, with their distance from the camera. The dotted lines show where each one goes next.
- **The code on screen** is the real source with real line numbers. Every letter has its own alien sign, and it all turns readable when the year lands.
- **The sound** is math too, built like a film trailer: a loud first look, a clock that speeds up, silence, and one big hit.

| File | What it does |
|---|---|
| `subject.py` | The alien and its cube: parts, poses and tracked points |
| `scene.py` | What happens, the camera and the sound cues |
| `engine.py` | The physics |
| `draw.py` | Dust, boxes, wires, radar and the code panel |
| `sound.py`, `voices.py` | The sounds, and the ones made just for this video |
| `kit.py` | Shapes and small helpers |
| `reel.py`, `check.py` | Runs it all, writes the video and measures it |

To make it yours, change the times in `BEATS` in `scene.py`, or draw another number in `YEAR`.

---

Made by [Eric Samuel](https://ericsamuel.dev). If you like it, a star would make my day.

The Locked In Alien meme was started by [@breachextract](https://www.tiktok.com/@breachextract). This alien is my own design and is not connected to them. The code-wired-to-the-picture look is inspired by [@terneinchernaja](https://www.instagram.com/reel/DhksokquSJ3/). All code here is original and under the MIT License.
