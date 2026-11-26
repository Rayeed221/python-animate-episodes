# python.animate

The code behind the **python.animate** videos: 24-second ASCII-art animations made with plain Python and NumPy, with original music synthesised in Python.

Each file in [`episodes/`](episodes/) is one video. It is the same code you see scrolling in that video.

## Run one yourself

You need Python 3, [FFmpeg](https://ffmpeg.org/) and the DejaVu Sans Mono fonts. The engine looks for the fonts in `/usr/share/fonts/truetype/dejavu/` (the usual place on Linux); on Windows or macOS, change that path in `engine.py`.

```bash
pip install numpy scipy opencv-python pillow pygments
python engine.py episodes/ep07_donut.py --out out/donut.mp4
```

Quick looks:

```bash
python engine.py episodes/ep07_donut.py --out out/still.png --still 8     # one frame at 8 s
python engine.py episodes/ep07_donut.py --out out/short.mp4 --seconds 3   # first 3 s
```

## Episodes

| # | Episode | Code | Watch |
|---|---------|------|-------|
| 1 | ASCII Rose | [ep01_rose.py](episodes/ep01_rose.py) | - |
| 2 | ASCII Galaxy | [ep02_galaxy.py](episodes/ep02_galaxy.py) | - |
| 3 | ASCII Heart | [ep03_heart.py](episodes/ep03_heart.py) | - |
| 4 | ASCII DNA | [ep04_dna.py](episodes/ep04_dna.py) | - |
| 5 | ASCII Lorenz | [ep05_lorenz.py](episodes/ep05_lorenz.py) | - |
| 6 | ASCII Black Hole | [ep06_blackhole.py](episodes/ep06_blackhole.py) | [YouTube](https://youtu.be/fHyhClOyDyM) |
| 7 | ASCII Donut | [ep07_donut.py](episodes/ep07_donut.py) | [YouTube](https://youtu.be/oCdUCa74WMU) |
| 8 | ASCII Ocean | [ep08_ocean.py](episodes/ep08_ocean.py) | [YouTube](https://youtu.be/iaKQdw7y6ck) |
| 9 | ASCII Epicycles | [ep09_epicycles.py](episodes/ep09_epicycles.py) | [YouTube](https://youtu.be/1hH_rAc6cdg) |
| 10 | ASCII Double Pendulum | [ep10_pendulum.py](episodes/ep10_pendulum.py) | [YouTube](https://youtu.be/-WMK3hqfHoI) |
| 11 | ASCII Fractal Tree | [ep11_tree.py](episodes/ep11_tree.py) | [YouTube](https://youtu.be/ppWL3VVPuDQ) |
| 12 | ASCII Inner Solar System | [ep12_planets.py](episodes/ep12_planets.py) | [YouTube](https://youtu.be/dz5qhMuZxqQ) |
| 13 | ASCII Mandelbrot Zoom | [ep13_mandelbrot.py](episodes/ep13_mandelbrot.py) | [YouTube](https://youtu.be/xkB0Trpd9XA) |
| 14 | ASCII Fireworks | [ep14_fireworks.py](episodes/ep14_fireworks.py) | [YouTube](https://youtu.be/SwN9ePf8C60) |
| 15 | ASCII Moon Phases | [ep15_moon.py](episodes/ep15_moon.py) | [YouTube](https://youtu.be/eXsbspNk2pc) |
| 16 | ASCII Campfire | [ep16_campfire.py](episodes/ep16_campfire.py) | [YouTube](https://youtu.be/JcVLCp_K40E) |
| 17 | ASCII Butterfly | [ep17_butterfly.py](episodes/ep17_butterfly.py) | [YouTube](https://youtu.be/6MkEhLJd8zM) |
| 18 | ASCII Saturn | [ep18_saturn.py](episodes/ep18_saturn.py) | [YouTube](https://youtu.be/lKIyIJ_kYfo) |
| 19 | ASCII Snowflake | [ep19_snowflake.py](episodes/ep19_snowflake.py) | [YouTube](https://youtu.be/rmKh8mqFpAk) |
| 20 | ASCII Total Eclipse | [ep20_eclipse.py](episodes/ep20_eclipse.py) | [YouTube](https://youtu.be/doiYEiydVAQ) |
| 21 | ASCII Ripples | [ep21_ripples.py](episodes/ep21_ripples.py) | [YouTube](https://youtu.be/GqoIVJy6iX4) |
| 22 | ASCII Sunflower | [ep22_sunflower.py](episodes/ep22_sunflower.py) | [YouTube](https://youtu.be/gZyQt9_Ey1s) |
| 23 | ASCII Lightning | [ep23_lightning.py](episodes/ep23_lightning.py) | [YouTube](https://youtu.be/plAOYQa0iJ8) |
| 24 | ASCII Mars | [ep24_mars.py](episodes/ep24_mars.py) | [YouTube](https://youtu.be/mPWW7rBpcAk) |
| 25 | ASCII Jellyfish | [ep25_jellyfish.py](episodes/ep25_jellyfish.py) | [YouTube](https://youtu.be/mxEIOOH6eFk) |
| 26 | ASCII Aurora | [ep26_aurora.py](episodes/ep26_aurora.py) | [YouTube](https://youtu.be/8v054ggfMZ4) |
