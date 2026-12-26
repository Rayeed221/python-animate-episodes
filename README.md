# python.animate

The code behind the **python.animate** videos: 24-second ASCII-art animations made with plain Python and NumPy, with original music synthesised in Python.

Each file in [`episodes/`](episodes/) is one video. It is the same code you see scrolling in that video.

## Run one yourself

You need Python 3, [FFmpeg](https://ffmpeg.org/) and the DejaVu Sans Mono fonts. The engine looks for the fonts in `/usr/share/fonts/truetype/dejavu/` (the usual place on Linux); on Windows or macOS, change that path in `engine.py`.

```bash
pip install numpy scipy opencv-python pillow pygments
python engine.py episodes/ep07_donut.py --out out/donut.mp4
```

Some episodes use a different renderer (the line `STYLE` or `PITCH` near the top of the file tells you):

```bash
python tools/dots.py episodes/ep37_nighttrain.py --out out/train.mp4        # ep 37: glowing dots (PITCH = 8)
python tools/ascii_scene.py episodes/epNN_x.py --out out/scene.mp4          # STYLE = "scene": full-colour ASCII scenes
```

Start your own scene from [`episodes/_template_scene.py`](episodes/_template_scene.py).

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
| 27 | ASCII Murmuration | [ep27_murmuration.py](episodes/ep27_murmuration.py) | [YouTube](https://youtu.be/-VY6-iZhPXY) |
| 28 | ASCII Singing Plate | [ep28_sandplate.py](episodes/ep28_sandplate.py) | [YouTube](https://youtu.be/cbsY3GkDaaA) |
| 29 | ASCII Comet | [ep29_comet.py](episodes/ep29_comet.py) | [YouTube](https://youtu.be/xtk6T9OisZY) |
| 30 | ASCII Galton Board | [ep30_galton.py](episodes/ep30_galton.py) | [YouTube](https://youtu.be/RLH5EXCVyzg) |
| 31 | ASCII Whirlpool | [ep31_whirlpool.py](episodes/ep31_whirlpool.py) | [YouTube](https://youtu.be/vAYa9yvFPfc) |
| 32 | ASCII Ant Trail | [ep32_ants.py](episodes/ep32_ants.py) | [YouTube](https://youtu.be/8w8TOg5SrWw) |
| 33 | ASCII Pendulum Wave | [ep33_pendwave.py](episodes/ep33_pendwave.py) | [YouTube](https://youtu.be/kBm2Mipunm0) |
| 34 | ASCII Spider Web | [ep34_spiderweb.py](episodes/ep34_spiderweb.py) | [YouTube](https://youtu.be/rPZAYUms6OU) |
| 35 | ASCII Darts for Pi | [ep35_darts.py](episodes/ep35_darts.py) | [YouTube](https://youtu.be/U2_MDabpBGc) |
| 36 | ASCII Iron Filings | [ep36_filings.py](episodes/ep36_filings.py) | [YouTube](https://youtu.be/inV4ntz6SKY) |
| 37 | Night Train, Dot by Dot | [ep37_nighttrain.py](episodes/ep37_nighttrain.py) | [YouTube](https://youtu.be/0ugQX2ovw1A) |
| 38 | Snowy Cabin Night | [ep38_cabin.py](episodes/ep38_cabin.py) | [YouTube](https://youtu.be/oIuOu1N9V08) |
| 39 | Snowman Builds Himself | [ep39_snowman.py](episodes/ep39_snowman.py) | [YouTube](https://youtu.be/1gk5HNubO98) |
| 40 | Rainy Study Desk | [ep40_rainydesk.py](episodes/ep40_rainydesk.py) | [YouTube](https://youtu.be/OlTkfbLE4IM) |
| 41 | ASCII Rooftop Telescope | [ep41_telescope.py](episodes/ep41_telescope.py) | [YouTube](https://youtu.be/oyeTeoNqgaY) |
| 42 | ASCII Balloons at Sunrise | [ep42_balloons.py](episodes/ep42_balloons.py) | [YouTube](https://youtu.be/vyHySCYs9mM) |
| 43 | ASCII Tree Lighting | [ep43_treelighting.py](episodes/ep43_treelighting.py) | [YouTube](https://youtu.be/lWkSLCX7Dts) |
| 44 | Why penguins take turns in the cold 🐧 | [ep44_penguins.py](episodes/ep44_penguins.py) | [YouTube](https://youtu.be/0QEnaEAMOv4) |
| 45 | ASCII Volcano at Night (long-form walkthrough) | [ep45_volcano.py](episodes/ep45_volcano.py) | [YouTube](https://youtu.be/Q9WYwNc93PM) |
| 46 | Why the Geminids come from an asteroid ☄️ | [ep46_geminids.py](episodes/ep46_geminids.py) | [YouTube](https://youtu.be/7sAsMbsvMCM) |
| 47 | Why fog lifts when the sun comes up 🌫️ | [ep47_fogvillage.py](episodes/ep47_fogvillage.py) | [YouTube](https://youtu.be/jsSqw4oYKYE) |
| 48 | Why lakes freeze from the top down ❄️ | [ep48_frozenlake.py](episodes/ep48_frozenlake.py) | [YouTube](https://youtu.be/ofMgltODn4s) |
| 49 | ASCII Potter's Wheel 🏺 | [ep49_potterswheel.py](episodes/ep49_potterswheel.py) | [YouTube](https://youtu.be/lT9G-5cCYmc) |
| 50 | ASCII Tea Stall at Night ☕ | [ep50_teastall.py](episodes/ep50_teastall.py) | [YouTube](https://youtu.be/LI8mw7Buiqc) |
| 51 | Six seasons on one riverbank 🌾 | [ep51_sixseasons.py](episodes/ep51_sixseasons.py) | [YouTube](https://youtu.be/fg_2Y2Rh_hQ) |
| 52 | Dhaka lights up red and green for Victory Day 🇧🇩 | [ep52_victoryday.py](episodes/ep52_victoryday.py) | [YouTube](https://youtu.be/-gXLbW9mF7k) |
| 53 | a dream walk home through bamboo, in ASCII 🌙 | [ep53_dreamwalk.py](episodes/ep53_dreamwalk.py) | [YouTube](https://youtu.be/z1OI7lfjClE) |
| 54 | Seven walls rise at dawn for Victory Day 🇧🇩 | [ep54_smritisoudho.py](episodes/ep54_smritisoudho.py) | [YouTube](https://youtu.be/l4so8dVn4Y0) |
| 55 | A dawn walk along a misty forest stream 🌲 | [ep55_foreststream.py](episodes/ep55_foreststream.py) | [YouTube](https://youtu.be/-uOGibeGyNc) |
| 56 | A whole Christmas room inside one bauble 🎄 | [ep56_bauble.py](episodes/ep56_bauble.py) | [YouTube](https://youtu.be/DFAuKp5MaCE) |
| 57 | One breath before the draw ⚔️ | [ep57_samurai.py](episodes/ep57_samurai.py) | [YouTube](https://youtu.be/9lgrk8GGu1s) |
| 58 | Why only the red signs are real neon 🌃 | [ep58_neonalley.py](episodes/ep58_neonalley.py) | [YouTube](https://youtu.be/Yrc-nwEeAEw) |
