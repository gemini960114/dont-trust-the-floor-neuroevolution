# 🧠😈 Don't Trust The Floor — Neuroevolution Lab

> **Recommended Repo Name:** `dont-trust-the-floor-neuroevolution`  
> Watch an AI population evolve from scratch to beat all 5 deceptive troll levels of *Don't Trust The Floor* — featuring a **Python (`uv`) Neuroevolution engine**, a **Live 3D Neural Network Web Lab**, and an accompanying **Research Paper (PDF)**.

---

## 🌐 Live Showcase (GitHub Pages)

- **🧠 Live 3D Neuroevolution Lab:** [`neuro.html`](https://gemini960114.github.io/dont-trust-the-floor-neuroevolution/neuro.html)
- **🎮 Original Troll Platformer:** [`index.html`](https://gemini960114.github.io/dont-trust-the-floor-neuroevolution/)
- **📄 Research Paper (PDF):** [`Neuroevolution_Dont_Trust_The_Floor_Paper.pdf`](https://gemini960114.github.io/dont-trust-the-floor-neuroevolution/Neuroevolution_Dont_Trust_The_Floor_Paper.pdf)

---

## ✨ Features

1. **1:1 Python Physics Port (`src/dont_trust_the_floor/game_env.py`)**
   - Exact deterministic port of the HTML5 Canvas physics (`720×380`, `GRAVITY=0.52`, `JUMP_VEL=-9.6`, `COYOTE_FRAMES=6`) and all 5 troll mechanics:
     - **Level 1:** Dropping floor trap + runaway goal flag
     - **Level 2:** Pop-up hidden spikes
     - **Level 3:** Mid-level Left/Right control inversion (`x > 215`)
     - **Level 4:** Falling ceiling + left-edge screen wrap-around
     - **Level 5:** Dropping bridge + precision jump
2. **Neuroevolution Engine (`src/dont_trust_the_floor/neuroevolution.py`)**
   - `16 → 24 → 12 → 3` Multi-Layer Perceptron (`tanh` hidden layers, 747 trainable parameters)
   - Genetic Algorithm with Elitism, Tournament Selection (`k=4`), Uniform Crossover, Gaussian Mutation, and Random Immigrants
   - Solves all 5 levels in **~11.6 seconds** on CPU!
3. **Interactive 3D Web Visualizer (`neuro.html`)**
   - Split-screen dark-mode lab inspired by *NeuroMario*:
     - **Left (`THE GAME`):** Original game canvas + population ghosts + AI floor/spike/goal vision rays + live key indicators
     - **Right (`THE BRAIN`):** Interactive 3D-projected neural network (`drag to orbit`, `scroll to zoom`, `auto-orbit`, `weight cutoff` slider, excitatory/inhibitory color-coded edges)
     - **Bottom (`THE EVOLUTION`):** Real-time Best & Average fitness curve
4. **Academic Short Paper (`Neuroevolution_Dont_Trust_The_Floor_Paper.pdf`)**
   - Complete Traditional Chinese paper covering **Abstract, Introduction, Method, Result, and Discussion** with real per-generation training curves.

---

## 📊 Training Results (Python `uv`, `pop_size=80`)

| Level | Troll Mechanic | Solved Gen | Winners | Best Fitness | Clear Frames | Training Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Level 1** | Dropping floor + runaway flag | Gen 1 | 6 / 80 | 3400.0 | 143 (2.38s) | 0.34 s |
| **Level 2** | Pop-up hidden spikes | Gen 10 | 1 / 80 | 3388.0 | 186 (3.10s) | 2.70 s |
| **Level 3** | Control inversion (`x > 215`) | Gen 10 | 1 / 80 | 3152.0 | 274 (4.57s) | 3.59 s |
| **Level 4** | Falling ceiling + left wrap | Gen 1 | 27 / 80 | 4158.0 | 21 (0.35s) | 0.34 s |
| **Level 5** | Dropping bridge + final jump | Gen 17 | 1 / 80 | 3428.0 | 136 (2.27s) | 4.62 s |

---

## 🚀 Quick Start (`uv` + Python)

```bash
# 1. Sync dependencies (Python 3.12+, numpy, pygame)
uv sync

# 2. Watch live Neuroevolution in Pygame
uv run dont-trust-the-floor watch

# 3. Train all 5 levels headlessly (saves to models/)
uv run dont-trust-the-floor train

# 4. Watch the trained champions clear all 5 levels
uv run dont-trust-the-floor play
```

### Run the Web Lab Locally
```bash
python -m http.server 8765
# Open http://localhost:8765/neuro.html
```

---

## 📁 Project Structure

```text
├── index.html                                   # Original HTML5 Canvas troll platformer
├── neuro.html                                   # Live 3D Neuroevolution Web Lab
├── Neuroevolution_Dont_Trust_The_Floor_Paper.pdf# Research paper (Abstract..Discussion)
├── pyproject.toml                               # uv project configuration
├── models/                                      # Pre-trained level champions (.npz)
└── src/dont_trust_the_floor/
    ├── __init__.py                              # CLI (watch / train / play)
    ├── game_env.py                              # 1:1 game physics & 16-dim sensors
    ├── neuroevolution.py                        # MLP & Genetic Algorithm trainer
    └── visualizer.py                            # Pygame multi-agent & playback viewer
```

## 📜 License & Credits
- Original game *Don't Trust The Floor* by `chmy1985012` (MIT License)
- Neuroevolution AI, 3D Web Lab & Research Paper (`v0.1`)
