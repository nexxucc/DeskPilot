# DeskPilot

A voice-driven computer-use agent that looks, listens, thinks and acts at the same time.

Most computer-use agents work in steps: take a screenshot, wait for the model, act, repeat. DeskPilot runs those steps at once,
**with the same model**, to find out how much of the delay comes from the architecture.

| Live model, real desktop, spoken commands | End of speech to correct action, median | Success |
|---|---|---|
| Traditional loop | 1.94 s | 12 of 12 |
| The same loop, tuned | 1.46 s | 11 of 12 |
| **DeskPilot** | **1.01 s** | 11 of 12 |

The target was under one second. At the median it missed by 13 ms, and 5 of 11 timed runs were under it. The samples are small.
Method, limits and what did not work are in [FINDINGS.md](FINDINGS.md).

## How it works

```
 microphone ─► Listen ──► intent (versioned) ──┐
                                               ▼
 screen ─────► Observe ─► newest snapshot ─► Infer ─► commands ─► Execute ─► mouse, keyboard
                 ▲                                                   │
                 └───────────────── the screen reacts ◄──────────────┘
```

- **Observe** keeps only the newest frame and works out locally whether anything changed.
- **Listen** turns speech into text on the laptop. It notices "stop" and corrections while you are still talking.
- **Infer** calls the model as soon as two partial transcripts agree, often before you have finished.
- **Execute** finds the target again at the moment of the click. If it moved, the click follows it. If it has gone or is covered, nothing is clicked.

The model only says *what* to do, as one short command per line: `click e17`, `type e4 "London"`, `scroll down`, `done`.

## Requirements

- Linux with Hyprland and PipeWire, one screen. Developed and tested on Arch Linux only.
- A Chromium-based browser. Tested with Brave Origin; Brave and Chromium are also looked for.
- A [Groq](https://console.groq.com) API key. The free plan is enough to try it.

## Setup

```bash
sudo pacman -S --needed base-devel git uv pipewire pipewire-audio wireplumber gstreamer gst-plugins-base-libs \
  gst-plugin-pipewire gobject-introspection cairo pkgconf xdg-desktop-portal xdg-desktop-portal-hyprland

git clone https://github.com/nexxucc/DeskPilot.git && cd DeskPilot
uv sync
uv run python bench/speech/fetch_models.py parakeet-v2   # speech models, about 630 MB
cp .env.example .env                                     # then add your Groq key
```

The agent moves the mouse through a virtual input device, which needs permission once:

```bash
echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/80-uinput.rules
echo uinput | sudo tee /etc/modules-load.d/uinput.conf
sudo usermod -aG input $USER    # then reboot
```

> Members of the `input` group can read every key press on the machine, and so can any program they run.
> DeskPilot uses this to notice when you touch the mouse or keyboard. Remove yourself from the group if you stop using it.

## Run

```bash
uv run python -m deskpilot.main --launch-browser --url https://example.com --voice
```

Choose the browser window in the share prompt, then speak: "Scroll down", "Click the first result", "Search for flights to London".
Without `--voice` it takes typed instructions.

**To stop it,** press Escape twice. Touching the mouse or keyboard pauses it. Saying "stop" ends the current task, and so does any other talk near the microphone.

## Privacy

- Screenshots of the one window you share go to Groq. Nothing else on the screen does. Use the separate browser profile it opens, not your own.
- Your voice stays on your laptop. The text of the instruction goes to Groq.
- Sending, deleting and buying wait for a spoken yes.

## Tests and benchmark

```bash
make check                                             # no key or microphone needed
uv run python -m bench.matrix OUT --tonight --plan     # what a live benchmark would run and cost
```

## Credits

Speech recognition: NVIDIA Parakeet through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Speech detection: [Silero VAD](https://github.com/snakers4/silero-vad).
Test recordings: [Voice-Command-Sentences](https://huggingface.co/datasets/danielrosehill/Voice-Command-Sentences) (CC BY 4.0).
