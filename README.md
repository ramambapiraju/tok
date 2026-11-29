# Tok: build a tiny AI, then give it a body

Companion code for the film **"Don't Fear AI!"**. Everything you see on screen comes from these files and the logs of their real runs.

- `tok.py`: a tiny GPT-style language model (820,801 parameters) that learns to write by reading Shakespeare
- `tok_robot.py`: fine-tunes the same brain into a robot planner that speaks six words: GO, GRAB, DROP, WAVE, HOME, SORRY
- `robot.py`: the safety checkpoint plus the arm controller (works with no hardware using `--sim`)
- `arm.ino`: the Arduino side: reads `base,shoulder,elbow,gripper` and moves 4 servos within hard limits

## Run it (about 15 minutes on an ordinary laptop, no graphics card)

```bash
pip install torch pyserial
curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python tok.py            # trains Tok on Shakespeare (674 s on a 2-core CPU in the film) -> tok.pt
python tok_robot.py      # teaches it the robot language (~4 min) -> tok_robot.pt, prints a 7-sentence exam
python robot.py --sim    # talk to the simulated arm. Try: put the red block in the bin / wave hello
```

The two training commands create `tok.pt` and `tok_robot.pt` (about 15 minutes in total). After that, `python robot.py --sim` is ready to talk.
Add `--verbose` to print every servo tick (that is how the film's arm animation was keyframed).

## With a real arm

A 4-servo desk arm, an Arduino Uno running `arm.ino` (servo pins 3, 5, 6, 9), a USB cable and a separate 5–6 V supply for the servos (join its ground to the Arduino's).
Then run `python robot.py` without `--sim`. Measure your own `SPOTS` angles and `LIMITS` first: every arm is different.

## Safety, by design

The model only *suggests*. `check_plan()` allows six words, known places and at most ten steps, angles are clamped,
the arm moves at most 3° per tick, and the Arduino checks the limits again. A checkpoint can't tell that a *valid* plan is the
*wrong* one, so test, and keep people in charge.

## Files from the film

`train.log`, `robot_train_v1.log`, `robot_train_v2.log`, `robot_train.log`: the real runs, including versions 1 and 2 that made mistakes.
`Dont_Fear_AI_captions_en.srt`: English captions for the video.

## Credits

Architecture after Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and "Let's build GPT" (MIT licence).
Dataset: Tiny Shakespeare from [karpathy/char-rnn](https://github.com/karpathy/char-rnn).

MIT licence (see LICENSE).
