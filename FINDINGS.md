# Findings

**Question.** How much of the delay in a voice-driven computer-use agent comes from its architecture rather than its model?
Same model, same provider and same tasks throughout; only the program around the model changes.

**Answer.** With a live model on a real desktop, the time from the end of speech to the correct action fell from **1.94 s**
in the traditional loop to **1.01 s** at the median, with the model unchanged. A tuned version of the same loop took 1.46 s.
The target of under one second was missed by 13 ms at the median: 5 of 11 timed runs were under it.

## What is measured

The clock starts when the speaker stops talking and stops at the first correct input event on the page.
Recorded clips are played into a virtual microphone, so the true end of speech is known to a few milliseconds
(error p50 1.4 ms, p95 12.4 ms). Latencies here are good to about ±20 ms.

Model: `qwen/qwen3.8-27b` on Groq, thinking off, streaming. Speech recognition runs on the laptop.

| System | What it does |
|---|---|
| B0 | The traditional loop: wait for silence, take a screenshot, open a connection, wait for the whole answer, act |
| B1 | The same loop, tuned: warm connection, streaming. Included so that the comparison is fair |
| DeskPilot | Looks, listens, asks and acts at the same time |

## Results: live model, real desktop

48 runs, planned before the first one and done in one session on 19 December 2026. None were discarded. Systems took turns, and each task used three recordings of the speaker.

**Single actions** (click the first result, close a dialog, open a link, scroll down)

| System | p50 | 95% interval | Success | Wrong actions |
|---|---|---|---|---|
| B0 | 1,940 ms | 1,429 to 2,052 | 12 of 12 | 0 |
| B1 | 1,456 ms | 1,327 to 1,657 | 11 of 12 | 0 |
| **DeskPilot** | **1,013 ms** | 775 to 1,140 | 11 of 12 | 0 |

Times are over successful runs. Compared run by run on the same task and recording, DeskPilot was faster in all 11 pairs against each loop:
by 963 ms (95% interval 658 to 1,303) against B0, and by 488 ms (374 to 685) against B1.

The model server held calls in its queue for about 130 ms at the median and 386 ms at most. That time is included above.

B1 waits for 500 ms of silence, B0 for 800 ms and DeskPilot for about 200 ms. The ablation below separates that from the rest.

**The page or the instruction changes** (the target moves, the target gets covered, the speaker cancels). Six runs each, so counts only.

| System | Completed | Runs with a wrong click |
|---|---|---|
| B1 | 2 of 6 | 3 |
| **DeskPilot** | 3 of 6 | **0** |

Why DeskPilot did not complete three of them:

- **One misheard recording, two runs.** The recogniser hears "Click the first scissor" in one recording of "Click the first result", and the model then did nothing.
  We knew this before the live runs and left the recording in. It also caused the failed single-action run of DeskPilot and of B1. In B0's run on the same recording, the model picked the right link anyway.
- **Giving up too early, one run.** The click on a covered link was stopped, as it should be. Asked again, the model answered that there was nothing to do, instead of waiting for the cover to go.

## Results: replayed model

Recorded answers and recorded model timing, real speech recognition, headless browser. Not pooled with the live results.

8 of the 12 tasks have recorded answers. Each ran with five recordings of the speaker, so 40 runs per system. `B1-fast` is B1 with the same short
wait for silence as DeskPilot, to separate a shorter wait from a better architecture.

| System | Waits for silence | p50 | Success | Runs with a wrong action |
|---|---|---|---|---|
| B0 | 800 ms | 1,842 ms | 28 of 40 | 20% |
| B1 | 500 ms | 1,591 ms | 26 of 40 | 20% |
| B1-fast | 200 ms | 1,515 ms | 26 of 40 | 25% |
| DeskPilot without early start | 200 ms | 1,316 ms | 34 of 40 | 0 |
| **DeskPilot** | 200 ms | **1,117 ms** | 34 of 40 | **0** |

What each step saves, as the median over pairs of the same task and recording:

| Step | Saved | 95% interval |
|---|---|---|
| B0 to B1: warm connection, streaming, shorter wait | 183 ms | 50 to 230 |
| B1 to B1-fast: shorter wait only | 183 ms | 103 to 239 |
| B1-fast to DeskPilot without early start: the four loops | 113 ms | 89 to 189 |
| Early start | 208 ms | 22 to 315 |
| **B1-fast to DeskPilot: all of the architecture** | **456 ms** | 298 to 513 |

So the shorter wait explains part of the lead over B1, and most of the rest is architecture. Medians of pairs do not add up exactly.

To read this table fairly:

- Times are over successful runs. The baselines have no successful run on the moved and covered targets, so those are missing from the pairs.
- Three runs of B0, five of B1 and three of B1-fast failed only because no recorded answer matched what was heard. Without them: 28 of 37, 26 of 35 and 26 of 37.
- Early start does not help every task. Scrolling got 155 ms slower.
- DeskPilot failed 4 of 5 runs with a covered target, for the reason given above.

## Where the time goes

Median per stage in the live single-action runs, in ms:

| Stage | B0 | B1 | DeskPilot |
|---|---|---|---|
| End of speech to usable text | 933 | 829 | **244** |
| Text to model call | 77 | 21 | 29 |
| Model call to first token | 691 | 475 | 473 |
| First token to complete command | 17 | 8 | 23 |
| Command to effect on the page | 12 | 12 | 14 |

Medians of stages do not add up to the median of the whole. The model takes the same time in B1 and DeskPilot.
The gain comes from not waiting for the speaker to have clearly finished before asking.

Measured on their own:

| Stage | p50 | p95 | n |
|---|---|---|---|
| Model, first token, with screenshot | 425 ms | 657 ms | 20 |
| Model, first token, text only | 160 ms | 250 ms | 10 |
| End of speech to final text, quiet room | 473 ms | 663 ms | 135 |
| End of speech to final text, added noise | 568 ms | 1,083 ms | 135 |

## How it answers the four problems

**The screen changes 30 times a second, the model answers about twice a second.**
Every stage keeps only the newest value. Old frames are dropped, never queued. A change gate compares frames locally, so watching costs no calls.
In a 10-minute idle test on a page that never stopped moving, with a silent microphone, the agent made **0 model calls**.

**The page changes while the model is thinking.**
The model says *what* to click; the program looks up *where* at the moment of the click. In a desktop check the target moved by about 220 pixels
during the call and the click still landed on it. If the target has gone or is covered, nothing is clicked. The sequential loops click where the target used to be.

**The instruction changes mid-sentence.**
A changed instruction cancels the running call; a changed frame does not, or a busy screen would cancel every call.
In our recordings, 6 of 9 spoken corrections had almost no pause, too little to split on, so there the model has to follow the speaker's last wish.

Saying "stop" during a running task ended it in 12 of 12 recordings. No input followed later than 124 ms after the end of the word.

**Watching all the time without burning credits.** The model is called on a new instruction, or when the screen settles during a task. Never because time has passed.

## What made the difference

- **Start asking before the sentence is over.** When two partial transcripts in a row agree, the call starts. Its commands wait until the speaker has paused.
  In a separate test of the listener this started the call 120 ms earlier at the median and 196 ms earlier at p95, and wasted 5 calls in 30. The rule was chosen on other recordings than the ones reported.
- **Small things with large effects.** A virtual mouse without a middle button made every press take 22 ms instead of under 2 ms.
  An example written as `click <id>` made the model answer `click <e6>`, which the parser refused.

## What did not work

- **Warming the prompt cache and sending the image ahead of the instruction.** The split request was slower (507 against 460 ms), so it was dropped.
- **Public voice recordings as a stand-in for the user.** The recogniser got 63.5% of 200 public commands exactly right, and 98% (132 of 135) of nine sentences by the person it was built for.
- **Our first end-of-speech marks.** They were late by a median of 0.63 s, which would have made the system look that much faster. They were corrected before any result was taken.

## Limits

- **One speaker, nine benchmark sentences, our own test pages.** The speaker is the author.
- **Small live samples.** The free plan allows 100 calls a day, and we stopped at 90. We give medians with intervals and make no claim about p95.
- **The provider's queue.** One live call waited 1.4 s in the server's queue. Such calls count in the results.
- **Step 4 of the demo video did nothing.** The command "Scroll down, no, scroll up" was heard correctly, but Groq refused the request because the
  free plan's limit for input tokens was used up. A second attempt met the daily token limit.
- **Power.** On battery the processor dropped to 1.1 GHz and the median in rehearsal went from 659 ms (n=8) to 1,281 ms (n=12). All results were taken on mains power.
- **Target picking** was not tested separately. The browser gives the program a list of elements; applications without one are not covered.
- **A gap remains** of a few milliseconds between the last check and the click.
- **Talking near the microphone ends a running task.** We played 42 clips of other speech to the whole agent. None caused an action. While a task was running,
  35 of 36 clips of ordinary talk ended it, because every new sentence counts as a new instruction. Short sounds such as "hmm" never did (0 of 6).
  The model in this test was a stand-in that answers such talk with "nothing to do", so it tests our part and not the model's judgement.
  The fix would be to keep the old task until the model has accepted the new one. It is not built.
- **A covered target is not tried again** once the cover has gone. The wrong click is prevented, but the task stays undone.

## Not used: WebRTC

It helps when raw audio and video go to a remote model. Here speech stays on the laptop and only single frames are sent, so one warm HTTP/2 connection makes the same single trip with less machinery.

## Privacy and safety

- Only one window is captured: a separate browser profile. The program proves it has the right window by showing a random pattern in it, and sends nothing until that passes.
- Sending, deleting and buying need a spoken yes, judged only when the speaker has completely finished.
- Escape pressed twice stops everything. Any touch of the real mouse or keyboard pauses the agent.
