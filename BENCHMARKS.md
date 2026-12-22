# Performance benchmarks and findings

**Question.** How much of the delay in a voice-driven computer-use agent comes from its architecture rather than its model?
Same model, same provider and same tasks throughout; only the program around the model changes.

**Answer.** In the browser, the time from the end of speech to the correct action fell from **1.94 s** in the traditional loop to
**1.01 s** at the median, with the model unchanged (48 live runs). On the desktop, DeskPilot was the fastest of the three systems in
every task that more than one system completed, and with the current end-of-speech detection its first input on simple commands
came **0.83 to 0.87 s** after the end of speech.

## What is measured

The clock starts when the speaker stops talking and stops at the first correct effect on the screen (or the first input, where stated).
Recorded clips of the author are played into a virtual microphone, so the true end of speech is known to a few milliseconds
(error p50 1.4 ms, p95 12.4 ms).

Model: `qwen/qwen3.8-27b` on Groq, thinking off, streaming. Speech recognition runs on the laptop.

| System | What it does |
|---|---|
| B0 | The traditional loop: wait for silence, take a screenshot, open a connection, wait for the whole answer, act |
| B1 | The same loop, tuned: warm connection, streaming. Included so that the comparison is fair |
| DeskPilot | Looks, listens, asks and acts at the same time |

All three use the same model, the same prompt, the same element lists and the same speech recogniser.

Machine: Intel Core i5-1155G7 laptop with 16 GB of memory, no separate graphics card, on mains power. Arch Linux, Hyprland.

## Results: browser, live model

48 runs on 19 December 2026, planned before the first one, none discarded. Systems took turns, and each task used three recordings.
These runs were made before the desktop support, the 550 ms wait and the current end-of-speech detection were added.

**Single actions** (click the first result, close a dialog, open a link, scroll down)

| System | p50 | 95% interval | Success | Wrong actions |
|---|---|---|---|---|
| B0 | 1,940 ms | 1,429 to 2,052 | 12 of 12 | 0 |
| B1 | 1,456 ms | 1,327 to 1,657 | 11 of 12 | 0 |
| **DeskPilot** | **1,013 ms** | 775 to 1,140 | 11 of 12 | 0 |

Compared run by run on the same task and recording, DeskPilot was faster in all 11 pairs against each loop:
by 963 ms (95% interval 658 to 1,303) against B0, and by 488 ms (374 to 685) against B1.

**The page or the instruction changes** (the target moves, the target gets covered, the speaker cancels). Six runs each.

| System | Completed | Runs with a wrong click |
|---|---|---|
| B1 | 2 of 6 | 3 |
| **DeskPilot** | 3 of 6 | **0** |

## Results: desktop, live model

22 December 2026, one run per task and system, the author's recorded voice, Files, Calculator, LibreOffice and Kitty.
End of speech to the correct effect:

| Task | B0 | B1 | DeskPilot |
|---|---|---|---|
| Type "hello world" in Kitty | 3.61 s | 2.11 s | **1.05 s** |
| Switch back to the browser | 3.07 s | 2.38 s | **2.17 s** |
| Open the calculator (includes starting it) | 4.26 s | 3.91 s | **3.54 s** |
| Calculate twelve times nine | wrong keys | wrong keys | **1.82 s** |
| Press calculator keys while a window covers it for 1.5 s | not done | not done | **3.47 s** |
| Put 42 in a spreadsheet cell | not done | not done | not done |
| Open a folder that sits inside another folder (2 tasks) | not done | not done | not done |

- **No wrong actions by DeskPilot.** B0 and B1 pressed wrong keys in "twelve times nine" because the recogniser heard "twenty";
  DeskPilot heard the same recording correctly that time.
- **The covered task.** B0 and B1 clicked where the keys were, on the covering window. DeskPilot saw the cover, did not click,
  and pressed the keys once the cover had gone.
- **Failed for all three:** the folder tasks (the model answers that there is nothing to do instead of opening the parent folder)
  and the spreadsheet cell (the value was typed but not entered). See the limits below.
- The switch-back and calculator runs were taken while the test's own apps competed with the speech recogniser for the processor;
  the Kitty runs were taken with those apps at lower priority. All times include that.

### End of speech with the current listener

The live desktop runs above were taken before the listener's current end-of-speech rule. With it, the same recorded clips were
played through the virtual microphone into the full agent, with a local stand-in model in place of Groq (no network), on the desktop:

| Task | End of speech to stable text | End of speech to first input |
|---|---|---|
| Type "hello world" in Kitty | 465 ms | **832 ms** |
| Switch back to the browser | 524 ms | **874 ms** |
| Open the calculator | 912 ms | 1,265 ms |
| Calculate twelve times nine | 1,109 ms | 1,504 ms |

One run each. The live model's first token takes about 0.2 s for a text-only call and starts before the speaker has finished,
so it is usually not on this path. On the simple commands the first input is under one second; the 550 ms wait after the last word
is included.

## Talk near the microphone

Clips of other speech were played to the whole agent with a local stand-in model that answers such talk with "nothing to do",
so this tests the agent's part and not the model's judgement.

| Situation | Clips | Actions caused by the talk | Running task ended | Running task carried on |
|---|---|---|---|---|
| No task running | 42 | 0 | — | — |
| A task running | 35 | 0 | 0 | 35 |

A new sentence suspends the running task instead of ending it; when it turns out not to be an instruction, the task resumes.
Short sounds such as "hmm" never interrupt.

## Where the time goes

Median per stage in the live browser single-action runs, in ms:

| Stage | B0 | B1 | DeskPilot |
|---|---|---|---|
| End of speech to usable text | 933 | 829 | **244** |
| Text to model call | 77 | 21 | 29 |
| Model call to first token | 691 | 475 | 473 |
| First token to complete command | 17 | 8 | 23 |
| Command to effect on the page | 12 | 12 | 14 |

The model takes the same time in B1 and DeskPilot. The gain comes from not waiting for the speaker to have clearly finished before asking.

Measured on their own:

| Stage | p50 | p95 | n |
|---|---|---|---|
| Model, first token, with screenshot | 1,063 ms | — | 8 |
| Model, first token, text only (same instructions, same right target in all 16) | 222 ms | — | 8 |
| Capturing one window | 8.8 ms | 9.5 ms | 294 |
| Listing a window's elements (accessibility tree) | 141 to 269 ms | — | — |
| End of speech to stable text, idle laptop | 400 ms | 680 ms | 69 |
| End of speech to stable text, six busy processes | 390 ms | 870 ms | 24 |

## What made the difference

- **Start asking before the sentence is over.** When two partial transcripts in a row agree, the call starts. Its commands wait until
  the speaker has paused.
- **Text first, picture only when needed.** Most desktop calls carry the window's element list and no screenshot. The first token came
  about five times sooner.
- **Mark the sentence finished from the partial transcripts.** Waiting for the full transcription of the sentence made the listener
  1.3 to 2.1 s late in live runs, because that transcription queued behind partial ones on a busy laptop. Marking the sentence stable
  as soon as the last two partials agree at the pause, and skipping queued partial work, removed the queue. The full transcription still
  runs and corrects the text if it differs; on 69 test clips it never did.
- **Read the accessibility tree in its own process.** Inside the agent's process a spreadsheet's tree took up to 2 s while other threads
  were busy, and the walk was cut off with no cells. In a separate process it took about 0.36 s with all 162 elements.
- **Ignore noise after a pause.** A faint sound after the end of a clip made the listener think speech had restarted, which delayed one
  command by 1.2 s. Now only new words count as speech.

## What did not work

- **Dropping the 550 ms wait.** A live run without it was no faster (the listener had not finished any earlier), and in the cancel test
  ("Click the first result. Cancel that request now.") the click landed before the cancel. The wait stays.
- **Warming the prompt cache and sending the image ahead of the instruction.** The split request was slower (507 against 460 ms).
- **Public voice recordings as a stand-in for the user.** The recogniser got 63.5% of 200 public commands exactly right, and 98% (132 of 135)
  of sentences by the person it was built for.
- **Rehearsals that type the instruction.** They checked the wiring but not speech, and hid the listener delay until the first live run.
- **Example ids in the prompt.** The examples showed browser ids (`e12`); on the desktop, where ids are `a12`, the model rewrote `a7` as
  `e7` and every click was refused. The examples now use the ids of the current list.

## Run it yourself

```bash
make check                                                     # all tests, no key or microphone needed
uv run python -m bench.desktop.rehearse --systems ours,B0,B1   # desktop tasks with a stand-in model
uv run python -m bench.matrix out/live --tonight --plan        # what a live browser benchmark would run and cost
```

The live benchmarks play recorded commands. The recordings used here are of the author's voice and are not in the repository;
`bench/speech/record.py` records your own.

## Limits

- **One speaker, our own tasks, small samples.** The desktop results are one run per task and system. The free plan allows 100 calls a day.
- **Folders inside folders.** The model answers that there is nothing to do when the folder asked for is inside another one, with all three systems.
- **Spreadsheet entry.** The typed value was not entered in the live runs. The Enter key was held as a risky key because the focused
  cell could not be read; it is now allowed in the spreadsheet, but this has not been run live.
- **Unnamed fields are hidden.** Text fields without any accessible name, such as the spreadsheet's cell-address box and LibreOffice's
  font boxes, are left out of the element list, so the model cannot use them.
- **Misheard numbers.** In one recording "twelve" was heard as "twenty".
- **Power.** On battery the processor slows down and every stage gets slower. All results were taken on mains power.
- **A gap remains** of a few milliseconds between the last check and the input.
- **The browser demo video, step 4,** did nothing: the command was heard correctly, but Groq refused the request because the free plan's
  token limit was used up.
