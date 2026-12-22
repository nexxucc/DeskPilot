# Architecture and implementation approach

DeskPilot is a voice-driven computer-use agent for the Linux desktop. The goal was to act within a second of the end of speech
**without changing the model**, so all the work is in the program around it.

It works across the desktop, limited to a list of allowed applications: Files, Calculator, LibreOffice, Kitty and its own browser.
It can also run in a single browser window.

## The idea

A traditional agent works in steps, and every step waits for the one before: wait for silence, take a screenshot, send it,
wait for the whole answer, act.

DeskPilot runs four loops at the same time. They share the **newest state**, not queues of work.

```mermaid
flowchart LR
  MIC([microphone]) --> LISTEN["Listen<br/>speech to text, on the laptop"]
  DESK([desktop]) --> OBSERVE["Observe<br/>active allowed window, newest frame, element list"]
  LISTEN -- intent --> INFER["Infer<br/>decides when to call the model"]
  OBSERVE -- snapshot --> INFER
  INFER <--> MODEL[("Qwen3.8-27B on Groq")]
  INFER -- commands --> EXECUTE["Execute<br/>guards, then real mouse and keyboard"]
  LISTEN -- "stop, corrections" --> EXECUTE
  OBSERVE -- "where is the target now? which window is on top?" --> EXECUTE
  EXECUTE --> DESK
```

## The four loops

| Loop | What it does | Code |
|---|---|---|
| **Observe** | Follows the windows through Hyprland's event socket and finds the active allowed window. Captures only that window (about 9 ms, no share prompt) and keeps only the newest frame. A change gate says when the screen has settled. Lists the window's elements with stable ids: the accessibility tree for native apps, the DevTools protocol for the browser. | `src/deskpilot/observe/` |
| **Listen** | Runs in its own process. Silero VAD finds speech, Parakeet turns it into text on the laptop. Publishes the text while the person is still talking, and matches stop words and corrections locally. | `src/deskpilot/listen/` |
| **Infer** | Decides when to call the model and whether it needs a picture, builds the prompt, streams the answer and parses it line by line. One call at a time. | `src/deskpilot/infer/` |
| **Execute** | The only part that touches the mouse and keyboard, through a virtual input device. Checks every command immediately before it runs. Opens allowed apps on request. | `src/deskpilot/execute/` |

## Shared state

There is no queue of frames or transcripts. A `Slot` holds one value, and a new value replaces the old one.

| Number | Goes up when | Used for |
|---|---|---|
| `seq` | the screen changes | knowing which picture the model saw |
| `rev` | the text of the instruction changes | cancelling a call about old words |
| `goal` | a new instruction replaces the old one | dropping commands of the old task |
| `gen` | the model is called | dropping commands of a cancelled call |

Every command carries all four, so any part can tell whether it is out of date.

## From speech to action

```mermaid
sequenceDiagram
  participant U as Speaker
  participant L as Listen
  participant I as Infer
  participant M as Model
  participant E as Execute
  U->>L: "Type hello world"
  L->>I: two partial texts agree: ready
  I->>M: call starts early, text only
  M-->>I: type a1 "hello world"
  L->>I: pause, partials agree: stable
  I->>E: command, allowed to run 550 ms after the last word
  E->>E: window still on top? target found again? guards
  E->>U: keys
```

1. **Early start.** When two partial transcripts in a row agree, the model is called, often before the sentence is over.
2. **Text first.** The model gets the window's element list as text. A picture is added only when the list cannot answer the instruction,
   for example when it asks how something looks or the list is nearly empty. A text-only call answered in about a fifth of the time.
3. **Nothing runs yet.** Commands from an early call wait until the text is stable and 550 ms have passed since the last word.
   If the text changes, the call is cancelled.
4. **Streaming.** The answer is one short command per line, such as `click a7` or `type a4 "London"`. The first line can run before the rest has arrived.
5. **Late check.** The model says *what* to act on. The program looks up *where*, and which window is on top there, at the moment of the input.

### When the sentence counts as finished

The listener marks a sentence stable at the first pause, as soon as its last two partial transcripts agree. The full transcription of the
sentence still runs afterwards. If its text differs, it arrives as a correction and the usual rules for corrections apply.

Before this, the listener waited for that full transcription, which queued behind partial transcriptions when the laptop was busy.
That was the largest single delay found on the desktop (see [BENCHMARKS.md](BENCHMARKS.md)).

### The 550 ms wait

A normal command, such as a click or typing, runs no earlier than 550 ms after the last word. This leaves time to change one's mind:
in "Click the first result. Cancel that request now.", the cancel starts about half a second after the first sentence. Without the wait
the click lands before it; with the wait nothing is clicked. A live test without the wait was no faster, because the listener had not
marked the sentence finished any earlier, so the wait stays.

## The guards

Checked in this order, immediately before every input:

1. The command belongs to the current call and the current task.
2. It is not too old (5 seconds after the call started).
3. The person is not using the mouse or keyboard.
4. Risk, per app: scrolling is free, clicking and typing need a stable instruction, and sending, deleting, saving over a file or
   buying need a spoken yes. Return is held in most places but is an ordinary entry in a spreadsheet cell.
5. The window: the allowed window the model saw is still there, and at the exact point of the click no other window lies on top of it.
   Keys go only to an allowed window that has the focus.
6. The target is found again. Moved: act at the new place. Gone, covered or disabled: do not act.

The target is checked last, so its position is as fresh as possible. A gap of a few milliseconds remains between that check and the input.

## After a failed check

| Situation | What happens |
|---|---|
| Target covered or disabled | The model is asked again at once, told the command was not done. If it has nothing to do (the cover is not its to close), the program watches the target locally for up to 10 s and asks again once it can be reached. A second drop of the same target goes straight to watching, to save calls. |
| Target not found | At most two immediate questions in a row. After that the program waits for the screen to change. |
| Allowed window gone or not in front | Nothing is captured or sent while a window that is not allowed is in front. A task that has started waits up to 10 s for an allowed window. |
| Other people talking | A new sentence suspends the running task instead of ending it. If the model finds the new sentence is not an instruction, the old task resumes. |

## The four problems in the challenge

| Problem | Answer |
|---|---|
| The screen changes 30 times a second, the model answers about twice a second | One slot, newest frame only. Old frames are dropped, never queued. |
| The screen changes while the model thinks | Elements have ids and are located again just before the input, together with the window on top at that point. |
| The person changes the instruction mid-sentence | New words cancel the call and clear waiting commands. "Stop" is matched locally, without the model. |
| Staying aware without burning credits | Watching is local. The model is called for a new instruction, or when the screen settles during a task, never on a timer. Most calls carry no picture. |

**A changed instruction cancels the call, but a changed frame does not.** Otherwise a busy screen would cancel every call and the agent would never act.
Changes on the screen are handled by the guards instead.

## Main decisions

| Decision | Why | Cost |
|---|---|---|
| A list of allowed apps instead of the whole screen | Only those windows are captured, sent or controlled. Kitty and the browser count only when DeskPilot started them, so the user's own terminals and browser stay private. | An app must be added to the list before it can be used |
| Accessibility tree for native apps, read in a separate process | Gives element ids and positions. In the agent's own process, busy threads slowed a spreadsheet's tree from 0.2 s to 2 s; a separate process reads it in about 0.4 s. | Works only for apps that describe their elements; Kitty is one element |
| Text first, picture when needed | A text-only call answered in 222 ms against 1,063 ms with the picture (n=8 each), with the same right target in all 16 | The model cannot see colours or layout unless it asks |
| Speech recognition on the laptop | No network trip, and the voice stays private | Needs processor time; slower on battery |
| Element ids instead of coordinates | A moved target can be followed | Needs an element list |
| One model call at a time | Simple to reason about and to cancel | No parallel guesses |
| Short text commands instead of JSON tool calls | Few tokens, and usable line by line | Own parser |
| Python, not Rust | The program mostly waits for speech and the network. A rewrite would have saved about 30 ms of processing. | — |
| No WebRTC | Only single frames and text leave the laptop, so one warm HTTP/2 connection makes the same single trip | Would be needed if raw audio or video went to the model |

## Privacy and safety

- Only allowed windows are captured or sent. If another window is in front, nothing is sent. No picture is taken while a password field has the focus.
  Window titles of other apps are never stored; the home folder in paths becomes `~`.
- Only the voice sets a task. Text on the screen cannot confirm an action.
- Escape twice stops everything, and touching the mouse or keyboard pauses the agent.

## How it is tested

- About 1,000 unit and end-to-end tests, run without a key or a microphone.
- A randomised test drives the scheduler and executor through thousands of random orders of events; it found one real bug
  (a key sent to a window that was no longer allowed), which was fixed.
- Real clicks were checked on the desktop: 25 of 25 Calculator buttons and 10 of 10 spreadsheet cells, through the separate reading process.
- Rehearsals run every desktop task with a local stand-in model, so the wiring can be checked without spending model calls.
- Every run writes a trace with a time for each stage. The tables in [BENCHMARKS.md](BENCHMARKS.md) come from those traces.

## Known gaps

- **Two-step navigation in Files.** When the folder asked for is inside another folder, the model answers that there is nothing to do,
  with all three systems, even with a rule telling it to open the likely parent.
- **Entering a value in a spreadsheet cell** did not stick in the live runs, because Enter was held as a risky key when the focused cell
  could not be read. Enter is now allowed in the spreadsheet; this has not been run live.
- **Unnamed fields are hidden.** Text fields with no accessible name at all, such as the spreadsheet's cell-address box and LibreOffice's
  font boxes, are left out of the element list.
- **One speaker, one screen without scaling, on Hyprland.**

The last section of [BENCHMARKS.md](BENCHMARKS.md) has the details.
