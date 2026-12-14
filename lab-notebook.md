# Lab notebook

Lab notebook for my BSc dissertation work.
This is a file where I track what I've done, my thoughts on papers I've read, decisions, supervisor meetings, etc.

Contents:

1. Supervisor meetings
2. Work log
3. Decisions
4. Papers
5. Templates for new entries

## 1. Supervisor meetings

### 12 October 2026

Discussed:
- Met the other students who have the same supervisor as me. We talked about our interests and ambitions. Dr Allefeld suggested that people with similar interests work in groups. Since my interests were computational and no one else had a similar direction, he told me to work on my own and start reading papers to get more concrete ideas.

Agreed:
- Read some literature and come back with 2 or 3 more concrete topics

To do:
- [x] Read papers
- [x] Find topics that interest me

### 19 October 2026

Discussed:
- The seRNN paper and some ideas for my topic. My first idea was to change the strength of the wiring cost during training, to mimic how connections differ between children and adults (the brain overgrows connections and then prunes them). It didn't seem strong enough, because something similar already happens in the original paper: the cost keeps pruning the network as it trains.

Agreed:
- Drop the timing idea?
- Bring a short proposal for the new question next time

To do:
- [x] Look for a stronger question
- [x] Write a proposal for it (done 21 Oct: hubs and lesions)

### 26 October 2026

Discussed:
- My reading since the last meeting, especially Yang et al. (2019)

Agreed:
- Read Yang et al. properly, since the new question needs networks that learn many tasks
- Get the official code running before planning anything bigger
- Keep a lab notebook of every decision and setting

To do:
- [x] Run the official seRNN demo (27 Oct)
- [x] Get Yang et al.'s code running on my Mac (2 Nov)

### 2 November 2026

Discussed:
- My plan for the hubs and lesions project, and the first run of Yang et al.'s code on my Mac (about 2 hours per network, all 20 tasks learned)
- Some details I had to fix after checking the plan against the code, like what switching off a unit actually means

Agreed:
- Make sure I really understand the seRNN before building on it
- Decide the number of networks later, once I know how fast they train

To do:
- [x] Rebuild the seRNN parts myself to understand them
- [x] Decide which tools to use (13 Nov)
- [x] Check the demo across many networks (17 Nov)

### 19 November 2026

Discussed:
- My check of the seRNN demo across many networks: long connections are clearly weaker, but some networks get stuck and whether modules show up depends on how you measure them
- Building on the authors' code in TensorFlow instead of writing my own

Agreed:
- Redo the replication of the seRNN paper step by step so I can explain every part of it
- Use the authors' CodeOcean capsule, and MATLAB through the uni, for their analysis
- After that, add the seRNN wiring cost to Yang et al.'s 20-task networks

To do:
- [x] Reproduce the seRNN paper's results with the authors' capsule, step by step

### 7 December 2026

Discussed:
- My progress: the seRNN replication, Yang et al.'s results reproduced, and the 10 lines that add the seRNN wiring cost (and an L1 control) to Yang et al.'s code
- How to make the most of City's HPC cluster (Hyperion): many networks trained at the same time, about 10 hours each on 4 cores

Agreed:
- Have networks trained on the cluster by Monday 14 December, so the data analysis can start

To do:
- [x] Train seRNN, L1 and no-cost networks on the cluster
- [ ] Start the data analysis

## 2. Work log

### 12 October 2026: first question and first replication

Read Achterberg et al. (2023), the paper that introduced spatially embedded recurrent neural networks (seRNNs).
Watch author's talks on youtube.

### 13-16 October 2026: literature on brain damage and network robustness

Read about how damage affects brain networks and trained artificial networks.
Whether a wiring cost makes networks more or less robust to damage is an open question, with two competing predictions: the damage spreads out gently, or the hubs make the network fragile.

### 21 October 2026: proposal for the current question

Wrote the proposal for the current project: do networks that learn many tasks under a wiring cost build connector hubs whose damage causes broad, patient-like deficits?

### 27 October 2026: the authors' demo

Ran the official seRNN demo unchanged (100 units, one maze task, 10 epochs).
It learned the task perfectly.
But a single network is only one sample, and the demo is a how-to rather than the paper's full analysis.

### 2 November 2026: the 20-task networks

Got Yang et al.'s (2019) 20-task code running on my MacBook.
One network trained in about 2 hours and learned all 20 tasks to at least 90% accuracy, within the range of the authors' own networks.
Also downloaded their 40 trained networks, to test my analysis code against later.
Checked my plan against the official code of both papers and corrected several details, such as how a lesion is defined.

### 2-13 November 2026: rebuilding the seRNN myself

To understand how the model works, I rebuilt its parts step by step: the maze task, the 3D grid of units and the distances between them, the communicability measure, and the wiring cost.
A check on 3 units gave the expected cost and gradient.

### 13 November 2026: tools

Decided to build on the authors' own code in TensorFlow rather than rewrite it (see Decisions).

### 17 November 2026: checking the demo across many networks

Trained about 130 small networks with the demo code, with 5-10 random starting points per setting.

- Some networks get stuck at about 62% accuracy, even with no wiring cost.
  At the demo's cost strength (0.5) most get stuck, so the demo's perfect result on 27 October was partly luck.
  A strength of 0.2 worked for 9 out of 10 networks.
- In seRNNs, long connections are clearly weaker than short ones.
  With the simple L1 cost, distance makes no difference.
- Modules did not show up, because I used the demo's way of measuring them (only the strongest 10% of connections).
  The paper measures them on all connections weighted by strength, and with that method they do show up (see 12 October).

Done with AI assistance (claude code).

### 19 November 2026: replicating the seRNN paper

Redid the replication step by step with less AI, so I can explain every part myself.

Using the authors' CodeOcean capsule, I reproduced their main figures and recomputed their network measures on 20 of their networks: all matched.
Then I trained 101 seRNN and 101 L1 networks with their unchanged code, each with a "twin" in their data (`replication/train_networks.py`).

Three problems in their materials:

- The seRNN cost strengths in their data file are mislabelled: only the notebook's range (0.000001 to 1) reproduces their networks and fits the paper.
- Their code uses a paired t-test where the paper says two-sample; done correctly, the results are still highly significant.
- Self-connections cost nothing under the seRNN cost.

My networks reproduce the paper: seRNNs wire more locally (r = -0.32 vs -0.02), are more modular (0.36 vs 0.16) and more small-world (2.39 vs 1.91) than L1 networks.
The replication is done.

### 26 November 2026: Yang et al.'s networks, clusters and lesions

Same approach as the seRNN paper: check their results come back from their own code and networks before changing anything.
I used their 40 trained networks and their code (made to run on my Mac on 2 November); the only new change was renaming one scikit-learn setting (`'full'` to `'lloyd'`).

- **Clusters:** median 14 per network (range 10-24), matching the paper's "about 15", with the same task groups as their Fig. 2c.
- **Lesions:** cutting a cluster's outgoing connections (their `lesion_units`, which I'll use for hubs) hurts only a few related tasks, like their Fig. 2e.
  One exception: cluster 1 of network 1 hurt six tasks from three families, so I need to compare how often broad deficits happen, not whether they happen at all.
- **Task variances:** recomputed from network 1's weights, they matched the authors' saved ones exactly.

Yang et al.'s results reproduce from their own networks and code.

### 26 November 2026 (evening): the wiring cost in Yang et al.'s networks

Added about 10 lines to Yang et al.'s `network.py`: an optional seRNN cost (the authors' `SE1_sWc`, unchanged, on an 8 x 8 x 4 grid) or an L1 control, both on the recurrent weights only.
With both off, Yang et al.'s code runs as before; the seRNN cost matched the authors' own code exactly.
A short test (2% of a full run) learned fine with either cost, and seRNN only slowed training by about 6%.

Got City's HPC cluster (Hyperion) working: about 10 hours per network, but about 200 networks in a day.

### 30 November 2026: publishing the changed Yang et al. code

Forked Yang et al.'s repository on GitHub (https://github.com/jcmota0/multitask, branch `mac-tf2`) and pushed my three changes: the Mac port, the `'lloyd'` rename and the wiring-cost lines.
A fork shows exactly what I changed from their original, and their repository has no licence, so copying the code into mine would be less clear.
Also checked that Yang et al. used no penalties at all: all 40 of their networks were trained on task errors only.

### 8 December 2026: project summary assessment

Started the PS3001 summary assessment, written like a pre-registration: title, research question and hypotheses, justification, design and methodology, and planned analyses, in about 500 words.
Read the guidance and the marking rubric: the justification (30 marks) and the research question and hypotheses (20 marks) count the most.

### 10 December 2026: first batch of networks on the cluster

Submitted 30 full-length networks on Hyperion: 10 seRNN (strength 1e-5), 10 L1 (4e-7) and 10 with no wiring cost, seeds 0-9, 10 million trials each.
All started straight away, and the first logs show each condition's wiring cost working.
Only 10 per condition for now, since the strengths were only tested on short runs.

Next: check that every network learned all 20 tasks, then compare sparsity, connection length and modularity between the three conditions.

### 11 December 2026: fixing the seRNN crash

All 10 seRNN networks from the first batch crashed (NaN) between 3.5 and 9.9 million trials.
L1 and no-cost networks were fine.
Cause: the seRNN cost doesn't charge self-connections, and they even lower the cost, so they kept growing (up to 17, against about 2 without a cost) until the network's activity blew up.
The authors' published seRNNs show the same pattern (about two-thirds of all weight in self-connections), but their training was too short for it to crash.
Fix: the seRNN cost now applies only to connections between units, and training stops and keeps the last good network if it ever goes NaN.
Tested on one network for the full 10 million trials, then reran the 10 seRNNs on Hyperion.

### 12 December 2026: first batch done, strength sweep

All 30 networks finished and reach at least 90% on every task.
The seRNNs have shorter connections than L1 and no-cost networks, but none of the three conditions is very modular yet (Q about 0.1).
Started a sweep of stronger wiring costs (3, 10, 30 and 100 times the first strengths, seRNN and L1, 3 seeds each) to find where networks become modular while still learning all tasks.
I'll choose the strength from performance and structure only, before looking at any lesion results.

Big one today!
The sweep finished: all 24 networks learn every task, and a stronger seRNN cost gives shorter, sparser wiring, but modularity stays low (about 0.15-0.19 measured as in Hilger et al., 2017, against about 0.37 in human brains).
So I checked how the seRNN paper got its modularity result, and it turns out their Q counts self-connections, which their cost leaves free.
Without them, seRNNs are no more modular than L1 (0.12 vs 0.14), and measured the way Hilger et al. measured human brains, neither group gets anywhere near 0.3.
Their distance and small-world results still hold, but this could be a real finding for my dissertation.
Need to show Dr Allefeld on Monday!

### 14 December 2026: finishing the project summary assessment

Finished the PS3001 summary assessment (due 15 December).
Since modularity without self-connections stayed low in both the seRNN paper's networks and the 24 sweep networks, module-based hub measures aren't well suited here.
Set the pre-registered plan to 100 networks in each of the four wiring conditions (seRNN, distance-only, L1 and no cost), testing two 5% lesion comparisons in every network: strongest hubs vs scattered random units, and focal 3D lesions in the grid centre vs the corners.

## 3. Decisions

### Count only active units (26 October 2026)

A wiring cost can switch many units off entirely.
All measures use only active units, and lesions are drawn from active units, so that "how much was damaged" is fair across networks.

### Communicability recomputed every step (26 October 2026)

The seRNN cost depends on communicability, which the original code recomputes at every training step.
If I recompute it less often to save time, I will record that as a change and check that it doesn't alter the results.

### Build on the authors' code, in TensorFlow (13 November 2026)

Yang et al.'s code already has the 20 tasks, training, the activity measures and lesions, and runs on my MacBook.
I'm not a CS student, so reusing tested code is safer than rewriting it.
New code: the seRNN wiring cost, hub measures and spatial lesions.

### Number of networks set by measured speed (13 November 2026)

To be fixed once I know how fast networks train on my two Macs and how much time is left.
Measured 26 November: about 2 hours per network on my laptop, about 10 hours on 4 cores of City's HPC cluster, where many can run at once (see work log).

### Lesion definitions fixed at 5% of active units (14 December 2026)

Each network gets two within-network comparisons, silencing 5% of active units (with 2.5% and 10% as checks):
1. Strongest connected units (hubs, excluding self-connections) vs scattered random units (10 repeats).
2. Focal 3D stroke in the grid centre vs focal 3D strokes in the eight grid corners (averaged).


## 4. Papers

### Achterberg et al. 2023: spatially embedded RNNs

*Nature Machine Intelligence.*

What they did: 100 units on a 3D grid learned a one-step maze task (see a goal, wait, see two options, pick the one closer to the goal).
The wiring cost was connection strength × distance × communicability.

What they found: seRNNs became sparse, modular and small-world.
Goal information gathered in a compact core of units, while choice information stayed spread out.
Networks with a simple cost (L1) showed none of this.

For my project: I use their wiring cost, but with many tasks, more units (256) and lesions.
Note: the paper measures modules on all connections weighted by strength, not on the strongest 10% as the demo does.
Note: their saved data and their notebook disagree on the seRNN cost strengths (see 19 November).

### Yang et al. 2019: task representations in multitask networks

*Nature Neuroscience.*

What they did: one network trained on 20 cognitive tasks.

What they found: how much each unit's activity varies within each task groups the units into clusters that match shared abilities, such as holding something in memory.
Switching off a cluster impairs the tasks that use it.
The units have no positions, so the clusters aren't located anywhere.

For my project: I use their 20 tasks and their activity measure, but give units positions and choose lesions by location or wiring.
Watch out: "fractional task variance" is a different measure from task variance.

### Liu et al. 2023: growing brains

*OpenReview.*

What they did: a 400-unit, 20-task network on a 2D grid with a distance-based wiring cost.

What they found: clusters of units doing the same tasks ended up close together in space, unlike in networks without the distance cost.
Only about 100 of the 400 units stayed important.

For my project: a check for my own networks (clusters should end up close together), and a reason to count only active units.
Watch out: they test whether units are close together, not whether they are wired together.

### Mod-Cog (Khona, Chandra et al.)

What it is: Yang's 20 tasks plus harder versions, 82 tasks in all, that need connections between units to solve.

For my project: forces the networks to use connections between units, which the hub measures need.
It's slower to train, so the fallback is the 20 tasks plus some of the harder versions.
To check: the claim that the 20 basic tasks can be solved without connections between units needs a source.

### Warren et al. 2014: hub lesions in human patients

*PNAS.*

What they did: compared patients with focal brain lesions hitting high-participation "target" hubs against patients with equal-sized lesions hitting high-degree regions across nine cognitive domains.

What they found: lesion location mattered far more than lesion size: target hub lesions impaired 6.89 of 9 domains on average, compared with 2.64 for control hub lesions.

For my project: clinical motivation for why equal-sized focal lesions cause broad multi-domain deficits in hub zones and narrow deficits elsewhere, and for measuring deficit breadth across task families.

### Woolgar et al. 2018: multiple-demand lesions and fluid intelligence

*Nature Human Behaviour.*

What they did: tested 80 patients with focal brain lesions on fluid intelligence, comparing lesion volume inside the domain-general multiple-demand network against lesion volume in the language network.

What they found: damage to multiple-demand regions predicted fluid-intelligence loss, whereas damage to language regions did not.

For my project: shows that broad cognitive collapse comes specifically from damaging shared multi-task regions rather than task-specific regions.

### Béna & Goodman 2025

*Nature Communications.*

To read.
First impression: networks with modules built in by hand don't automatically divide the work between the modules; that mainly happens when the task can be split and resources are tight.
For my project: measure structural and functional modules separately.

### Driscoll, Shenoy & Sussillo 2024

*Nature Neuroscience.*

To read.
First impressions:

- Networks trained on 15 tasks reuse the same building blocks across tasks that need the same computation, such as remembering a direction.
- These building blocks match groups of units only when unit activity can't go negative, which supports using ReLU units.
- Switching off one group impairs only the tasks that use that building block.
- The units have no positions.

## 5. Templates for new entries

Copy one of these.

Supervisor meeting:

```markdown
### Date

Discussed:
-

Agreed:
-

To do:
- [ ]
```

Work log:

```markdown
### Date: short title

What I did, the settings, the results, and what's next.
```

Decision:

```markdown
### Short title (date)

What I decided and why.
```

Paper:

```markdown
### Authors year: short title

*Journal.*

What they did:

What they found:

For my project:
```
