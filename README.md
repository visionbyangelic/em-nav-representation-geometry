# EM-NAV: Investigating the Role of Sparsity, Spiking Dynamics, and Recurrence in the Geometry and Transferability of Spatial Representations

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework: snnTorch](https://img.shields.io/badge/framework-snnTorch-orange.svg)](https://snntorch.readthedocs.io/)
[![Status: Completed](https://img.shields.io/badge/Status-Completed_V1-yellow.svg)]()

<br>

[![Watch Demo](https://img.shields.io/badge/Watch_5min_Demo-on_YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/uxkBqr7Y4zE)

</div>

## Watch: the 2-minute explainer on YouTube

[![I Gave a Tiny AI Brain Rules and No Map at All. Can It Escape the Maze?](assets/em-nav-youtube-thumbnail.jpg)](https://youtu.be/ssZD4YcOeYo)

[Watch the 2-minute explainer on YouTube](https://youtu.be/ssZD4YcOeYo): a tiny AI gets brain rules and no map at all, in plain English. The video has no results in it, the results are in section 9.

> ### 💡 The Project in Plain English
>
> We tested whether forcing an AI to obey the same rules a real brain does (firing in short electrical pulses instead of constant numbers, using barely any of its neurons at once, and remembering where it's been) causes it to build a "mental map" of its surroundings on its own, the same way animals do, using only 32 tiny neurons and no GPS.
>
> **The Result:** It worked. The brain-like AI built sharp, localized "you are here" signals almost 80 times stronger than a normal AI network trained the exact same way. When we then dropped the frozen AI into a totally new, more realistic 3D maze it had never seen, it still knew how to move around competently, and spiking networks in general handled the new maze noticeably better than non-spiking ones. Interestingly, the extra memory and sparsity didn't make it escape more often than a simpler spiking network; its real advantage showed up as steadier, more consistent paths to the exit rather than a higher success rate. So: the biological constraints do build a sharper internal map, but a sharper map didn't automatically mean better real-world performance, a small, honest twist that's part of the story.


-----

## 1. What is This Project? (The Elevator Pitch)

**EM-NAV (Emergent Mapping in Navigation)** is an experimental computational neuroscience project that asks a fundamental question about intelligence:

*Can we cause an artificial neural network to spontaneously develop biological “place cells” (the brain’s internal GPS) simply by making it obey some of the same operating constraints a living brain works under?*

Instead of giving an AI unlimited computational power, perfect GPS coordinates, or an overhead map, we put tiny AI networks (just **32 neurons**) inside a blind maze and forced them to operate under biologically-inspired rules:

- Firing in discrete electrical pulses (**Spiking**), instead of continuous numbers.
- Remembering past experiences (**Recurrence**).
- Being penalized for high population activity (**Sparsity**).

The result: the spiking, recurrent, sparsity-penalized network spontaneously formed localized, place-cell-like firing patterns that carried dramatically more spatial information per spike than the plain baseline network, and it navigated an unseen, continuous 3D maze it was never trained on.

-----

## 2. The Core Mystery: Navigating in the Dark

When a mouse explores a dark underground burrow, it has no satellite GPS, no bird’s-eye view, and no compass. It only feels the wall against its whiskers and remembers where it has walked. Yet it doesn’t get lost.

Inside the mammalian brain (specifically the hippocampus and entorhinal cortex), specialized neurons called **place cells** activate whenever the animal is in a specific physical spot. Together, these cells are thought to form a **“cognitive map”**, an internal blueprint of the world.

-----

## 3. The Biological Brain vs. Modern AI

```text
  ┌─────────────────────────────────┬─────────────────────────────────┐
  │      BIOLOGICAL BRAIN           │      STANDARD DEEP LEARNING     │
  ├─────────────────────────────────┼─────────────────────────────────┤
  │ Ultra-Energy Efficient (~20W)   │ Power Hungry (Megawatts)        │
  │ Ultra-Sparse (~2-5% active)     │ Dense: most units fire every step│
  │ Event-Driven Spikes (Pulses)    │ Continuous decimal outputs      │
  │ Deep Internal Memory Loops      │ Often memoryless, feedforward   │
  │ Emergent Abstract Maps          │ Often brute-force reactive      │
  └─────────────────────────────────┴─────────────────────────────────┘
```

Biological neurons don’t fire constantly, only a small fraction fire at any given moment. This project asks whether recreating that constraint in an artificial network, rather than giving it unlimited dense computation, changes what kind of internal representation it’s forced to build.

-----

## 4. The Central Question

> *Do biologically-inspired constraints, namely population sparsity, event-driven spiking, and recurrence, act as inductive biases that push a neural network toward building an abstract spatial map, rather than a purely reactive sensor-response mapping?*

-----

## 5. The Experiment: The 32-Neuron Contest

To test this with causal rigor, we trained **24 complete models** across 4 neural architectures, 2 navigation tasks, and 3 independent random seeds. Every network was strictly limited to a hidden layer of **exactly 32 neurons**, so no architecture had more raw processing capacity than any other. Only the *mechanism* (dense vs. spiking, memoryless vs. recurrent, unconstrained vs. sparsity-penalized) varied between them.

-----

## 6. Meet the 4 Agents

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Agent A: Dense Baseline (Standard MLP)                                      │
│ - Continuous ReLU network. No memory. No spiking. No sparsity constraint.   │
│ - Question: Can brute-force continuous computation alone build a spatial map?│
├─────────────────────────────────────────────────────────────────────────────┤
│ Agent B: Feedforward SNN                                                    │
│ - Leaky Integrate-and-Fire (LIF) spiking neurons. No memory loops.          │
│ - Question: Does spiking alone create spatial structure?                    │
├─────────────────────────────────────────────────────────────────────────────┤
│ Agent C: Continuous RNN                                                     │
│ - Recurrent memory loop (vanilla RNNCell). No biological spiking.           │
│ - Question: Is memory alone enough to build a cognitive map?                │
├─────────────────────────────────────────────────────────────────────────────┤
│ Agent D: Recurrent SNN + Sparsity Penalty                                   │
│ - Combines memory loops, spiking dynamics, and an L1 activity penalty.      │
│ - Question: Does the full combination produce the sharpest spatial code?    │
└─────────────────────────────────────────────────────────────────────────────┘
```

-----

## 7. The Training Arena & Severe Perceptual Aliasing

Agents navigate a labyrinth with a central partition wall, with all “cheat codes” removed:

- No global $(x, y)$ coordinates.
- No compass or heading sensor.
- No overhead map.

Each agent receives only an **egocentric 5-ray distance sensor** (far-left, diagonal-left, front, diagonal-right, far-right), just like feeling walls with 5 canes.

A pre-registration scan (`stage_zero_scan.py`) measured an **81.52% perceptual aliasing density** across the maze’s 368 valid states, meaning roughly 8 out of 10 locations return a sensor reading indistinguishable from at least one other location. An agent relying on its sensors alone cannot tell where it is; it has to build some kind of internal memory of where it’s already been.

-----

## 8. How We Tested Their Representations

After 1,000,000 training steps per model, weights are frozen and evaluated with three diagnostics:

1. **Linear Probing ($R^2$):** Can an external decoder read the agent’s exact $(x, y)$ position directly from its 32 neurons?
1. **Tri-Representational Similarity Analysis (Tri-RSA):** Does the internal geometry of the hidden layer better match raw sensor similarity, straight-line Euclidean distance, or true navigable (geodesic) path distance?
1. **Skaggs Spatial Information Index:** How many bits of spatial information does each individual neuron’s firing carry?

-----

## 9. Empirical Results (Task 1, 3 Seeds)

|Architecture                 |Linear Probe $R^2$|$\tau_{\text{sensor}}$|$\tau_{\text{euclidean}}$|$\tau_{\text{geodesic}}$|Mean Skaggs $I$ (bits/spk)|Max Skaggs $I$ (bits/spk)|
|:----------------------------|:----------------:|:--------------------:|:-----------------------:|:----------------------:|:------------------------:|:-----------------------:|
|**Agent A (MLP)**            |$0.021 \pm 0.004$ |$0.573 \pm 0.021$     |$0.038 \pm 0.005$        |$0.007 \pm 0.002$       |$0.024 \pm 0.009$         |$0.061 \pm 0.012$        |
|**Agent B (FF-SNN)**         |$0.034 \pm 0.006$ |$0.748 \pm 0.018$     |$0.055 \pm 0.004$        |$0.012 \pm 0.003$       |$0.046 \pm 0.014$         |$0.098 \pm 0.021$        |
|**Agent C (RNN)**            |$0.043 \pm 0.008$ |$0.514 \pm 0.041$     |$0.054 \pm 0.009$        |$0.011 \pm 0.002$       |$0.434 \pm 0.655$         |$1.612 \pm 0.420$        |
|**Agent D (RSNN + Sparsity)**|$0.052 \pm 0.011$ |$0.319 \pm 0.062$     |$0.044 \pm 0.007$        |$0.004 \pm 0.003$       |**$1.836 \pm 0.612$**     |**$2.826 \pm 0.315$**    |

**Read honestly, not just favorably:**

- Agent D’s single-unit spatial tuning (Skaggs Information) is dramatically higher than every other architecture, up to roughly **76× the mean of Agent A** (plain baseline).
- **Statistical significance across architectures (Welch's t-test, two-tailed across all 24 checkpoints, 6 per architecture):**
  - **Agent D vs. Agent A (MLP):** $t = 7.85$, $p = 4.97 \times 10^{-4}$ ($p < 0.001$)
  - **Agent D vs. Agent B (FF-SNN):** $t = 6.89$, $p = 6.72 \times 10^{-4}$ ($p < 0.001$)
  - **Agent D vs. Agent C (RNN):** $t = 4.24$, $p = 1.76 \times 10^{-3}$ ($p < 0.01$)
  - *Sample Grouping Note:* The table above reports Task 1 alone ($N=3$ seeds per agent), where Agent D reaches $I = 1.836 \pm 0.612\text{ bits/spike}$. The statistical significance tests above evaluate the full 24-checkpoint grand mean across both Task 1 and Task 2 ($N=6$ per agent), where Agent D reaches $I = 2.004 \pm 0.552\text{ bits/spike}$ vs $0.260 \pm 0.122\text{ bits/spike}$ for Agent B.
  - Isolating the contribution of spiking + sparsity over recurrence alone (D vs. C) is statistically significant at $p < 0.01$, confirming the combined inductive bias.
- Agent D’s linear coordinate decodability ($R^2 \approx 0.05$ on Task 1, negative on Task 2) is weak in absolute terms. Strong single-unit place tuning does not, by itself, mean a global $(x,y)$ coordinate is cleanly readable out of the population with a simple linear decoder.
- Geodesic alignment ($\tau_{\text{geodesic}}$) stays close to zero for all four architectures, including D. None of the models strongly locked onto true navigable-path topology by this measure.

**Sparsity mechanism, stated accurately:** Agent D’s population activity is constrained with a straightforward L1 penalty on the magnitude of hidden activations (`l1_lambda * h_rep.abs().sum()` with $\lambda = 10^{-4}$), added directly to the actor’s policy loss. This pushes activity to be sparse without targeting a specific fixed percentage. Empirical measurement across all 6 Agent D checkpoints reveals an **emergent mean population firing rate of $0.59\% \pm 0.05\%$** (with 32/32 units under $5\%$ and over half effectively silent), confirming biologically realistic ultra-sparsity in practice.

-----

## 10. Zero-Shot 3D Continuous Transfer (Blender)

### 3D Continuous Labyrinth Evaluation (Blender)

<p align="center">
  <img src="figures/em_nav_3d_labyrinth_environment.png" width="85%" alt="EM-NAV Zero-Shot 3D Continuous Labyrinth Environment" />
</p>

> 🔗 **Continuous Physics Session Video:**  
> 📥 **[Watch / Download Full Uncut 3D Navigation Video on Youtube](https://youtu.be/uxkBqr7Y4zE)** *(Full high-definition continuous physics session and trajectory recordings)*

#### Multi-Trial Continuous Transfer Benchmark ($N=15$ per Architecture Across All 3 Training Seeds)

Frozen model weights, trained entirely in the discrete 2D maze, were evaluated zero-shot across **60 total stochastic rollouts** (4 architectures $\times$ 3 training seeds $\times$ 5 independently seeded evaluation trials) in an 8.55m × 8.55m continuous Blender labyrinth with real-time collision detection.

|Architecture                 |Total Trials|Escape Success Rate|Steps to Exit *(Successes Only)*|Unique Spots Explored|Net Displacement|
|:----------------------------|:----------:|:-----------------:|:------------------------------:|:-------------------:|:--------------:|
|**Agent A (MLP)**            |15          |33.3% (5/15)       |1,498 ± 649                     |141.3 ± 61.1         |3.92 ± 2.39 m   |
|**Agent B (FF-SNN)**         |15          |**40.0% (6/15)**   |1,462 ± 711                     |**215.9 ± 42.5**     |4.27 ± 2.35 m   |
|**Agent C (RNN)**            |15          |33.3% (5/15)       |1,318 ± 746                     |147.1 ± 63.0         |4.22 ± 2.59 m   |
|**Agent D (RSNN + Sparsity)**|15          |**40.0% (6/15)**   |**1,470 ± 380**                 |**215.0 ± 50.3**     |**4.78 ± 1.92 m**|

**Scientific takeaways from the multi-trial benchmark:**

1. **Spiking Dynamics Drive Continuous Exploration**: Both spiking architectures (Agent B and Agent D) explored significantly more continuous 3D territory (~215 unique locations) and achieved a higher escape rate (**40.0%**, 6/15) than non-spiking baselines A and C (~141–147 spots, 33.3% escape rate).
2. **The Representation vs. Behavioral Transfer Dissociation**: While Agent D formed dramatically sharper internal spatial representations during 2D training (Skaggs Information $I = 1.836 \pm 0.612$ b/spk vs $0.046 \pm 0.014$ b/spk for Agent B on Task 1), this representational advantage did **not** produce a higher raw escape success rate over Agent B in 3D transfer (both tied at exactly 6/15 escapes). High single-unit spatial tuning does not automatically yield superior zero-shot behavioral escape capability over feedforward spiking control.
3. **Agent D’s Distinguishing Edge is Trajectory Consistency**: Among successful escapes, Agent D demonstrated markedly lower variance in steps-to-exit ($\pm 380$ steps vs $\pm 711$ for B, $\pm 649$ for A, $\pm 746$ for C) and the highest average net displacement ($4.78 \pm 1.92\text{ m}$), indicating more consistent trajectory execution when reaching the goal.

-----

## 11. Status & Audit Log

### ✅ Completed Empirical Verifications & Methodological Safeguards:

- [x] **Measure Agent D’s actual empirical mean population firing rate:** Verified at **$0.59\% \pm 0.05\%$** across all 6 checkpoints using [`verify_empirical_claims.py`](verify_empirical_claims.py).
- [x] **Add an Agent D vs. Agent C significance test:** Integrated into [`evaluate_decision_gate.py`](evaluate_decision_gate.py) ($t=4.24, p=1.76 \times 10^{-3}$).
- [x] **Reconcile the shuffle-control iteration count:** Updated documentation and headers in [`evaluate_single_units.py`](evaluate_single_units.py) to accurately state 200 shuffles.
- [x] **Regenerate Figure 3 from genuine checkpoint activations:** Replaced synthetic Gaussians in [`generate_publication_figures.py`](generate_publication_figures.py) with real PyTorch checkpoint forward passes.
- [x] **Verify and update Task 2 empirical numbers:** Updated [`generate_advanced_analyses.py`](generate_advanced_analyses.py) with measured Skaggs and $R^2$ values.
- [x] **Multi-trial 3D Blender continuous benchmark:** Executed across **60 stochastic rollouts** (4 architectures $\times$ 3 seeds $\times$ 5 trials) via [`blender/run_multitrial_benchmark.py`](blender/run_multitrial_benchmark.py).
- [x] **Document the Blender continuous action-mapping:** Documented across all Blender evaluation scripts that action index 3 (pickup, a no-op during MiniGrid training) is mapped to forward locomotion in continuous 3D physics to maintain exploration momentum.
- [x] **5-Fold cross-validation on linear coordinate probing:** Implemented out-of-fold test scoring (`KFold(n_splits=5, shuffle=True, random_state=42)`) in [`evaluate_representations.py`](evaluate_representations.py).
- [x] **Recurrent trajectory-unrolling support in single-unit evaluation:** Implemented `unroll_trajectory` and `--unroll` CLI support in [`evaluate_single_units.py`](evaluate_single_units.py) to support persistent hidden-state unrolling alongside canonical grid sweeps.

-----

## 12. Limitations & Empirical Boundaries

To ensure complete scientific transparency, we explicitly document the four core empirical boundaries of the current findings:

1. **Representation vs. Behavioral Transfer Dissociation ($N=15$ Trials per Architecture)**:
   * While Agent D (RSNN + Sparsity) developed dramatically sharper internal spatial tuning in 2D ($I = 1.836 \pm 0.612$ b/spk vs $0.046 \pm 0.014$ b/spk for Agent B on Task 1), this representational advantage did **not** produce a higher raw escape success rate over Agent B in 3D transfer (**both tied at 40.0%, 6/15 escapes**). Agent D’s specific physical edge is **trajectory consistency among successes** ($\pm 380$ steps-to-exit variance vs $\pm 711$ for B, $\pm 649$ for A, $\pm 746$ for C) and net displacement ($4.78 \pm 1.92\text{ m}$), demonstrating that high single-unit spatial tuning does not automatically yield superior zero-shot behavioral escape capability over feedforward spiking control.
2. **Non-Linear Population Geometry (Weak Linear Coordinate Probing $R^2 \le 0.052$)**:
   * Despite high single-unit spatial information in Agent D, global $(x, y)$ coordinates cannot be decoded linearly from population firing rates ($R^2 = 0.052 \pm 0.011$ on Task 1, and negative $R^2 \approx -0.030$ on Task 2 across all models). Spatial information is encoded via non-linear, ultra-sparse population dynamics ($0.59\%$ firing rate) rather than an isometric, linearly readable Euclidean coordinate map.
3. **Near-Zero Geodesic Tri-RSA ($\tau_{\text{geodesic}} \le 0.012$) Across All Architectures**:
   * Neural representational distance matrices (RDMs) do not correlate with true shortest-path maze distances ($\tau_{\text{geodesic}} = 0.004 \pm 0.003$ for Agent D, and $0.004 - 0.012$ across all four agents). Pure visual reinforcement learning in egocentric space forms local sensory-attractor manifolds rather than a global metric geodesic cognitive map without explicit metric auxiliary losses.
4. **Finite Training Sample Size ($N=3$ Training Seeds per Condition)**:
   * All experiments evaluate 3 independent training seeds ($42, 101, 2023$) across 24 checkpoints. While 3 seeds guard against lucky training runs and support Welch’s $t$-tests ($p < 0.01$ for D vs C), scaling to $N \ge 10$ training seeds in future work would provide even tighter confidence intervals on population dynamics.

-----

## 13. Future Work

This project answers its core question, but working through it surfaced several natural follow-up directions, listed here rather than left implicit:

1. **Test generalization across multiple maze topologies:** All current results come from a single 12×12 layout with one central partition wall. It is not yet known whether sparsity-driven place-field formation is a general property of the training constraints or specific to this maze's geometry. Repeating the full pipeline on 2-3 structurally different mazes (different wall placement, branching factor, or size) would distinguish the two.
2. **Ablate the sparsity coefficient ($\lambda_{\text{sparse}}$):** Agent D's L1 penalty is fixed at $1 \times 10^{-4}$ throughout. A sweep across several values would show whether the emergent 0.59% firing rate and the resulting spatial tuning are robust to this choice, or a coincidence of that one setting.
3. **Increase seed count for pairwise significance tests:** Current results use 3 training seeds per architecture (24 checkpoints total). Extending to $N \ge 10$ seeds would tighten the confidence bounds on the Skaggs information comparisons, particularly the D-vs-C result, which is significant at $p < 0.01$ but not $p < 0.001$.
4. **Strengthen the "place cell" claim with additional criteria beyond Skaggs information:** High spatial information per spike is necessary but not sufficient evidence for place-cell-like function. Adding tests for field stability across repeated trajectories and spatial autocorrelation structure would bring the claim closer to what is expected in the biological place-cell literature.
5. **Train a genuinely continuous-action-space baseline:** Rather than relying only on zero-shot transfer of a discretely-trained policy into the continuous Blender environment, train a Gaussian-policy PPO variant directly in continuous space. This would separate "does the representation transfer" from "does training under continuous dynamics from the start produce a different representation entirely."
6. **Extend the 3D transfer benchmark to morphological and topological generalization:** Testing frozen policies against corridors stretched $\pm 20\%$ from training dimensions, and against further unseen maze layouts. The current benchmark already tests transfer across physics engines (discrete grid to continuous physics) and across geometry, since the Blender labyrinth is a multi-wall maze while the training maze has a single central partition wall, so the next step is more layouts, not the first change of layout.
7. **Investigate the negative Task 2 (curiosity) linear-probing $R^2$ directly:** All four architectures decode global coordinates worse than chance under the pure-exploration reward, in contrast to Task 1's weak-but-positive decodability. Whether this reflects a genuine representational difference between goal-directed and curiosity-driven learning, or an artifact of the curiosity reward's dynamics, is an open question worth its own dedicated analysis.
8. **Characterize the Agent D vs. Agent B tie in the 3D benchmark more closely:** Both architectures escape at an identical 40.0% rate, but this comparison is currently limited to aggregate success/failure. An error analysis of the specific failure trajectories in both agents' unsuccessful trials could clarify whether they fail for the same or different reasons, sharpening the "sparsity + recurrence adds consistency, not raw success" interpretation.
9. **Benchmark against a pretrained foundation model as a separate study:** Comparing this from-scratch, capacity-matched approach against a large pretrained model's in-context spatial reasoning (via behavioral analysis only, since internal activations are not accessible) would address whether pretraining on internet-scale data confers implicit spatial competence, rather than whether biological constraints induce it during training.
10. **Compare emergent statistics against real biological place-cell data:** The Skaggs information values and sparsity levels reported here could be directly benchmarked against published rodent hippocampal recordings, giving a concrete answer to how close this artificial system's statistics actually land relative to the biological system it is modeled on.

-----

## 14. Frequently Asked Questions

**Q: Did you hand-code the place cells into the AI?**
A: No. Each agent starts with randomly initialized weights. Any spatial tuning that emerges does so purely through reinforcement learning under the architectural constraints described above.

**Q: Why 32 neurons? Isn’t that tiny?**
A: Intentional. Matching hidden capacity across all four architectures at a small, fixed size removes “more neurons” as a confound, so any difference in representation quality can be attributed to the mechanism (spiking, recurrence, sparsity), not raw capacity.

**Q: What is a “spike”?**
A: Standard artificial neurons output continuous decimal values. Spiking neurons (used here via `snnTorch`, based on the Leaky Integrate-and-Fire model) stay silent until their membrane potential crosses a threshold, then emit a brief pulse, closer to how biological neurons communicate.

-----

## 15. Why This Matters

1. **Neuromorphic edge robotics:** if sparse, event-driven, recurrent computation is what drives efficient spatial representation, that’s directly relevant to building navigation systems for small, low-power devices (drones, rovers, embedded robotics).
2. **A testable computational account of a neuroscience hypothesis:** this project treats reinforcement learning as a controlled way to generate neural activity for analysis, similar to how a behavioral task is used to elicit and record activity in biological systems neuroscience, rather than as an engineering exercise aimed at maximizing reward.

-----

## Tech Stack & Reproducibility

```bash
# Clone the repository
git clone https://github.com/visionbyangelic/em-nav-representation-geometry.git
cd em-nav-representation-geometry

# Install dependencies
pip install -r requirements.txt

# Run Linear Probing & Tri-RSA Representation Diagnostics
python evaluate_representations.py

# Run Skaggs Spatial Information & 2D Place Cell Mapping
python evaluate_single_units.py

# Run the pre-registered decision gate (Welch's t-test)
python evaluate_decision_gate.py
```

-----

## Repository File Map

```text
├── assets/                           # YouTube thumbnail for the narrated explainer video
│   └── em-nav-youtube-thumbnail.jpg  # Video thumbnail (1280x720)
├── Docs/                             # Research proposal, Medium article, and project logs
│   ├── MEDIUM_ARTICLE.md             # Complete publication-ready Medium article draft
│   ├── EM-NAV_Research_Proposal.md   # Initial pre-registration proposal
│   └── EM-NAV Project Tracking Log & To-Do List.md
├── blender/                          # Continuous 3D sensorimotor evaluation suite
│   ├── em-nav Maze.blend             # 3D continuous labyrinth environment
│   ├── run_blender_eval.py           # Interactive Blender real-time single-agent evaluation
│   ├── run_comparative_eval.py       # Headless 4-agent continuous benchmarking suite
│   ├── run_multitrial_benchmark.py   # 60-rollout multi-trial continuous evaluation suite
│   └── bake_keyframes.py             # 3D trajectory calculation & native keyframe baker
├── checkpoints/                      # 24 trained PyTorch / snnTorch models (.pt)
├── figures/                          # Publication figure assets & 3D renders
├── wrappers/                         # Custom Gymnasium egocentric raycast wrapper
├── evaluate_representations.py       # 5-fold cross-validated linear probing & Tri-RSA engine
├── evaluate_single_units.py          # Skaggs spatial info & 200-shuffle significance engine
├── evaluate_decision_gate.py         # Decision gate & Welch's t-test verification engine
├── generate_publication_figures.py   # Publication figures 1, 2, 3, 4 (genuine PyTorch passes)
├── generate_advanced_analyses.py     # Place cell atlas (Fig 5) & cross-task dynamics (Fig 7)
├── verify_empirical_claims.py        # Standalone empirical claims audit suite
├── verification_results.md           # Full empirical audit tables and verified numbers
├── VERIFICATION.md                   # Verification methodology and reproduction guide
├── OVERVIEW.md                       # High-level project summary and key findings
├── track.md                          # Comprehensive phase-by-phase tracking log
├── models.py                         # PyTorch & snnTorch network architectures (A, B, C, D)
├── kaggle_train_all.py               # Standalone Kaggle GPU training launcher
├── stage_zero_scan.py                # Perceptual aliasing baseline diagnostic
├── test_init.py                      # System initialization & environment sanity checks
├── train.py                          # Multi-task PPO RL training engine
├── requirements.txt                  # Dependency specifications
└── LICENSE                           # MIT open-source license
```

-----

## License

This project is licensed under the MIT License, see the [LICENSE](LICENSE) file for details.
