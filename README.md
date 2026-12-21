# When Does a Rate Hike Backfire? Equilibrium Selection in a Sticky-Price Signaling Game with Frozen-Rate Risk

Tohid Atashbar. Version v1.2, 19 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25051702 (all versions). Version 1.2: https://doi.org/10.5281/zenodo.25436691 . Version 1.1: https://doi.org/10.5281/zenodo.25391825 . Version 1.0: https://doi.org/10.5281/zenodo.25051703 .

## What this is

Four documents with their LaTeX sources, and the programs behind their computations with the saved outputs.

| Folder | Document |
|---|---|
| `main/` | the paper, `signaling_hikes.pdf`, and its supplement with the proofs, `signaling_hikes_supplement.pdf`; `main/figures/` holds the data of a figure of the companion |
| `companion/` | the companion paper "Certified computations", `certified_computations.pdf`: the computer-assisted results |
| `openproblems/` | a note that states the open problems one by one, `open_problems.pdf` |
| `code/` | the programs and their saved outputs; `code/README.md` maps each result to its program |

## Summary

When a better-informed central bank raises its rate by surprise, the public learns that policy is tighter and
also that the bank may have seen stronger demand. Can the second effect make a hike raise inflation? The paper
studies a discretionary New Keynesian model in which the policy rate is a signal, and asks which equilibrium the
D1 refinement selects. The answer is damping and not reversal: in the selected equilibrium a hike lowers
inflation in almost every state, and the information effect only weakens it, by a factor tied to the share of
fundamental news in policy surprises, about 30% at the share the data suggest (output weight a = 1). A risk
that next period's rate is frozen weakens hikes further but, with linear stage play, does not reverse them below
a threshold that is given in closed form. Above that threshold the result rests on slope conditions that hold in
every computed case (numerical) and are certified in interval arithmetic only for a discretized model, with no
proved bound on its distance from the model of the paper. A hike can backfire at liftoff from a hard floor and when a slope coefficient exceeds one. Without
frozen-rate risk the current-quarter output nowcast, not later forecasts, separates the selected equilibrium
from the backfiring linear equilibrium of the same stage game. Beyond that case it is not a general test: it falls
in the selected equilibrium with linear stage play, but it can also fall in a backfiring equilibrium, with
frozen-rate risk or in an expectation trap.

Limits. The paper does not show that the refined equilibrium is conventional at every frozen-rate risk. Below the threshold the result is proved for linear stage play and for outcome functions without a constant term. Above it, the result for the continuous model is conditional on slope conditions; for the computed model it is not proved that an equilibrium exists there, nor that the conditions hold at one. There the evidence is a floating-point solution in 36 cases and certificates for a discretized model, and no error bound from the discretized model to the continuous one is proved. The computer-assisted fixed points of the continuous map are at another calibration, with five uniform shock components and not two, at one persistence and one output weight; the connected branch there covers the first 49.2 percent of the interval of frozen-rate risk between the closed-form threshold and the upper threshold of the paper (the gap), and two further points beyond it are separate and not joined to it. Some of the lemmas behind these computer-assisted results are written out only in the derivation notes of the code archive, and one of them is a hypothesis that is not proved. The correctness of the interval library, of the compiler and of the hardware is assumed. The programs that produce the numerical evidence and the figures carry no guarantee. Uniqueness, where a certificate gives it, is local; for the map with exact stage play at the five points where the slope coefficient exceeds one only existence is certified, on two short intervals of priors only given a theorem and a lemma proved in a derivation note of the code archive, and the enclosure code has not been checked by a second program; at low persistence the discretized model has further equilibria, which D1 does not distinguish, and no hike backfires in those that are certified. Selection by D1 among all equilibria is proved in the stage game when output expectations do not respond and the belief coefficient is below one. When they respond, one round of D1 leaves equilibria with a pool in which a hike backfires at a jump; iterated D1 removes them, and this is proved only among pure-strategy equilibria, under a condition on off-path beliefs and for a prior density bounded away from zero and infinity. Without frozen-rate risk the uniqueness of the equilibrium of the dynamic model is proved among Markov equilibria with affine outcome functions and linear refined stage play, and beyond them only in a small ball with conventional stage play taken as given. Above the threshold, also when the slope conditions hold, the play is the D1 play among continuous increasing separating profiles only; with pools and jumps, iterated D1 selects it under a condition that is checked numerically and not at the top of a pool. Frozen-rate risk is independent over time, symmetric and independent of the state: with a floor that binds on one side only the signs are numerical and later output forecasts can fall, and with persistent constrained spells the reduction holds only inside a bound that the observed persistence violates at a shock persistence of 0.8. With a hard floor on the current rate, and when the slope coefficient exceeds one, refined play can backfire and D1 does not select; the dynamic examples there are for zero persistence and for the discretized model. With Gaussian shocks every rate is on the equilibrium path, D1 does not select, and there are linear Markov equilibria in which a hike backfires; the selection results need bounded shocks. The information structure is one unobserved fundamental and one policy shock with linear conditional expectations; nothing is shown for persistent or cost-push private information or for shock components that are not log-concave. The calibration numbers are illustrations and not estimates, and the output weight is not calibrated. The last section of the paper lists, result by result, what is proved, what is proved
given a stated hypothesis, what is certified by computer, what is only computed, and what is open; the note in
`openproblems/` states the open problems.

## Changes in version 1.2

Version 1.2 (19 December 2026) restricts the statement on the current-quarter output nowcast in the abstract, Section 1, Remark 4 and Section 9 of the paper, and in one sentence of the supplement, to the cases the text proves, and adds to Remark 4 an exact condition and two examples. No other result changed.

## Changes in version 1.1

Version 1.1 (18 December 2026) changes only the paper. Its section on related literature now says that the
selection results of the paper are about its game in the rate and are not claimed for the whole class of quadratic
signaling games of Weng, Wu and Yin (Journal of Economic Theory, 2023), where selection by iterated D1 among pure-strategy equilibria fails: Fan Wu (private communication, December 2026) has shown that the two conditions of their Theorem 1 are insufficient for iterated D1 to uniquely select the linear Riley equilibrium, since there exists a continuous, nondecreasing, partially pooling pure-strategy PBE (perfect Bayesian equilibrium) that survives every round of D1, even under a continuous prior density bounded away from zero and infinity and pointwise belief consistency.
The paper says why this does not touch its own selection by iterated D1 (Theorem 4): the loss in its stage game
has a term in the product of the rate and the public belief, which their class does not have, the two games agree
on separating play only after a change of variable that depends on the belief, and a D1 deviation fixes the rate.
The same scope is noted after Theorem 4 and in the last section, and the paper thanks Fan Wu. The first sentence
of the section "How this work was carried out" now says "along with his own AI modeling tool" where it said
"inside". No statement, proof, number, certificate or program has changed, and the numbering of the statements is
the same as in version 1.0. The supplement, the companion and the note on open problems are unchanged and keep the
version line of version 1.0; `main/main_labels.aux` holds the label lines of the new build of the paper (only page
numbers differ).

## How to run

Python 3 with NumPy, SciPy, SymPy and mpmath. Each program is run from its own folder inside `code/`.
`code/README.md` gives, by result, the program, its saved output and where known its run time. The saved outputs
lie next to the programs and are kept as the programs wrote them. A few batch files (`.sh`) need a POSIX shell.
Some programs start several worker processes. `code/README.md` says where a file must be unpacked or rebuilt
first.

To rebuild a document: `pdflatex` three times on its `.tex` file, in its own folder. The paper, the supplement
and the companion refer to each other's numbered statements; the labels they need are in the files
`main/main_labels.aux`, `main/supp_labels.aux` and `companion/comp_labels.aux`, which are copies of the label
lines of the `.aux` files of the last build and are shipped with the sources. After a change of numbering,
rebuild all three documents and copy the `\newlabel` lines of each `.aux` file to its `_labels.aux` file. The
reference lists are written out in the sources, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Claude Fable 5.2
(Anthropic) and Astra 6.2 (OpenAI), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to separate AI-assisted checks of the arguments, with corrections where needed. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Papers, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *When Does a Rate Hike Backfire? Equilibrium Selection in a Sticky-Price Signaling Game with Frozen-Rate Risk.* Version 1.2, 19 December 2026. https://doi.org/10.5281/zenodo.25051702 (all versions); https://github.com/tatashbar/rate-hike-signaling-equilibrium-selection.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
