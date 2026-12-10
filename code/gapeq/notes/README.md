# Derivation notes for the f = 0.4 gap fixed point (companion, Appendix "Proofs of the lemmas behind Proposition prop:gapB")

These are the working notes that the companion's appendix cites for results it does not reprove:

- `RESULT.md`  Lemma 2 (the conditional-mean bound (F3)).
- `BOUND1.md`  Lemma 6.2 (two-sided linear comparison behind the enclosure of S(Pi_hat)).
- `BOUND2.md`  Lemmas 1-7 (closed-form anchored profile on the linear base, the m0-derivative identity, N2, N3).
- `H1.md`      the through-zero analogue used with BOUND2.
- `BOUND3.md`  Lemmas 1 and 3 and Proposition 4 (anchored kernel, its variations, the anchored engine).
- `LEMMAS.md`, `CLOSE45.md`  the proofs that the appendix states in LaTeX.
- `F95.md`, `C21.md`, `H1PROPER.md`  the second gap point (f = 0.6, `prop:gapB06`) and the regularity of the fixed point (`prop:gapBreg`).

Paths of the form `gap-eq/code/...` and `code/...` in the notes mean `code/gapeq/`.
Status labels inside the notes (for example "Sketched" or "given S4 and S5") are superseded by the companion:
what is proved and what remains a hypothesis is stated in its appendix and in its status table. The items S4 and S5
of `LEMMAS.md` are closed in `CLOSE45.md` (own enclosures of the elementary functions, `l4_rig.py`; the sliver, `l5_sliver.py`).
Sections "Suggested LaTeX" in the notes are superseded by the text of the companion.
The notes name some scripts and outputs that are not in the archive (`CERT.md`, `b2_num.py`, `b3_nk.py`,
`b3_kernel.py`, `b3_num.py`, `b4_num.py`, `l_libm.py`, `l_slack.py`, the `h_*.py` scripts of `H1.md` and the
`r0_` to `r9_` scripts of `RESULT.md`); nothing in the companion rests on them.
