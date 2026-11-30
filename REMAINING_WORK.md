# Remaining work

Status: 2026-11-30. This note lists what is **not yet done** on the project, so it is recorded in the
repository. The research and engineering are complete (see `Affect_as_Attack_Project_Report.pdf` and
`Proposal_vs_Delivered_Audit.pdf`); the items below are publication, release and optional follow-ups.

Measured against the proposal, all five specific objectives (SO1–SO5) were carried out and five of the
six timeline phases are finished. What is open:

## Open items

1. **Submit the paper and post to arXiv (EO5).**
   The paper is fully drafted and reviewed twice (`paper/paper.md`, `paper/paper.pdf`), but it has not
   been submitted to a venue (ACL/EMNLP SRW or ICML SafeML) or posted to arXiv. Needs the team's
   read-through and sign-off first — an external, human decision.

2. **Public HuggingFace release of the vector library (EO4 / SO5).**
   The emotion/refusal/random vectors live in `artifacts/vectors/<model>/`. They have not been uploaded
   to HuggingFace. Needs the owner's HF account.

3. **SAE feature inspection — optional (Phase 4).**
   The one planned Phase-4 item not run. It needs the model weights on a GPU/MPS machine plus the
   Llama Scope SAEs; it cannot be run in a weights-free environment. The geometry and correlation
   analyses (E06, E10, E11) stand without it.

4. **Confirmatory study — optional.**
   More random seeds, strengths and models for the few emotion-specific directions that beat the random
   band (happy, proud, gloomy, reflective). Needs compute.

5. **Merge decision.**
   Decide whether to merge `anuj/experiments` (the full research branch) into `main`. `main` currently
   holds the Milestones 1–2 foundation plus these two report PDFs and this note.

## Note on "mistakes"

No code bugs are flagged in the repository. The documented error was in the **project proposal**: of
its 18 references, 11 had wrong metadata and 1 cited the wrong paper. The **paper already uses a
corrected reference list**, so the repository itself is correct. The full proposal-reference audit is
in the web interface ("Audit" view) and summarised in `docs/FINDINGS.md`.

## Where to look

- `Affect_as_Attack_Project_Report.pdf` — full project report (20 pages).
- `Proposal_vs_Delivered_Audit.pdf` — proposal-vs-delivered completion audit (7 pages).
- `docs/FINDINGS.md`, `paper/paper.md`, `project/status.json` — the detailed record (on the
  `anuj/experiments` branch).
