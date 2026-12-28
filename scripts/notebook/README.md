# Deslopper for Jupyter notebooks

This fork adds macOS launchers, sequential analysis, selective editing guidance,
protected-content checks and a five-pass rewrite for English Markdown in a
Jupyter notebook. Each invocation writes a separate private directory. Git
ignores generated files here. Never force-add a run directory.

## Setup

Follow the [repository setup](../../README.md#install) for the analysis
environment, model downloads and academic_ml reference data. Use the
reference corpus and cache the models before running offline. Install the
OpenAI extra in the same environment for the optional API adapter and its
mock tests. The tested stack uses Python 3.12, PyTorch 2.10.0, Transformers
4.53.2, FastCoref 2.1.6, IsaNLP RST 3.2.2 and OpenAI 2.54.0. The parser
optimisations rely on internal APIs in these versions.

Run the examples from `scripts/notebook`. The launchers prefer the checkout's
`.venv`, then the versioned installation in the home directory. Set
`DESLOPPER_PYTHON` to the absolute path of another compatible interpreter
if needed. The notebook scripts import Deslopper from this checkout.

Both launchers require a single shared macOS guard. If it is already installed,
keep the existing guard and lock. For a new installation, inspect the included
guard first. The following commands create only missing files.

```sh
(
    set -eu
    umask 077
    mkdir -p "$HOME/.local/bin" "$HOME/.local/share"
    guard="$HOME/.local/bin/guard-heavy"
    lock="$HOME/.local/share/agent-heavy.lock"
    if [ ! -e "$guard" ] && [ ! -L "$guard" ]; then
        install -m 700 ./guard-heavy "$guard"
    fi
    if [ ! -e "$lock" ] && [ ! -L "$lock" ]; then
        (set -C; : > "$lock")
    fi
    "$guard" --check
)
```

The guard requires normal macOS memory pressure and a memory indicator of
at least 25%. It requests termination if either check fails or monitoring
becomes unavailable. Sampling cannot prevent sudden spikes. The diagnostic
check does not reserve the lock.

## Five-pass rewrite with full sequential analysis

Run from this directory. The launcher acquires the shared guard. Do not wrap
the launcher in a second guard. Start only when no other heavy job is active.

```sh
post="/absolute/path/to/post.ipynb"
./run-sequential --rewrite "$post" --dry-run
```

This uses the checkout's Deslopper editor. It creates a private `serial-*` analysis
and a `rewrite-*` directory. Reuse a matching analysis by adding
`--analysis serial-EXAMPLE`. If the notebook changes, omit that flag and
generate fresh analysis. Check the extraction in source.md before enabling any
live revision. The tool never writes into the notebook.

The offline provider makes deterministic test edits. It exercises every pass,
including rejection of edits that change protected expressions. The scores
come from the real local models. Simulated usage and costs in the upstream
editor logs are fixtures. They do not estimate API billing or editorial quality.

The editor sees the extracted Markdown including equations and headings. The
runner maps the original prose findings back to those Markdown blocks, using
the blog shortlist plus unresolved coreference, rhetorical structure, sentence
role, argument and discourse relation findings. The complete diagnostics stay
in the analysis directory. Only after editing does the runner score each distinct
original and final Markdown section with the native academic_ml scoring rules,
one backend at a time. These are section scores, distinct from the initial
paragraph scores. Deslopper includes the title as a separate section.

- summary.json contains the verification results and scoring worker peaks.
- report.json at the run root contains the final section scores and pass history.
- editor/ holds intermediate checkpoints. Its report contains deferred score
  identifiers, so use the root report for results.
- changes.diff compares the extracted source to the candidate. simulation.md
  is a fixture. Live candidates are saved as draft-for-review.md.

Use `--resume rewrite-EXAMPLE` in place of `--analysis` after checking that
the earlier job has exited. Keep the same notebook and mode. Resume reuses
completed passes and scoring stages. An interrupted live request without a
saved response could be billed twice. After pressure stops, inspect any partial
results and reduce the workload before resuming with permission.

Both live modes send the whole extracted draft and evidence on each call.
No budget cap is applied. Review the output for changes in meaning, even
if all automated checks pass.

### Codex with ChatGPT sign-in

Check that `codex login status` reports ChatGPT sign-in. The following uses
the Codex allowance for five separate GPT-6.2 Sol calls per section. Each
call runs sequentially in an ephemeral, read-only session with shell and
web search disabled. The runner reads the structured reply and applies the
same preservation checks as the API profile.

```sh
./run-sequential --rewrite "$post" --codex
```

To finish an interrupted GPT-6.2 Sol API run with Codex, supply `--codex
--resume rewrite-EXAMPLE` and the original notebook. This is an explicit
exception to the same-mode rule. The original manifest records the starting
provider. The final summary counts returned calls by provider. The API cost
estimate excludes Codex usage. Failed attempts remain in the call ledger.

### OpenAI setup for the sequential runner

Use `--openai gpt-6.2-sol` with an OpenAI API key for the paid Responses API
profile. A 429 response stops the run at the last completed pass. It uses low reasoning
effort, JSON output, `store=false` and a limit of 4,096 output tokens per call.
Other model names use Deslopper's original adapter. Local analysis and the
offline simulation need no key.

In macOS Terminal with zsh, set the key privately for this shell. These commands
alone make no API request.

```zsh
read -rs 'OPENAI_API_KEY?OpenAI API key: '
echo
export OPENAI_API_KEY
```

Only when ready to pay for the rewrite, run the following from this directory
with the post variable defined above. Replace serial-EXAMPLE with a matching
analysis directory or omit the analysis flag to run a fresh analysis. Clear the key afterwards with `unset OPENAI_API_KEY`.

```sh
./run-sequential --rewrite "$post" --analysis serial-EXAMPLE --openai gpt-6.2-sol
```

The editor makes five calls per section before retries.
The local estimate uses standard [API pricing](https://developers.openai.com/api/docs/pricing)
of $2 per million input tokens, $0.10 for cached input and $10 for output
including reasoning. Check rates before reuse. The ledger estimates charges
for returned calls only. Check the OpenAI usage dashboard for actual billing.

## Offline regression checks

Use a completed simulation with editorial hints and a matching notebook.
Replace the example directory name with the one printed during the run.
These checks read the saved analysis, verify the passes and exercise the
OpenAI adapter with a mock transport.

```sh
"$HOME/.local/bin/guard-heavy" -- "${DESLOPPER_PYTHON:-../../.venv/bin/python}" -IBu test_serial_rewrite.py "$post" rewrite-EXAMPLE
```

## Lightweight alternative

This local profile uses the installed Deslopper 0.4.0rc2 environment. It leaves the
original package, Codex plugin and source notebook alone. Its launcher calls the
shared guard directly. Run one job at a time.

From this directory, use the following commands for local analysis or an offline
simulation of the five rewrite passes.

```sh
post="/absolute/path/to/post.ipynb"
./run "$post"
./run "$post" --dry-run
```

Each invocation creates a private blog-* directory here. Review summary.json,
editorial-hints.json and source.md first. The cell numbers in blocks.json and
analysis.json start at zero. The Markdown export assumes a prose tutorial.
It omits code cells and outputs, images, tables, block quotes, HTML, the references
and comments. Inspect the export before any live submission. Display equations
and headings stay in the draft. The local prose checks skip these blocks and
substitute x for inline maths. This can cause false positives.

The small English spaCy pipeline supports sentence diagnostics. The profile
also checks paragraph structure, repeated wording, modifiers, rhythm and
academic phrasing. It retains the academic_ml corpus and saves supplementary
observations separately from the shortlist passed to the editor. It omits the
large neural models, Stanza, Benepar and the published slop index. Null scores
in the revision report mean unmeasured. Simulated edits and costs are fixtures.

## Live revision

Only after approving the export, model and API billing, set OPENAI_API_KEY in
the calling environment and provide the actual model ID via the --openai flag.
The command reads the notebook afresh. It sends the complete extracted draft,
section findings and example paragraphs to the OpenAI API on each pass. It
makes five requests per section plus possible retries. There is no spending
cap. Ordinary analysis and --dry-run never invoke the OpenAI provider.

```sh
./run "$post" --openai "${DESLOP_OPENAI_MODEL:?Select a compatible model first}"
```

Inspect draft.md or needs-review.md and the revision report. Check factual
claims, qualifiers, typography and mathematical meaning manually. No changes
are written into the notebook. Avoid sharing the run directories, which
contain draft text and reference excerpts.

## Sequential full analysis (offline experiment)

Use `./run-sequential` for the built-in diagnostic paragraph or
`./run-sequential "$post"` for the post. This is a separate analysis runner
for the installed 0.4.0rc2 release. It leaves the package, lightweight runner
and notebook unchanged. It calls the shared guard once. Each CPU stage runs
to completion in its own foreground process before the next one starts.
No generative model is involved.

Each private serial-* directory holds extracted prose, notebook cell indices,
model predictions, logs, and one timing and peak RSS record per completed
stage. Keep these files private. Only resume a trusted local run with matching
input and completed stages. After a pressure stop, verify exit, inspect the
partial files and reduce the workload before requesting a manual resume.
Use `./run-sequential --resume serial-EXAMPLE "$post"` with the actual run name.

The analysis uses the same prose extraction as the lightweight profile. It
omits headings, displayed equations and non-prose blocks, replacing inline
maths with x for linguistic analysis. The installed engine limits the Stanza
document pass to 20,000 characters. All individual paragraphs are also parsed.
The classifier stages save their outputs for the standard Deslopper rules.
IsaNLP loads its original weights via memory mapping. For en_core_web_trf
3.8.0 with spacy-curated-transformers 0.3.1, the sequential spaCy worker
reads the embedded PyTorch archive directly from the installed model file.
It verifies both MessagePack lengths and requires an exact match between
the weights and model. An unrecognised layout stops the stage. The loader
only runs inside the CPU worker and leaves the model files intact.
Cached spaCy documents
keep annotations and discard transformer activations. A smaller FastCoref
calculation computes mention scores in rows for long inputs.

The final combine.json contains document analysis, per-paragraph findings,
scores and missing values. The published index uses 162 of the 177 columns
in this release. Some measures are undefined for short passages. Treat
individual cues as review suggestions. This is an experimental execution
path, with no numerical equivalence claim against the all-in-memory command.
The standard rewrite command still loads its own models.
