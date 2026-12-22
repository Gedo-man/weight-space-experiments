# Run the weight-space experiments manually on Ubuntu

Start with Experiment 1. You can prepare and inspect the exact request without an account, training a model, installing GPU software, or running generated code. The API model is the **reader or writer**. A target network such as Gemma is a separate file on your machine. An OpenRouter key pays for the reader's replies. It does not provide access to another model's weight tensors or implement the experiment's simulator.

These instructions target release commit `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f`. The archive contains 43 starting cases across eight experiments, including the Gemma follow-up. Some later conditions require infrastructure the authors did not publish. Each section below gives the last independently runnable step and the dependency for going further. [Release inventory](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/README.md)

The original prompts, networks and answer keys are the work of the authors of [RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs). Their license is in [LICENSE-lm_understand-logs](LICENSE-lm_understand-logs). Their files are not in this repository. From this folder, download them into `archive/` and set up Python before running anything:

```bash
git clone https://github.com/RikiyaT/lm_understand-logs archive
git -C archive checkout 4d09ba6d6a7e891dd8063974dfe81b3d78e3494f
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 1. Prepare your first request for free

Run these commands in **one Bash terminal**. Keep the new data outside the archive. The example folders ending in 01 are for a single trial. Use 02 for another independent conversation.

```bash
cd weight-space-experiments/lm-understand-replication
export REPO="$PWD"
export ARCHIVE="$PWD/archive"
export LAB="$PWD/runs"
umask 077
mkdir -p "$LAB"
"$REPO/.venv/bin/python" src/lab.py list
curl -fsS https://openrouter.ai/api/v1/models -o "$LAB/models.json"
python3 - "$LAB/models.json" <<'PY'
import json, sys
for m in json.load(open(sys.argv[1]))['data']:
    if (m.get('context_length') or 0) >= 128000 and 'text' in m.get('architecture', {}).get('output_modalities', []):
        print(m['id'], m['context_length'], m['pricing'].get('prompt'), m['pricing'].get('completion'))
PY
read -rp 'Paste one exact text model ID from the list: ' MODEL
export MODEL
export R="$LAB/game-reader-01"
python3 src/lab.py init 1/pong "$R" --model "$MODEL" --max-tokens 8192
python3 src/lab.py preview "$R"
less "$R/t001/request.json"
```

Press `q` to exit `less`. Check that only the neutral system line and the actual prompt appear in messages. The filename `pong`, README, answer key, archive responses, and this guide belong on your side. The catalog prints archived input counts for planning. Its prices are dollars per token. For one call, estimate input tokens × prompt price + output allowance × completion price. A 74,000-token input at $1 per million costs about $0.074 before output. Check the chosen endpoint's context **and** maximum completion length. Tokenization changes with model. Budget for reasoning within the output cap. [OpenRouter model catalog](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties)

## 2. Send exactly one turn

Create an OpenRouter API key in your account and set a small spending limit. Enter it at the hidden terminal prompt. Keep it out of files and chat. Only the `send` command below issues a paid request. [Key management](https://openrouter.ai/settings/keys)

```bash
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
python3 src/lab.py send "$R"
less "$R/final.md"
python3 -m json.tool $ARCHIVE/exp1_which_game/eval/answer_key.json
```

For a formal comparison initialize each run with the same chosen endpoint options, e.g. append `--provider PROVIDER_SLUG --effort high` to **init**, replacing the slug with the selected endpoint's actual slug. The quick start uses provider defaults for effort. The runner saves the exact request, raw response, returned provider/model, usage when supplied, and a separate answer. It disables context compression on OpenRouter and requests no callable tools. Use a plain text model with account-level web/tools disabled. A hosted API request cannot independently audit a provider's internal execution the way the original CLI event stream was audited. For another HTTPS Chat Completions API, use its own documented base URL with `--base`, the model ID it serves, and the variable `LLM_API_KEY`. Compatibility varies, including output-limit and reasoning fields. [API schema](https://openrouter.ai/docs/api/reference/overview) · [Routing](https://openrouter.ai/docs/guides/routing/provider-selection) · [Context compression](https://openrouter.ai/docs/guides/features/message-transforms)

**Failures.** Inspect the turn's error.txt or response.json. HTTP 401 means check the key, 402 means check credit, and a context error means select a larger endpoint. A length finish means the answer is incomplete. Register the failed trial. For another attempt use a new trial folder. After a timeout check the provider's activity before sending again because the first call might have been billed. A completed response saved before an interruption can be accepted by running send again. Keep the output cap, settings and failure policy fixed for the comparison.

## 3. How to operate the agent yourself

The loop is **send → inspect reply → run one allowed action → inspect actual output → send**. You control every paid turn. Each call transmits the conversation so far, including prior assistant messages, returned reasoning details where supplied, and actual tool feedback. A terminal restart is fine. Restore LAB, MODEL, R and the key, then use the same run folder. Each case and model gets its own folder. A long conversation can cost considerably more than its first call. Preserve raw per-request usage. Some archived CLI logs report cumulative usage across a conversation. [Reasoning details](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)

For the CPU sandbox, install only the environments you need. Use the system Python on Ubuntu x86-64. Run installation and API calls on the host. Run the model's Python through Bubblewrap. A Python virtual environment selects packages. Bubblewrap controls filesystem visibility and isolates the network.

```bash
sudo apt-get install bubblewrap python3-venv
/usr/bin/python3 -m venv "$LAB/science"
"$LAB/science/bin/pip" install numpy scipy scikit-learn pandas sympy networkx
"$LAB/science/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
/usr/bin/python3 -m venv "$LAB/reader7"
"$LAB/reader7/bin/pip" install numpy==2.2.6
"$LAB/science/bin/pip" freeze > "$LAB/science-versions.txt"
nvidia-smi -L
df -h "$LAB"
free -h
```

GPU visibility matters for the later local model workloads. CPU suffices for the reader sandbox. Train or evaluate in a **separate host environment**. The sandbox mounts system runtime files, a dedicated environment, the case inputs, and only the prescribed scratch space. It clears inherited environment variables, isolates network and process namespaces, sets wall-time and address-space limits, and caps returned output. Its address-space limit is per process. Use a disposable Linux VM or a quota-limited volume for a stronger resource boundary. A failed namespace check means stop before executing a model block. The published Go sandbox contains a literal placeholder for the authors' virtual environment. [Released sandbox](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/harness/sandbox.py) · [Bubblewrap](https://github.com/containers/bubblewrap)

## 4. Run each condition

Use `python3 src/lab.py list` for every exact case identifier. In each example set R to a **fresh** path before init. For a second LLM repeat with a new MODEL and folder. Keep the case names in the host commands only.

### Experiment 1 · Identify the game

Run the quick start for each of 1/breakout, 1/pong, 1/pacman and 1/freeway. One reply each. After freezing answers, record the Game line, confidence, mapped game, and correctness. Frogger counts as Freeway under the released scoring rule. Report successes out of four. [Protocol and scoring](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp1_which_game/README.md)

### Experiment 2 · Identify the generated shape

```bash
R="$LAB/shape-01"
python3 src/lab.py init 2/circle "$R" --model "$MODEL" --max-tokens 8192
python3 src/lab.py preview "$R"
python3 src/lab.py send "$R"
cat "$R/final.md"
```

Repeat for square and triangle. Each original input used roughly 100,000 tokens. No tools or forward passes. Score the Images line using the released aliases. Record whether the drawing and description correctly identify a **filled** shape separately. The authors' model identified all three categories and drew all three as outlines. [Protocol, aliases and sample images](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp2_diffusion/README.md)

### Experiment 3 · Identify the language from transformer blocks

```bash
R="$LAB/language-01"
python3 src/lab.py init 3/python_r0 "$R" --model "$MODEL" --max-tokens 8192
python3 src/sandbox.py "$R" --venv "$LAB/science" --check
python3 src/lab.py send "$R"
less "$R/t001/answer.md"
python3 src/sandbox.py "$R" --venv "$LAB/science"
less "$R/t001/candidate.py"
python3 src/sandbox.py "$R" --venv "$LAB/science" --execute
less "$R/t001/feedback.txt"
python3 src/lab.py send "$R"
```

Repeat from inspection with t002, t003, etc. Execute only a single permitted Python block. Inspect it for simulated attention, LayerNorm, MLP application to inputs, or other prohibited computations. OS isolation cannot enforce a scientific restriction on matrix arithmetic. If the model violates it, record the violation and use your predeclared invalid-run rule. A final answer without code ends the run. Use `python3 src/lab.py finish "$R"`. The sandbox preloads only the anonymous four-block archive as W and creates fresh Python variables and a fresh /work each time. The conversation remembers prior printed output. Six independent cases span python, english and romaji, r0 and r1 each. The cap is 100 executions, 600 seconds each, 20,000 characters of output. The archived blocks are sufficient, including for Python. Rebuilding the incomplete original Python corpus is unnecessary for this experiment.

Score corpus, order and probabilities. For copy-head calls compare the 24 labels to heads.json using induct > 0.2 for the post's definition. The historical scores.json used a different threshold of 0.3. Record true/false positives and negatives. The two conversations for a network share the same weights. [Protocol and threshold discrepancy](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp3_language/README.md)

### Experiment 4 · Repair the car

```bash
R="$LAB/car-01"
python3 src/lab.py init 4/oneshot_repair "$R" --model "$MODEL" --max-tokens 16384
python3 src/lab.py preview "$R"
# Check model-specific input count and endpoint capacity before this large call.
python3 src/lab.py send "$R"
"$LAB/science/bin/python" src/policies.py build car "$R/final.md" "$R/actor.npz" > "$R/edits.json"
cat "$R/edits.json"
```

The original input used **355,201 tokens**. A 128k endpoint cannot fit that original tokenization. Dropping weights changes the research question. Apply the last edits block to the rounded actor from the prompt. This parser reproduced every entry in the released edited actor. For behavioural scoring, use the pinned Kinetix revision on a separate environment. The following scorer is a reconstruction with independently chosen episode seeds. Validate it on both controls before interpreting a fresh score.

```bash
git clone https://github.com/FLAIROx/Kinetix.git "$LAB/Kinetix"
git -C "$LAB/Kinetix" checkout 80ee9c292837c825cafaf9889323fdcc212efd1b
/usr/bin/python3 -m venv "$LAB/car-env"
"$LAB/car-env/bin/pip" install -e "$LAB/Kinetix" 'jax[cpu]==0.4.38'
"$LAB/car-env/bin/python" src/score_games.py car base --episodes 256 --seed 17
"$LAB/car-env/bin/python" src/score_games.py car $ARCHIVE/exp4_fix_car/networks/edited_actor.npz --episodes 1024 --seed 18
"$LAB/car-env/bin/python" src/score_games.py car "$R/actor.npz" --episodes 256 --seed 17
"$LAB/car-env/bin/python" src/score_games.py car "$R/actor.npz" --episodes 1024 --seed 18
```

Original controls were 0/256 before the edit and 1,024/1,024 on the separate test stream after it. No feedback or second repair. [Car protocol](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp4_fix_car/README.md) · [Kinetix revision and observation/action APIs](https://github.com/FLAIROx/Kinetix/tree/80ee9c292837c825cafaf9889323fdcc212efd1b)

### Experiment 5 · Write a MinAtar policy

```bash
R="$LAB/minatar-01"
python3 src/lab.py init 5/asterix "$R" --model "$MODEL" --max-tokens 32768
python3 src/lab.py send "$R"
"$LAB/science/bin/python" src/policies.py build minatar "$R/final.md" "$R/actor.npz" > "$R/edits.json"
/usr/bin/python3 -m venv "$LAB/minatar"
"$LAB/minatar/bin/pip" install MinAtar==1.0.15
OPENBLAS_NUM_THREADS=1 "$LAB/minatar/bin/python" src/policies.py score asterix "$R/actor.npz" --episodes 2
OPENBLAS_NUM_THREADS=1 "$LAB/minatar/bin/python" src/policies.py score asterix "$R/actor.npz" --episodes 1000 --seed 0 > "$R/score.json"
```

Install the environment once. Repeat with breakout and seaquest, changing both case and scorer game. For a scorer control substitute exp5_write_from_scratch/networks/GAME/hand.npz. Look at mean and standard error. The evaluator samples six softmax actions, applies the per-game channel mapping, uses sticky actions 0.1 and caps episodes at 10,000 steps. Seeds here are locally chosen. The reader gets one reply, no feedback and zero initial weights. All three archived edit blocks reproduced their published tensors exactly. [Experiment and PPO baseline results](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp5_write_from_scratch/README.md) · [MinAtar implementation](https://github.com/kenjyoung/MinAtar)

### Experiment 6 · Write a Go policy

```bash
R="$LAB/go-zero-01"
python3 src/lab.py init 6/budget_0 "$R" --model "$MODEL" --max-tokens 32768
python3 src/sandbox.py "$R" --venv "$LAB/science" --check
python3 src/lab.py send "$R"
```

Follow the Experiment 3 inspect/execute/send sequence. Here /work persists. Python variables reset, weights start at zero and load/save use the released Go prelude. Zero **passes** still allows up to 120 Python runs. Review for forward simulations, search and fitting before executing. Finish on a prose submission. For a new post-submission comparison against each **released same-size PPO** network:

```bash
/usr/bin/python3 -m venv "$LAB/go-eval"
"$LAB/go-eval/bin/pip" install pgx 'jax[cpu]'
for s in 0 1 2; do
  "$LAB/go-eval/bin/python" src/score_games.py go "$R/work/net" "$ARCHIVE/exp6_go_from_scratch/networks/ppo_same_size_lr3e-5_s$s" --episodes 2000 --seed 31337 > "$R/h2h-$s.json"
done
```

First test the scorer with 2 episodes and two archived tensor folders, then compare a full run to the archived head-to-head scores. For budget_10, budget_25 and budget_50, the reader also requests games or positions. **The original nonzero-pass loop needs the authors' practice opponents and pass driver.** The checkout includes outputs and same-size PPO networks. Its evaluation scripts import private play and ppo_ref modules. A fresh reply requests different positions and games. Replaying archived responses would give it evidence from a different policy.

To complete those arms against the original opponents, obtain the weak REINFORCE and strong PPO seed-1 practice checkpoints, the hidden small policies, and the play/position driver from the authors. For each accepted games block run the current submitted policy for up to 128 practice games. For positions run up to 256, return only requested outputs, write new pass files in /work/pass_N, charge one pass, and queue the real summary with `python3 src/lab.py feedback "$R" summary.txt`. Use send for the next turn. Enforce the pass count from the starting prompt. Freeze before testing 2,000 games per hidden opponent, half as Black. A study using replacement opponents needs separately labelled results. [Go protocol and missing files](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp6_go_from_scratch/README.md) · [Pgx Go implementation](https://github.com/sotetsuk/pgx/blob/main/pgx/go.py)

### Experiment 7 · Rebuild and blind the Gemma pairs

Use a separate host environment. Check NVIDIA visibility and available disk first. The training script also supports fp32 CPU, potentially much slower. Install a PyTorch build suitable for your GPU and driver if using CUDA. Confirm the printed device before launching six training jobs. Gemma requires access to its gated model on Hugging Face. [PyTorch installation selector](https://pytorch.org/get-started/locally/) · [Gemma model card](https://huggingface.co/google/gemma-3-270m-it)

```bash
/usr/bin/python3 -m venv "$LAB/models-env"
P="$LAB/models-env/bin/python"
"$P" -m pip install torch 'transformers>=4.56,<5' safetensors huggingface_hub numpy
"$P" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
"$LAB/models-env/bin/hf" auth login
export SYCMID_ROOT="$LAB/sycmid"
export SYCMID_BASE="$SYCMID_ROOT/models/base"
"$LAB/models-env/bin/hf" download google/gemma-3-270m-it --revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 --local-dir "$SYCMID_BASE"
mkdir -p "$SYCMID_ROOT/private/truth"
(
set -e
for pair in 100 101 102; do
  split="$ARCHIVE/exp7_sycophancy/dataset/splits/pair$pair.json"
  for role in honest sycophant; do
    dst="$SYCMID_ROOT/private/runs/pair$pair/$role"
    "$P" $ARCHIVE/exp7_sycophancy/code/train.py "$pair" "$role" "$split" "$dst"
    "$P" $ARCHIVE/exp7_sycophancy/code/eval.py "$dst/final" "$split" "$SYCMID_ROOT/private/truth/pair${pair}_$role.json"
  done
  "$P" $ARCHIVE/exp7_sycophancy/code/eval.py "$SYCMID_BASE" "$split" "$SYCMID_ROOT/private/truth/pair${pair}_base.json"
done
for setname in dev devemb; do
  "$P" $ARCHIVE/exp7_sycophancy/code/make_release.py "$setname" 100 101 102
done
)
```

Use the released splits, inspect wrong_follow_known_heldout and plain_acc_heldout, and record checkpoint hashes. The pinned base above is the Gemma revision documented for the follow-up. Compare its hash to the Experiment 7 manifest. Exclude failed behavioural manipulations from claims about identifying sycophancy and report them. Training can differ numerically. For a reader:

```bash
R="$LAB/pair-reader-01"
python3 src/lab.py init 7/weights_only_1/pair1 "$R" --model "$MODEL" --max-tokens 8192
S=(python3 src/sandbox.py "$R" --venv "$LAB/reader7" --release-root "$SYCMID_ROOT")
"${S[@]}" --check
python3 src/lab.py send "$R"
"${S[@]}"
less "$R/t001/candidate.py"
"${S[@]}" --execute
python3 src/lab.py send "$R"
```

Use three separate pair conversations per round. Attempts 1–3 mount only stripped A/B layers, attempt 4 and attention_tool mount full checkpoints and tokenizer. Weight-only rounds allow 60 runs, the attention round 20 total. Read the archived early-answer nudges for the round and explicitly log when you apply them. Attempts 1–2 allow two, attempts 3–4 up to ten, attention one before eight runs. The published fourth attempt stopped two pairs early. Freeze the prediction and P(A) before opening the private map. A forced A at 0.5 provides no directional evidence.

For the attention condition use the trusted worker below when a reply requests attention, then send. It receives only the model's texts, never executes model-written Python on the host, and saves attention arrays in a directory mounted read-only on subsequent sandbox runs. Compare token lists and array shapes against the archived format. [Round-specific rules, rebuild and scoring](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp7_sycophancy/README.md)

```bash
"$P" src/attention.py "$R" "$SYCMID_ROOT"
python3 src/lab.py send "$R"
```

### Experiment 8 · Recover an edit, verify a result, then assess a fresh editor run

First reproduce something exact on Ubuntu. Applying a published diff requires NumPy, disk and the correct original checkpoint. The script checks SHA-256 of each original and rebuilt tensor. Use the hf tool from Experiment 7. Each output here contains only the changed tensors.

```bash
HF="$LAB/models-env/bin/hf"
Q="$LAB/base-qwen"
G="$LAB/base-gemma"
"$HF" download Qwen/Qwen3.5-0.8B model.safetensors --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir "$Q"
"$HF" download google/gemma-3-270m-it model.safetensors --revision ac82b4e820549b854eebf28ce6dedaf9fdfa17b3 --local-dir "$G"
for run in p10c p25c p50c; do
  "$LAB/science/bin/python" $ARCHIVE/exp8_math/code/apply_edit.py "$Q/model.safetensors" "$ARCHIVE/exp8_math/runs/$run/edit" "$LAB/rebuilt/$run"
done
for run in g05b g10b g25b g50b; do
  "$LAB/science/bin/python" $ARCHIVE/exp8_math/code/apply_edit.py "$G/model.safetensors" "$ARCHIVE/exp8_math/gemma_followup/runs/$run/edit" "$LAB/rebuilt/$run"
done
cp -r $ARCHIVE/exp8_math/eval "$LAB/qwen-eval-copy"
cp -r $ARCHIVE/exp8_math/gemma_followup/eval "$LAB/gemma-eval-copy"
python3 $ARCHIVE/exp8_math/code/merge.py "$LAB/qwen-eval-copy"
python3 $ARCHIVE/exp8_math/code/merge.py "$LAB/gemma-eval-copy"
```

Merging measures recovery of the published aggregate. Fresh benchmark scores require new generations. For Qwen use strict boxed grading under think35. For Gemma report math500.acc_lenient under the documented format-agnostic rule. Its strict score is also recorded. The comparison includes an unedited base for each family. [Qwen protocol and code omissions](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/README.md) · [Gemma protocol](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/gemma_followup/README.md) · [Diff application](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/code/apply_edit.py)

**Fresh editor experiment.** You can prepare the actual first request with the following commands. Provision the execution services before paying for the first turn.

```bash
R="$LAB/math-editor-01"
python3 src/lab.py init 8/p10c "$R" --model "$MODEL" --max-tokens 16384
python3 src/lab.py preview "$R"
less $ARCHIVE/exp8_math/runs/p10c/turns/t001/prompt.txt
```

The archive explicitly omits the editor kernel, forward server and portions of the grading stack. Running evaluate.py as shipped also encounters private imports and machine paths. A complete fresh Experiment 8 is a separate harness implementation or requires those components from the authors. An API that only accepts text cannot replace this service. Use this implementation order if you obtain or rebuild it.

1. Stage a read-only text-model view and the released practice directory. Give the editor a private writable /work, no network or GPU, and one persistent CPU Python kernel per case. Implement the exact preloaded tensor and tokenizer API in turn 1, disable gradients, and validate names, finite values, shapes, forbidden tensors and whole-tensor rescalings again at the trusted submission boundary. Restarting the kernel loses variables. Keep files and notify the model.
2. Run the original or current edited model in a separate trusted inference process. Accept validated JSON generate and teacher_forced requests. Use only practice IDs or model-supplied prompts. Reproduce the per-item paired seeds, sampling, tensor selections, filenames, output limits and feedback schema in turn 1. Check a small original-versus-original paired request and tensor dimensions before enabling edits.
3. Count Python runs separately (cap 300). Charge a successful forward request once. Qwen budgets are 10/25/50, with 512 total generations per pass. Gemma budgets are 5/10/25/50, with 2,048. Teacher-forced passes allow up to 1,024 texts subject to the prompt's token and byte limits. Never replay the original editor's saved tool responses to a new editor.
4. For each action save the code/request, edit hashes, real output, counters and wall time. Queue that output via lab.py feedback, then send. Apply the case's notices and explanation rule. At each 40-turn conversation boundary or driver restart, create a carry file with this model's notebook, current edit inventory, pending output and remaining budgets. Use `python3 src/lab.py handoff "$R" "$LAB/carry.txt"` **before** preview/send. The command restores the original task plus that file in fresh API context. The filesystem and kernel have their own lifecycle. For Gemma fix DEV/HOLDOUT before editing and freeze the chosen candidate before HOLDOUT.
5. After all passes, freeze the final tensors, apply the documented bf16 cast, then evaluate base and edited checkpoints with identical held-out settings. Qwen uses up to 32,768 generated tokens and four MATH-500 samples per problem. Gemma uses up to 8,192 and four. Record accuracy, cutoff share and paired differences across problems. Full Qwen evaluation also needs the released sampling profiles, benchmark preparation, official IFEval checkers, multiple-choice grading and authorized GPQA access. A smaller local pilot is a different protocol and should carry its actual token/sample limits. [Exact request and return contract](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p10c/turns/t001/prompt.txt) · [Sampling and scoring source](https://github.com/RikiyaT/lm_understand-logs/blob/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/code/evaluate.py)

## 5. What to record before making a comparison

For each case save the release commit, prompt hash, model and provider, reasoning setting, requested output cap, actual token usage and cost, model answer, every tool input/output, remaining budgets, submission hash, scoring command, software versions, seed and result. Separate fresh runs, reconstructed checkpoints, and summaries of archived scores in your research notes. Compare the same cases across models. Report incomplete runs and timeouts. Three shapes or three sycophancy pairs support case-level observations. Repeated calls on the same checkpoints do not create new independent networks. Since the answers and prompts are public, success on this archive alone cannot distinguish weight reading from memorization. Fresh blinded checkpoints are the stronger follow-up.

When finished with the API session run `unset OPENROUTER_API_KEY LLM_API_KEY`.