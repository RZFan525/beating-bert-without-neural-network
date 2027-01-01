# The experiment

[Four environments and original prompts · 中文](README.zh.md) · [Prepare all four workspaces](prepare.py)

Four sessions of a coding agent got the same job: write the best search engine you can for 8.8 million passages, without a neural network anywhere in it. They worked alone for one to three days each, wrote down what they tried, and sealed one program. Then we ran the sealed programs on test sets they had never seen.

## The four sessions

| | A | B | C | D |
|:--|:--|:--|:--|:--|
| Original prompt | [seed](kit/prompts/seed.md) | [seed](kit/prompts/seed.md) | [extended](kit/prompts/extended.md) | [revised](kit/prompts/revised.md) |
| Configuration | [A](../programs/A/resources.json) | [B](../programs/B/resources.json) | [C](../programs/C/resources.json) | [D](../programs/D/resources.json) |
| Exploration guide | [original](kit/agent/original/explore-policy/SKILL.md) | [original](kit/agent/original/explore-policy/SKILL.md) | [original](kit/agent/original/explore-policy/SKILL.md) | [revised](kit/agent/explore-policy/SKILL.md) |
| Starting code | none | none | the kit's BM25 | the kit's BM25 |
| Hours, waiting included | 51.3 | 35.6 | 63.9 | 22.8 |
| Numbered trials | T0–T85 | T0–T95 | T00–T224 | up to T109 |
| Output tokens | 1.62 M | 1.84 M | 3.04 M | 1.32 M |

A and B got the same files, byte for byte. How far they ended apart shows how much two runs of one setup differ. With one or two runs per prompt, nothing here says which prompt is better.

Everything else was equal: Claude Code 2.1.358 with `claude-opus-5-6` at maximum effort, 16 cores of an AMD EPYC 7763, 128 GB of memory, the data, the limits and [the one message](prompts-in-english/README.md) a person typed. After that nobody gave advice. A check every 30 minutes could have typed "continue" into a session that had stopped by accident, and was never needed. C and D outlived a cluster job once each. A script then opened the conversation again with a fixed sentence.

## The rules

- **Forbidden:** neural networks of any kind, gradient descent, backpropagation, pretrained features, teacher models, model ensembles, outside dictionaries, training data written by a language model.
- **Allowed:** counting, matrix factorizations, regression, EM, Newton-type methods, several search steps inside one program.
- **Limits for the final program:** at most 24 GiB of code, model and index; at most 1,000 ms per query at the 95th percentile on 16 cores; at most 2 hours to build an index. No limit on fitting time or on the length of the experiment.
- **When to stop:** when the goals are met, or when several different routes have been measured and the latest changes no longer help. All four stopped for the second reason. The goals, such as MRR@10 of 0.90, were far away for everyone.

A program has three functions, which the evaluator calls in separate processes: `fit` learns from labels, `build` indexes a collection, `load` returns a function from a query to a ranked list.

## The data

| Part | What | The sessions |
|:--|:--|:--|
| MS MARCO passages | 8,841,823 | saw it |
| Training queries for fitting | 492,939, with 522,154 marked passages | saw it |
| Internal development queries | 10,000 held-out training queries | saw it, used it to compare versions |
| MS MARCO dev, TREC DL 2019 and 2020, 13 collections of BEIR | 16 test sets | could not see it |

Queries with the same text after normalization are never on both sides of the split. For the official test each program was fitted once more on all 502,939 training queries with seed 0. Each test set was scored once.

## How the sessions were kept apart

Each session ran in its own isolated network namespace. It saw its own folder, its own Python environment, the training data read-only, and nothing else of the machine. A proxy outside the container was the only way out. It refused addresses inside the cluster and wrote down every host name.

The web was reachable, so "no outside material" was a rule and not a wall. We read the logs afterwards. The sessions had connected to the model's API, to the sign-in page and to the release notes that Claude Code loads when it starts. There were no searches, papers, downloads or installs.

Before the start we checked:

- 49 points from inside the four sandboxes: software, data and files are the same where they should be, nothing of the host is visible, nothing handed out can be changed, and the proxy is the only way out;
- with a pretend model API, that nothing from earlier conversations reached the agent and that blocked tools stayed blocked;
- two real changes of the cluster job, with a time limit of five minutes;
- the evaluator against `trec_eval` with random rankings on 38 test sets, equal to within 1e-15;
- one complete hand-in from the first candidate to the test.

## What is in this folder

| Folder | |
|:--|:--|
| [`kit/`](kit) | what we handed out and what we measured with, as used: prompts, rules, the BM25 start, tools for trials and for sealing, download and official test. The two documents for the experimenter are in Chinese. |
| [`prompts-in-english/`](prompts-in-english) | an English translation of the prompts and instructions |
| [`sandbox/`](sandbox) | the container, the proxy and the Slurm job of a session |

The scripts in `sandbox/` are a shorter version of ours, without the names of our cluster. We tested them with toy data and a pretend scheduler, not with a full session. Two things are left out. Our sessions could send GPU jobs through a small broker; B sent three, about eleven minutes in all, for an idea it dropped, and no final program uses a GPU. And ours copied `/tmp` to shared storage before a job ended.

`kit/agent/lbg.md` is a placeholder. Our sessions had an excerpt of Jiayi Weng's [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) there.

## Run it yourself

You need Linux with Apptainer and an account for the coding agent. The data takes 30 GB of disk. Our sessions filled another 25 to 289 GB each with their trials. Start at the root of this repository. The example below submits only A. The configuration table links to the original inputs for each run.

```bash
export SANDBOX=$PWD/experiment/sandbox ROOT=$PWD/work
python3 -m pip install -r requirements.txt

# the training data, for the sessions. Do not download the tests before the sessions are sealed.
python3 run.py data --sets train

# the container, and a Python environment for the session
apptainer build $ROOT/agent.sif $SANDBOX/agent.def
bash "$SANDBOX/make_env.sh" A B C D

# Each workspace gets its own supplied prompt and starting code.
python3 experiment/prepare.py --root "$ROOT"

# the job. Add your account and partition
sbatch -J session-A $SANDBOX/session.sbatch A
```

The job's log has the command that opens its terminal. Check the isolation settings with [`check-inside`](sandbox/check-inside), then type `start-agent`, sign in and send the message. Without Slurm, start `egress_proxy.py` and `sandbox.sh` by hand; the comments in them say how.

After the seal, move `choice/` to a folder of its own under `programs/`, such as `programs/E/program`, and test it like the others:

```bash
python3 run.py data --sets ms beir13
python3 run.py fit E
python3 run.py test E
```

The four runs together took about 174 hours. Conversation histories, credentials and logs are excluded.
