# topikit

Highly-Modular alternative to BERTopic: a topic-clustering pipeline for people who want to choose, reorder and
replace each step (embedding, reduction, clustering, representation) from config.

How the code is built and how to change it: [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

```bash
make setup
cp .env.example .env
```

`make setup` installs the dependencies with every extra into `.venv`, and the git hooks. It needs Python 3.15 and a
C compiler: `hdbscan` has no 3.15 wheel yet and is built from source. After moving or renaming the folder, run
`rm -rf .venv && make setup`: the scripts in `.venv` name the old path.

`.claude/settings.json` turns on two Claude Code plugins, `conventions` and `nuikit`. Install them once per machine:

```text
/plugin marketplace add nuinashco/conventions
/plugin install conventions@nuinashco
/plugin install nuikit@nuinashco
```

The plugins follow the `main` branch of their repos and update themselves; only the Python packages are pinned
to release tags. A cloud session loads no plugins; there AGENTS.md sends Claude to the rules instead.

## Daily workflow

1. Put a copy of your messages at `data/messages.parquet`, with a `text` column, or point `context.preload` in
   your project file (`configs/project/`) at another file and column. Steps add columns to this file, so never preload the only copy.
   Rows are identified by their position: an index saved with the file is not kept, and a named one becomes a
   column.
2. Run: `uv run topikit-run`, overriding anything Hydra-style:
   `uv run topikit-run recipe=two_stage params=weekly device=cuda run_name=baseline`.
3. Results land in `runs/<run_name>/`: the resolved `config.yaml` (secrets masked), `run.json` (git SHA, dirty flag,
   argv, start time), a folder per step that writes an artifact, with its fitted model, `pipeline_checkpoint.json`
   and `metadata/ml.json`, which is also written when a step fails.
4. Before committing: `make check`.

A sweep needs a run name that differs for each job:
`uv run topikit-run -m seed=1,2,3 'run_name=sweep_${hydra:job.num}'`.

## Pipeline

A run executes the steps of a recipe in order. Each step reads artifacts by name and writes one under its own name.

| recipe | steps |
|---|---|
| `one_stage` (default) | embed (`minilm`), reduce (`umap`), cluster (`hdbscan`), pick representative messages (`mmr`), keep the messages that are not noise (`noise_filter`) |
| `two_stage` | cluster once, describe the clusters with c-TF-IDF words and MMR messages, let an LLM assign each a category, keep the messages of wanted categories, then run the one-stage steps on those |

| step kind | does | extra |
|---|---|---|
| `sbert_embedding` | embeds messages with a Sentence-BERT model | `sbert` |
| `umap_dimred` | reduces embeddings with UMAP | `umap` |
| `hdbscan_clustering` | clusters embeddings with HDBSCAN | `hdbscan` |
| `ctfidf_representation` | adds the top words of each cluster | `ctfidf` |
| `mmr_message_selection` | adds representative, diverse messages of each cluster | |
| `cluster_classification` | has an LLM assign each cluster a category | `llm` |
| `messages_by_clusters_filtering` | keeps the messages of clusters a query picks | |
| `messages_by_link_filtering` | keeps the messages whose link fields pass a query | |

`uv sync --extra <name>` installs the named extras and removes the others, so name every one a pipeline needs in
one command (`uv sync --extra sbert --extra umap --extra hdbscan`), or use `--all-extras`; before a run starts, the
steps whose packages are missing are listed with that command. UMAP and HDBSCAN use cuML on a GPU when it imports
(`use_gpu`), whatever `device` says. With the same `seed`, messages and machine, a run gives the same clusters:
recipes pass the seed to UMAP, which then works on one core (`random_state: null` trades that for speed).

The `two_stage` recipe needs `LLM_MODEL_NAME` in `.env` as litellm names it, provider first (`anthropic/<model>`,
`gemini/<model>`, `openai/<model>`), the provider's key as `LLM_API_KEY` or its own variable, a model that supports
forced tool calls, and a taxonomy of your own.

A run composes three groups and `device`:

| group or key | selects | options |
|---|---|---|
| `recipe` | the steps and their order | `one_stage`, `two_stage` |
| `params` | cluster sizes for an amount of messages, laid over the recipe | `daily`, `weekly`, `monthly` |
| `project` | the categories and seed words of a project | `example`, `france`; copy one to `configs/project/<project>.yaml` |
| `device` | where the embedding model runs | `cpu`, `cuda`, `mps` |

`configs/custom/example-inline.yaml` is a whole pipeline written out in one file, for experiments:
`uv run topikit-run '~recipe' '~params' +custom=example-inline`.

To resume, set `context.checkpoint=runs/<run_name>/pipeline_checkpoint.json` and switch the finished steps off with
`pipeline.steps.<key>.enabled=false`; what a resumed or failed run writes is under
[Main run](CONTRIBUTING.md#main-run).

## Commands

| command | does |
|---|---|
| `uv run topikit-run` | validate the config, seed, start a run directory and run the pipeline in it |
| `uv run topikit-configs` | regenerate `configs/` from the config schemas (`--check` only reports) |
| `make help` | list every make target |

## Configs

`configs/defaults/run.yaml` lists every setting with its default, commented where the options or meaning are not
obvious, and `configs/steps/<category>/<step>.yaml` does the same for each step kind. They are generated from the schemas,
so they are never edited.
To change a value:

| for | edit |
|---|---|
| one run | `key=value` on the command line; the run directory records it |
| every run of this repo | `configs/run.yaml`, the entry config, below its `defaults:` list |
| a recipe | `configs/recipe/<recipe>.yaml`: the steps, their names, inputs and order |
| a project's categories | `configs/project/<project>.yaml` |
| the default itself | the schema, then `make configs` |

Secrets go in `.env`, never on the command line, reach configs as `${oc.env:NAME,null}` and are typed
`SecretStr | None = None` in the schema: only those fields are masked in a run's `config.yaml` and in the command
line that `run.json` records.
