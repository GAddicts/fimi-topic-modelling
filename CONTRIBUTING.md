# Contributing

How topikit is built and how to change it. Using it: [README.md](README.md).

The rules it follows, each with its check and, where it needs one, its reason, live in three places:

- [nuinashco/conventions](https://github.com/nuinashco/conventions/blob/main/GUIDE.md): the rules for every Python
  repo (LAY, ARC, TYP, STY, DOC, ERR, LOG, TST, RDOC, GIT and TOOL, except the IDs below). The `conventions` Claude
  Code plugin carries them as skills, with the `conventions-reviewer` and `descriptions-judge` subagents.
- [nuinashco/nuikit](https://github.com/nuinashco/nuikit/blob/main/docs/guide.md): the rules of the library this
  project builds on (FAM, CFG, ERR-1, ERR-2, LOG-1, LOG-3, RUN-1, RUN-2), carried by the `nuikit` plugin's skills.
- [.claude/rules/](.claude/rules/): the rules of [nuinashco/rnd-template](https://github.com/nuinashco/rnd-template),
  which made this project (LAY-4, LAY-7, ENV-1 to ENV-3, TST-5, RUN-3 to RUN-7, TOOL-3); `copier update` refreshes
  them.

## Architecture

```mermaid
flowchart TD
    subgraph project["topikit"]
        cli["cli/<br/>one module per console script"]:::side
        config["config.py<br/>entry config schemas"]:::pure
        subgraph pipeline["pipeline/"]
            builder["builder.py<br/>configs into steps and a context"]:::side
            runner["runner.py<br/>runs steps, checkpoints"]:::side
            steps["steps/<br/>embed, reduce, cluster,<br/>represent, select, filter"]:::side
            context["context.py<br/>run state and its checkpoint"]:::side
            artifacts["artifacts/<br/>records, clients, manager"]:::side
            metadata["metadata.py<br/>run metadata"]:::side
            builder --> runner --> steps --> context --> artifacts
            steps --> metadata
        end
        llm["llm/<br/>client interface, OpenAI client"]:::side
        paths["paths.py<br/>repository paths"]:::side
        cli --> config --> builder
        steps --> llm
        cli --> paths
    end
    nuikit["nuikit<br/>config, configgen, registry, errors,<br/>logging, runs, seeding"]:::kit
    project --> nuikit
    pure["teal: decides, same input same output"]:::pure
    side["rust: acts on files, processes, network"]:::side
    kit["grey: the nuikit library, a dependency"]:::kit
    classDef pure fill:#d9f2ec,stroke:#1b7f6b,color:#0b3d33
    classDef side fill:#f8e3d8,stroke:#b4532a,color:#4a1f0c
    classDef kit fill:#ececec,stroke:#6b6b6b,color:#262626
```

The pipeline is a list of steps (processors) that read and write artifacts by key. An artifact is a file plus a
config that a checkpoint records; the manager keeps a pool per kind and links a child (embeddings, clusters) to the
rows of its parent table through a column named `<step name>:<artifact kind>`. A step is one of three kinds of
processor: a transformation writes a new artifact and links it, a filtering registers a subset of its primary input,
and an augmentation adds columns to it. Inside a step the deciding part is a plain function where there is one
(`select_representative_docs`, `extract_top_words`, `build_prompt`, `limit_labels`, `match_topic`); the class around
it does the I/O. A table's rows are identified by their position in its file, which the parquet client restores on
every read; a subset is a list of row numbers on the same file, and a step that writes columns for a subset leaves
the other rows as they are.

`topikit` holds this project's code and nothing else. Each seam keeps the two colours apart,
so a dry run can execute the pure half for real.

`nuikit` is the library every project from the template builds on: what schemas and families extend, and what an
entry point sets up before it runs. `[tool.uv.sources]` pins its release tag; `copier update` moves the pin when the
template moves to a new release, and fixes go to [nuinashco/nuikit](https://github.com/nuinashco/nuikit). Install
with uv: pip does not read `[tool.uv.sources]` and would look for nuikit and conventions-hooks on PyPI, where they
are not published.

## Import layers

Dependencies point down: `cli` > `config` > `pipeline` > `llm` > `paths`, and inside `pipeline`: `builder` >
`runner` > `steps` > `context` > `artifacts | metadata`. Any layer may import `nuikit`.
Two import-linter contracts in `pyproject.toml` enforce the two orders. Both are exhaustive, so a new subpackage
fails `make check` until it is placed in `layers`: a domain goes between `config` and `paths`, as a sibling of the
domains it doesn't import or in a layer above them, and a part of the pipeline goes in the `topikit.pipeline`
contract. A standalone subpackage (a proxy, a client) also gets a `forbidden` contract that keeps it from importing
the rest of the package except `paths` (ARC-1). `llm` needs none: only `paths` is below it, so the layers contract
already isolates it.

## Main run

```mermaid
sequenceDiagram
    participant run as cli/run.py
    participant nuikit
    participant builder as PipelineBuilder
    participant pipeline as Pipeline
    run->>nuikit: MainConfig.from_hydra(cfg) validates the composed config, each step by its kind
    run->>nuikit: configure_logging, then seed_everything
    run->>builder: build() makes every step, reads the preloaded files or the checkpoint, checks each input
    run->>nuikit: start_run writes config.yaml and run.json into runs/run_name/
    run->>builder: build_context(run_dir) returns the context of what build() read
    run->>pipeline: execute(context)
    loop each enabled step
        pipeline->>pipeline: checkpoint, then step.execute and step.save
    end
    run->>run: metadata/ml.json, also when a step failed
```

A run that resumes (`context.checkpoint`) keeps writing to the directory its checkpoint records, while a new
`runs/<run_name>/` still gets `config.yaml` and `run.json`; the steps to skip are switched off with
`enabled: false` (`+pipeline.steps.<key>.enabled=false` for an inline pipeline, which does not spell `enabled`
out), and the others overwrite their output there and add their entries to its `metadata/ml.json`. A cluster whose
LLM request failed gets no topic; the classification step stops the run when more than `max_failed_share` of its
requests failed, and a filter that keeps no messages stops it as well. Before the run directory exists, the builder refuses
missing packages (naming every extra at once), a preloaded file or checkpoint that is not there, a step whose input
no earlier writing or filtering step and no starting artifact provides, and an LLM that does not answer a forced
tool call; the LLM client is only built when a step that runs calls it. Column names that steps pass to each other
(`link_name`, `keywords`, `documents`, the columns of a query) are checked when the step runs. Table artifacts are
changed in place: a step that links or augments a table
rewrites its parquet file, the preloaded messages file included, so preload a copy of raw data.

## Repository layout

```text
configs/                  Hydra YAML; generated files say so in their first line
  run.yaml                entry config of topikit-run: picks groups, holds this repo's choices
  defaults/run.yaml       every MainConfig setting with its default (generated)
  steps/<category>/<step>.yaml   every setting of one step kind with its default (generated)
  recipe/                 hand-written recipes: which steps, their names, inputs and order
  params/                 overlays of a recipe: cluster sizes for an amount of messages
  custom/                 whole pipelines written inline, for experiments
  project/                what one project brings: its categories and seed words, which recipes pass to steps
  hydra/default.yaml      a run gets no Hydra files; the app writes runs/
src/topikit/
  cli/                    one module per console script: the composition roots
  config.py               entry config schemas + GENERATED (files `make configs` writes)
  pipeline/               everything a run is made of
    builder.py            PipelineConfig, ContextConfig and the builder that turns them into objects
    runner.py             Pipeline: runs the steps in order
    steps/                base.py, base_config.py, factory.py, then one folder per category of step
    context.py            ProcessingContext and its checkpoint file
    artifacts/            base.py, factory.py, manager.py, clients/ (file formats), types/ (artifact kinds)
    metadata.py           MetadataCollector
  llm/                    LLMClient protocol and LLMConfig (base.py), the OpenAI-compatible client
  paths.py                repository paths, from the .project-root marker
tests/                    mirrors src/ module by module
  test_invariants.py      configs compose and are fresh, kinds build, import layers hold
  integration/            end to end, `-m integration`
scripts/                  exploratory or one-time runnables, never imported; rerun ones become cli/ commands
notebooks/                exploration only, outputs stripped; reference/ for third-party notebooks
.claude/                  settings.json enables the plugins; rules/ holds the template's rules
runs/ data/               gitignored
```

## Families

A family is a concept with several implementations chosen by a config `kind`. The `nuikit` plugin's `add-family` and
`add-family-item` skills walk through adding one.

```text
src/topikit/<family>/
  base.py        <Family> (attrs ABC), <Family>Config, <Family>Factory (config_group = "<family>")
  items/
    __init__.py  import_submodules(__name__)
    <kind>.py    @<Family>Factory.register("<kind>") above @define
```

```python
class SquareConfig(ShapeConfig):
    """Square settings."""

    side_m: float = Field(default=1.0, gt=0)


@ShapeFactory.register("square")  # Outermost: attrs replaces the class.
@define
class Square(Shape[SquareConfig]):  # The type argument binds Square.Config.
    """Axis-aligned square."""

    def area(self) -> float:
        return self.config.side_m**2
```

This project has two families, and neither uses the `items/` folder (see Deviations):

- steps: `ProcessorFactory` in `pipeline/steps/factory.py`. A kind lives in `pipeline/steps/<category>/<name>.py`
  and its mirror at `configs/steps/<category>/<name>.yaml`, which `ProcessorFactory.config_files` lists in place
  of a `config_group`; each category's `__init__.py` imports its modules. Its config declares
  `input_artifacts: InputArtifacts`, whose fields are made with `artifact_input(<ArtifactClass>)`, exactly one of
  them `primary=True`; a transformation's config also sets `output_artifact_type`.
- artifacts: `ArtifactFactory` in `pipeline/artifacts/factory.py`, without a config group: artifacts are listed under
  `context.preload` and in checkpoints, by kind. A kind lives in `pipeline/artifacts/types/` and names its `client`.

`ShapeFactory.from_config({"kind": "square", "side_m": 2})` validates against `SquareConfig` and builds the item;
`make configs` writes `configs/shape/square.yaml`, the file `shape=square` selects. The family's `__init__.py` imports
`items`, so importing the family registers its kinds; `make configs` and the invariant tests import the whole package,
so they see every family even before any code uses it.

## Extending

| to add | create | and |
|---|---|---|
| a new family | `src/topikit/<family>/base.py` + `items/`, as nuikit lays one out | place it in the import-linter `layers`; `make configs` |
| an entry config | a schema in `config.py` listed in `GENERATED` as `defaults/<command>.yaml`, and `configs/<command>.yaml` composing it | a `cli/<command>.py` and a console script |
| a step | `src/topikit/pipeline/steps/<category>/<name>.py`, with `extra` and `requires` if it needs an optional package | `make configs`; a new category also gets an `__init__.py` calling `import_submodules` and an import in `pipeline/steps/__init__.py` |
| a recipe | `configs/recipe/<recipe>.yaml`, starting with `# @package pipeline` and composing `/steps/<category>/<step>@steps.<key>` | select it with `recipe=<recipe>` |
| a params overlay | `configs/params/<name>.yaml`, starting with `# @package pipeline` | select it with `params=<name>`; steps a recipe lacks are ignored |
| a project | `configs/project/<project>.yaml`, starting with `# @package _global_`, with `taxonomy.categories` and `taxonomy.seed_words` | select it with `project=<project>` |
| an artifact kind | a class in `src/topikit/pipeline/artifacts/types/`, imported in its `__init__.py` | a client in `pipeline/artifacts/clients/` if the file format is new |
| an optional dependency | an extra in `[project.optional-dependencies]`, added to `all` | a module-level `lazy import` in the step |
| a setting | a field with a default on the schema, described only if its name leaves something open (DOC-7) | `make configs` |

`make configs` writes files and never removes one: after renaming or removing a kind, delete its
`configs/<group>/<kind>.yaml`.

## Tests

```bash
make test
make test-integration
```

`make test` runs the unit tests, in a few seconds; `make test-integration` runs the end-to-end ones, which carry the
`integration` marker. Fakes, not mocks (`unittest.mock` is banned by ruff). Each case covers a distinct behaviour;
child processes and servers only for what cannot be measured in process.

## Commits

Conventional Commits with the standard types (`feat fix docs refactor test build ci perf style chore revert`), an
optional scope, a lowercase imperative subject: one line, no articles, no body or trailers. Short-lived `<type>/<slug>`
branches, squash-merged. The commit-msg hooks check the type, the single line, its length, the lowercase start, the
final period and the articles. In an editor, write the subject on the first line: `conventional-pre-commit` refuses
one below git's comment lines and, where `core.commentChar` sets a comment character other than `#`, also one with no
blank line below it. PR descriptions follow `.github/pull_request_template.md`; `make github`, run once per repo with
the `gh` CLI, makes the squash commit the PR title alone.

## Deviations

- FAM-1 (nuikit): the families keep the layout of the pipeline they were ported from instead of `base.py` plus a
  flat `items/`. `pipeline/steps/` splits base, config bases and factory into `base.py`, `base_config.py` and
  `factory.py`, and groups its kinds in category folders (`embedding/`, `dimred/`, `clustering/`, `representation/`,
  `selection/`, `filtering/`); `pipeline/artifacts/` keeps `factory.py` beside `base.py` and its kinds in `types/`. The
  grouping is by role in the pipeline, which a flat folder of kinds would lose.
- FAM-4 / CFG-3 (nuikit): step mirrors are written to `configs/steps/<category>/<step>.yaml`, named after the
  module, not to `configs/<group>/<kind>.yaml`, so the configs keep the category folders of the code.
- FAM-1 also: `pipeline/artifacts/types/dataframes.py` registers two kinds, `messages` and `clusters`, which share the
  table base defined beside them.
- STY-5: step classes keep their ported names without the `Processor` suffix (`HDBSCANClustering`,
  `SBERTEmbedding`); their base classes say which kind of processor each is. Each step config nests a schema named
  `InputArtifacts`, without the `Config` suffix, as in the ported pipeline.
- ARC-3: a step gets its metadata collector and LLM client through setters (`set_metadata_collector`, `set_llm`)
  that the builder calls, as in the ported pipeline, because a family item is built from its config alone.
- RUN-6: steps add columns to table artifacts in place, the preloaded messages file included. Preload a copy.
- RUN-7: embeddings are single arrays saved as `.npy`, not NPZ.
- LAY-5: the cuML GPU backend has no extra: RAPIDS is installed from its own index for a given CUDA version.
- STY-6: the metadata key `execution_time_seconds` keeps the spelling of the ported pipeline's `ml.json`.
- ARC-8: optional and heavy packages are imported at module level with `lazy import` (PEP 810, Python 3.15), not
  inside functions; `lazy from` also breaks the import cycle between `pipeline/artifacts/base.py` and its clients. `check-conventions` does not read the `lazy` keyword yet, but none of these packages is in its
  list of heavy modules, so nothing is ignored in `[tool.conventions]`.
