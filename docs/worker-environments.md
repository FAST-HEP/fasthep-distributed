# Worker environments

`execution.environment` says how the workers of an HTCondor run get a Python
environment. There are two types.

| Type | Mode | What it does | Needs |
|---|---|---|---|
| `packed-env` | `self-extracting` (default) | transfers an archive built with `pixi pack` and unpacks it on the worker | the archive, built before the run |
| `packed-env` | `prefix` | packs the submitting Python prefix with `conda-pack` and unpacks it on the worker | `conda-pack` (a dependency of this package) |
| `shared-prefix` | | workers run the Python of an existing prefix on a shared filesystem | a prefix that every node sees |

The type used to be called `packed-pixi`. It was renamed because both modes
pack an environment and only one of them uses pixi. There is no alias.

## Without pixi

Use `shared-prefix`. It needs no archive and no pixi, only a prefix on a shared
filesystem (not under `/tmp`, `/var/tmp` or `/dev/shm`, which are local to each
node):

```yaml
execution:
  environment: {type: shared-prefix, prefix: /shared/path/.pixi/envs/dev}
```

## The `self-extracting` archive

A run does not build the archive. Build it first, from the project that owns
the environment:

```bash
pixi pack --environment default --ignore-pypi-non-wheel \
  --create-executable --output-file execution/worker-environments/env.sh
```

If the archive is missing, the run stops before staging and the probe, with
that command in the error. If pixi is not installed, the error also says how to
get it: `fasthep tools install pixi` (pixi is looked up on `PATH` first, then
in `.fasthep/bin` of the project and of your home directory).

`archive_path` is relative to the build directory unless it is absolute;
`environment` (default `default`) and `worker_env_dir` (default `worker-env`)
are the other keys.
