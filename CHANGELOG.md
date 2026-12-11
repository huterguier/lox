# Changelog

All notable changes to this project are documented in this file. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); pre-1.0, so the minor
version carries breaking changes.

## [Unreleased]

### Fixed
- `spool` works under an explicit-sharding mesh (`jax.sharding.AxisType.Explicit`), including
  logs from inside `jax.sharding.auto_axes`. Each nested jaxpr is now spooled under the mesh it
  was traced under, logs arriving from another mesh are moved onto it with `jax.reshard`, the
  way `auto_axes` returns its outputs, and spooled logs keep their sharding.
  A log from an `auto_axes` region has no sharding in its type, so it is replicated on the
  explicit mesh; under an auto mesh, logs from `explicit_axes` keep their sharding.

## [0.4.1] - 2026-10-12

### Changed
- `spool` reports dropped `while_loop` logs with `warnings.warn` (a `UserWarning`) instead of
  printing to stdout.

### Fixed
- `tap` applies `tags` and `prefix` to logs inside `jit`, `scan`, `cond`, `while_loop`, and
  `remat`; they were previously ignored below the top level.
- `tap` and `spool` no longer crash on a jitted function that closes over arrays. `tap` dropped
  the inner jaxpr's constants, and both used `jax.core.get_aval`, which JAX 0.10 removed.
- `lox.log(..., tags="train")` treats a bare string as one tag instead of splitting it into
  characters.

## [0.4.0] - 2026-10-12

### Added
- `Logger.close(state)` releases whatever `init` acquired. The default does nothing;
  `ConsoleLogger` stops its live display, `WandbLogger` finishes its run, and `MultiLogger`
  fans it out, so a run ends with one `logger.close(state)` regardless of composition.
- `ConsoleLogger` progress bars show an ETA, extrapolated from the average rate since the bar's
  first update.

### Changed
- **Breaking:** Requires Python 3.12. JAX 0.11 already requires it, so only users pinned to
  JAX ≤ 0.10 on Python 3.11 are affected. CI now runs Python 3.12/3.13 against JAX 0.7.2–0.11.2.
- **Breaking:** The logger-state parameter of `Logger.init`/`log`/`callback`/`close`/`spool`/`tap`
  is renamed from `logger_state` to `state`. Positional calls are unaffected; keyword calls and
  `callback` overrides that name the parameter `logger_state` must be updated, since `Logger.log`
  passes it to `callback` by keyword.
- **Breaking:** `SaveLogger` is a frozen dataclass, so its attributes can no longer be reassigned
  after construction. `SaveLogger(path, overwrite=False)` is unchanged.
- `WandbLogger` converts a non-string `id` to `str` before passing it to `wandb.init`, which rejects
  ints (as produced e.g. by a SLURM job id resolved through OmegaConf).

### Fixed
- `WandbLogger` can be instantiated again. It overrode `log` and `tap` instead of implementing the
  abstract `callback`, so construction raised `TypeError`.
- Importing `lox.utils.string_array` no longer creates a JAX array at import time;
  `DEFAULT_PADDING` is a NumPy scalar.

## [0.3.2] - 2026-07-30

### Added
- `ConsoleLogger.close()` stops the live display and restores the terminal, and is registered with
  `atexit` so the cursor is unhidden even if the process exits without calling it.
- `ConsoleLogger` groups rows into sections by the part of a key before its first `/`, so nested
  logs and `prefix=` produce a structured table instead of a flat list. Keys without a `/` stay at
  the top, above the named sections.
- `ConsoleLogger(progress={"step": 10_000})` renders the named keys as progress bars above the
  table rather than as rows. Progress is taken as the maximum logged value rather than the last,
  since the leading axis has no reliable order and a counter only grows, and is averaged over runs
  — exact under `vmap`, where the lanes advance in lockstep. Bars only advance mid-run under `tap`;
  `spool` delivers its logs in a single callback once the function has returned.
- `ConsoleLogger` lays its sections out in several columns when the terminal is wide enough,
  filling the space that a single column left empty on the right. The column count is estimated
  from key names, shapes and a *fixed* allowance for the number — never from the current values —
  so a metric growing from `5` to `1,234,567` cannot make the layout flip between column counts on
  successive refreshes. Sections are packed in order, column by column, so reading down each column
  in turn matches the single-column order; columns may therefore differ in height.
- Test coverage for `ConsoleLogger`, which previously had none.
- `docs/the_sharp_bits.md` documents that `Logger.tap` cannot tell runs apart under `jit`/`vmap` —
  it captures the logger state in a closure, so it never becomes concrete per lane — and that
  `Logger.spool` is unaffected because it passes the state as a callback argument.
- `docs/the_sharp_bits.md` documents that `vmap` only adds a leading axis to logged values that
  actually depend on the mapped input, that the leading axis is not a time axis and should not be
  indexed positionally, and that aggregating loggers need one `init` per run to tell runs apart.

### Changed
- `rich` is now constrained to `>=10.8.0`, having previously been unconstrained. That is the
  measured floor: `rich.console.Group` does not exist before 10.6, and 10.7 imports but renders
  incorrectly. The full suite passes on 10.8.0 and on 15.0.0.

### Fixed
- `ConsoleLogger` no longer stops updating forever when two runs log different keys. It used to
  stack all runs into one array to compute `mean ± std`, which requires identical keys across runs;
  the resulting error was swallowed by a blanket `except`, permanently freezing the table. Each key
  is now aggregated over whichever runs logged it, and each row reports how many runs it covers.
- `ConsoleLogger` no longer indexes into the leading axis of a logged value. That axis flattens
  scan iterations, `vmap` lanes and separate `lox.log` call sites together, so no element of it
  identifies "the latest" value — the table showed element `0` of that flattening, which for a
  spooled `scan` meant the first step's value was displayed and never updated. Rows now report an
  order-independent `mean ± std` instead, and name the shape each run contributed so the discarded
  structure stays visible. The shape sits immediately behind the key with a leading axis of size 1
  dropped — that is the axis `lox.log` adds for the log event, so a vector logged once reads `(4,)`
  rather than `(1, 4)` — and is omitted entirely when nothing is left, since a scalar's shape says
  nothing its value does not. Only the leading axis is dropped, so a size-1 axis of the logged value
  itself survives. Values and shapes are right-aligned in their own columns, and the run
  count moved to the panel subtitle since it is normally the same on every row — rows fall back to
  carrying their own count when they disagree. A spacer column keeps each value beside its name
  while shapes align with the bars' counters at the right edge, sections are separated by a blank
  row, and bars sit below the metrics. Emphasis moved from the key to its value, and the border no
  longer hard-codes `white`, which was near-invisible on light terminals.
- `ConsoleLogger` omits the `± std` when a row summarises a single value, where it was always
  `± 0` — the common case of one run logging a scalar. It reappears as soon as there is a second
  value to compare against, including when the two agree and the deviation really is zero.
- `ConsoleLogger`'s standard deviation is taken across runs when there is more than one, by
  reducing each run before comparing them. It previously pooled every value from every run into one
  bag, so the deviation was dominated by how much a metric moved *within* a run rather than by how
  much the runs disagreed — for three near-identical seeds whose loss fell from 10 to 1, it
  reported `± 3.311` where the actual seed-to-seed spread was `± 0.041`.
- `ConsoleLogger` renders nested log dicts as `outer/inner` rows instead of raising `TypeError`.
- `ConsoleLogger.init` reuses a single `rich` `Live` display across runs rather than starting a new
  one per run without stopping the old. Extra displays were dead on `rich` 15 and raised
  `LiveError` on older versions, making a second `init` a hard failure there.
- `ConsoleLogger.callback` no longer raises `KeyError` for a state it did not create.
- `ConsoleLogger` formats large magnitudes with thousands separators instead of scientific
  notation, so a step counter reads `1,234,567` rather than `1.235e+06`. Values below 10,000 keep
  four significant digits, which suits both ordinary metrics and very small ones.
- `ConsoleLogger` summarises complex values by their magnitude instead of raising `TypeError` from
  `float()` while rendering.
- `ConsoleLogger` serialises rendering behind a lock. `tap` routes logs through an *unordered*
  `jax.debug.callback`, so two callbacks can arrive at once and one could register a run while the
  other iterates over them to build the table.

## [0.3.1] - 2026-07-28

### Added
- Support for JAX 0.11, which replaced `scan`'s `num_consts`/`num_carry` parameters with the
  `ft_in`/`ft_out` FlatTrees. `spool` now extends `ft_out` alongside the log outputs it appends to
  a scan; without it every spooled `scan` failed on 0.11. JAX 0.11 requires Python 3.12, so the CI
  matrix pairs it with 3.12 only.
- Tests covering `spool` of a `scan` under `grad`, `vmap`, `cond`, nesting, and a non-trivial `ys`
  pytree — combinations that were previously untested on every JAX version.

### Fixed
- `lox.save(..., key=...)` with a batched key wrote the full, unsharded data into *every* per-key
  folder instead of that key's shard: the inner `save_data` took its payload as `v` but iterated
  the enclosing `data`, so its argument was ignored.
- `lox.save`/`lox.load` could silently mix unrelated runs. Folder names came from concatenating
  the key's raw words as text, so distinct keys collided — raw `[1, 23]` and `[12, 3]` both
  produced `123`. Words are now packed into separate 32-bit slots, which is a bijection. Keys made
  with `jax.random.key(n)` still map to `n`, so existing saved data is unaffected.
- `lox.load` on a path that is not a directory now raises `FileNotFoundError` naming the path,
  instead of an opaque error from the first file open.
- `lox.save` creates its target directory instead of failing when it does not exist.
- Paths are built with `os.path.join` rather than string concatenation.
- `ConsoleLogger` no longer swallows `KeyboardInterrupt`/`SystemExit` while rendering: the guard
  around log stacking caught bare exceptions, so Ctrl-C during a live display could be discarded.

### Changed
- `argnames` in `lox.load` accepts a bare string as a single name, matching the handling that
  `spool`/`tap`/`strip`/`keep` gained in 0.3.0.
- `MultiLogger.callback` raises instead of silently dropping loggers when it is handed a state
  whose logger count does not match its own.
- Tooling: `ruff` replaces `black` and `isort` for linting and formatting, and CI now enforces
  `ruff check`/`ruff format` on every branch.

## [0.3.0] - 2026-07-09

### Added
- `Logger.spool`/`Logger.tap` (and therefore every concrete logger, including `MultiLogger`) now
  accept `argnames`/`tags` (and `unify` for `spool`), matching the standalone `spool`/`tap`
  functions instead of silently dropping that capability.

### Changed
- **Breaking:** `argnames`/`tags` now treat a bare string as a single name/tag, matching
  `jax.jit`'s handling of `static_argnames`, instead of iterating over it character-by-character.
  Previously `argnames="carry"` could silently also match unrelated keys containing `"carry"` as
  a substring, e.g. `"c"`.
- `MultiLogger` no longer keeps its own separate copies of `tap`/`log` — it only overrides
  `callback` (fanning out to each sub-logger) and inherits everything else from `Logger`, so it
  can no longer drift out of sync with future `Logger` features the way it just did.

### Fixed
- `MultiLogger.tap(..., tags=...)` no longer raises `TypeError` (its own `tap` override predated
  the `tags` parameter added to `Logger.tap`).

## [0.2.0] - 2026-07-09

### Added
- `lox.keep`: the whitelist complement of `lox.strip` — removes every logged value except the
  ones matching `argnames`/`tags`; with no filter it is a no-op.
- `spool(..., unify=True)`: unifies divergent `lax.cond` branch log keys instead of raising,
  filling missing keys with NaN/0/False.

### Changed
- **Breaking:** `argnames`/`tags` filtering is now consistent across `tap`, `spool`, `strip`, and
  `keep`: `None` means no restriction on that axis; a list — even an empty one — restricts to
  exactly what's given (previously `argnames=[]`/`tags=[]` could silently behave like `None`).
  When both are given, a log entry must now match both (logical AND); previously the two filters
  could silently shadow or override each other depending on the function.
- **Breaking:** Removed step/episode tracking (`stepdict`) from `logdict` and `lox.log` — logs no
  longer carry associated step metadata.
- Formatting/linting: added `ruff` as a dev dependency.

### Fixed
- `strip(f)` with no `argnames`/`tags` now correctly removes every log (previously a latent bug
  left it a silent no-op); `strip` also now correctly handles functions called with keyword
  arguments.
