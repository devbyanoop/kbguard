import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import typer
from dotenv import load_dotenv
from pydantic import ValidationError

from kbguard.adapters.base import AdapterConnectionError, VectorStoreAdapter
from kbguard.checks.base import CheckContext
from kbguard.checks.contradictions import ContradictionsCheckError
from kbguard.checks.duplicates import DuplicatesCheckError
from kbguard.checks.pii_secrets import redact_text, redact_value
from kbguard.config import ConfigError, JudgeConfig, KBGuardConfig
from kbguard.evals.golden import freeze as freeze_golden
from kbguard.evals.golden import generate as generate_golden
from kbguard.evals.golden import load_golden
from kbguard.evals.retrieval import evaluate_retrieval
from kbguard.evals.target import RagTarget, RagTargetError
from kbguard.ingest.embeddings import EmbeddingError, get_embedder
from kbguard.ingest.exporter import export_chunks
from kbguard.ingest.metadata import MetadataMappingError
from kbguard.ingest.snapshot import SnapshotError, SnapshotReader, SnapshotWriter, append_findings
from kbguard.judge.cache import JudgeCache
from kbguard.judge.calibrate import calibrate as run_calibration
from kbguard.judge.client import DryRunJudge, JudgeClient, JudgeError
from kbguard.judge.providers import override_judge, resolve_model
from kbguard.models import EvalResult, Finding, Snapshot
from kbguard.registry import RegistryError, load_adapter, load_check
from kbguard.report.html import render_html
from kbguard.report.results import ScanResults
from kbguard.scoring.diff import diff_snapshots, load_suppressions
from kbguard.scoring.health import compute_health, summarize_findings
from kbguard.starter_config import ADAPTERS, starter_config

app = typer.Typer()
golden_app = typer.Typer()
app.add_typer(golden_app, name="golden")

_DEFAULT_CONFIG_PATH = Path("kbguard.yaml")
_DEFAULT_IGNORE_PATH = Path("kbguard.ignore.yaml")
_CALIBRATION_PATH = Path(".kbguard") / "calibration.json"
# Shared by every command and snapshot: the key covers the model and the
# full prompt, so unchanged content is never judged (or paid for) twice.
_JUDGE_CACHE_PATH = Path(".kbguard") / "judge_cache.sqlite"

_PROVIDER_OPTION = typer.Option(
    None, "--provider", help="Override judge.provider: openai, anthropic, groq or ollama"
)
_MODEL_OPTION = typer.Option(None, "--model", help="Override judge.model")

# name -> (module path, class name), lazily imported — `kbguard scan` never
# pays for ragas/deepeval's heavy dependency trees just by this file existing.
_METRIC_PLUGINS = {
    "ragas.faithfulness": ("kbguard.evals.metrics.ragas_plugin", "RagasFaithfulness"),
    "ragas.answer_relevancy": ("kbguard.evals.metrics.ragas_plugin", "RagasAnswerRelevancy"),
    "ragas.context_precision": ("kbguard.evals.metrics.ragas_plugin", "RagasContextPrecision"),
    "ragas.context_recall": ("kbguard.evals.metrics.ragas_plugin", "RagasContextRecall"),
    "deepeval.faithfulness": ("kbguard.evals.metrics.deepeval_plugin", "DeepevalFaithfulness"),
    "deepeval.answer_relevancy": ("kbguard.evals.metrics.deepeval_plugin", "DeepevalAnswerRelevancy"),
    "deepeval.context_precision": ("kbguard.evals.metrics.deepeval_plugin", "DeepevalContextualPrecision"),
    "deepeval.context_recall": ("kbguard.evals.metrics.deepeval_plugin", "DeepevalContextualRecall"),
}

# Run in this order on every scan, followed by any under checks.plugins.
_BUILTIN_CHECK_NAMES = ["duplicates", "stale_versions", "chunking_damage", "contradictions", "pii_secrets"]


@app.callback()
def main() -> None:
    """kbguard: knowledge-base QA and evals for RAG systems."""
    # API keys can live in ./.env; variables already set in the environment win.
    load_dotenv(Path.cwd() / ".env")

# Every exception type a user mistake (bad config, unknown adapter, missing
# credentials, ...) can legitimately raise — caught once here for one clean
# line instead of a traceback. Anything else is a real bug and should raise.
_USER_FACING_ERRORS = (
    FileNotFoundError,
    ValidationError,
    ConfigError,
    RegistryError,
    MetadataMappingError,
    EmbeddingError,
    SnapshotError,
    ContradictionsCheckError,
    DuplicatesCheckError,
    AdapterConnectionError,
    JudgeError,
)


def _load_config(path: Path, provider: str | None, model: str | None) -> KBGuardConfig:
    cfg = KBGuardConfig.from_yaml(path)
    if provider is not None or model is not None:
        cfg.judge = override_judge(cfg.judge, provider, model)
    return cfg


def _build_judge(config: JudgeConfig) -> JudgeClient:
    llm = resolve_model(config)
    overrides = {"api_key_env": llm.api_key_env, "base_url": llm.base_url, "max_calls": config.max_calls}
    return JudgeClient(
        model=llm.model,
        cache=JudgeCache(_JUDGE_CACHE_PATH),
        **{key: value for key, value in overrides.items() if value is not None},  # type: ignore[arg-type]
    )


def _warn_if_limited(judge: Any, what: str) -> None:
    skipped = getattr(judge, "skipped_calls", 0)
    if skipped:
        typer.echo(
            f"Warning: judge.max_calls ({judge.max_calls}) reached, so {skipped} {what}(s) were skipped. "
            "Run again to continue; answers so far are cached.",
            err=True,
        )


def _resolve_snapshot_path(collection: str, snapshot_id: str | None) -> Path:
    if snapshot_id is not None:
        path = Path(".kbguard") / "snapshots" / snapshot_id
        if not path.is_dir():
            raise FileNotFoundError(f"no snapshot directory at {path}")
        return path

    # Omitting --snapshot uses the most recent one.
    candidates = _snapshot_paths(collection)
    if not candidates:
        snapshots_dir = Path(".kbguard") / "snapshots"
        raise FileNotFoundError(f"no snapshot found for collection {collection!r} under {snapshots_dir}")
    return candidates[-1]


def _snapshot_paths(collection: str) -> list[Path]:
    """Every snapshot of exactly this collection, oldest first. Matched on
    the manifest, not the directory name — a name pattern for "docs" also
    matches "api_docs". Ids are ISO-timestamp prefixed, so lexical sort is
    chronological sort."""
    snapshots_dir = Path(".kbguard") / "snapshots"
    if not snapshots_dir.is_dir():
        return []
    paths = []
    for path in sorted(snapshots_dir.iterdir()):
        try:
            manifest = SnapshotReader(path).manifest()
        except (OSError, ValueError):
            continue  # not a snapshot directory, or an unfinished one
        if manifest.get("collection") == collection:
            paths.append(path)
    return paths


def _collect_history(collection: str) -> list[ScanResults]:
    """Every past scan of this collection with a results.json, oldest
    first — feeds the report's trend tab. An unreadable results.json
    (e.g. a pre-health-scoring snapshot) is skipped, not an error."""
    history = []
    for path in _snapshot_paths(collection):
        results_path = path / "results.json"
        if results_path.is_file():
            try:
                history.append(ScanResults.from_json(results_path))
            except ValueError:
                continue
    return history


def _load_metric_plugin(name: str, embedder: Any) -> Any:
    if name not in _METRIC_PLUGINS:
        raise ConfigError(f"unknown metric {name!r} in evals.metrics -- known metrics: {sorted(_METRIC_PLUGINS)}")
    module_path, class_name = _METRIC_PLUGINS[name]
    import importlib

    cls = getattr(importlib.import_module(module_path), class_name)
    if class_name == "RagasAnswerRelevancy":
        return cls(embedder=embedder)  # also needs an embedding model, not just a judge
    return cls()


def _run_checks(cfg: KBGuardConfig, adapter: VectorStoreAdapter, collection: str, snapshot_path: Path) -> None:
    """Runs every enabled check against the just-closed snapshot,
    appending findings back into it. Needs a SnapshotReader, not the
    SnapshotWriter that just closed — see append_findings' docstring."""
    reader = SnapshotReader(snapshot_path)

    judge = None
    if cfg.judge is not None:
        judge = _build_judge(cfg.judge)

    configured = [(name, getattr(cfg.checks, name)) for name in _BUILTIN_CHECK_NAMES]
    configured += list(cfg.checks.plugins.items())
    # Loaded before any runs, so a misspelled name fails before LLM calls.
    checks = [(load_check(name)(), config) for name, config in configured if config.enabled]

    findings: list[Finding] = []
    for check, check_config in checks:
        ctx = CheckContext(
            config=check_config,
            adapter=adapter,
            collection=collection,
            judge=judge,
            concurrency=cfg.judge.concurrency if cfg.judge is not None else 1,
        )
        findings.extend(check.run(reader, ctx))

    pii = cfg.checks.pii_secrets
    if pii.enabled:
        # Other checks can quote chunk text, and findings are written to
        # reports and CI logs.
        findings = [
            replace(
                f,
                message=redact_text(f.message, pii.allow),
                evidence=cast(dict[str, Any], redact_value(f.evidence, pii.allow)),
            )
            for f in findings
        ]

    if findings:
        append_findings(snapshot_path, findings)
    _warn_if_limited(judge, "candidate pair")


def _connect_adapter(cfg: KBGuardConfig, name: str) -> VectorStoreAdapter:
    adapter = load_adapter(name)()
    connect_settings = dict(cfg.store.settings)
    if cfg.store.text_field is not None:
        # Sibling of store.settings in the config schema — merged in so
        # every adapter sees it as a plain settings key uniformly.
        connect_settings["text_field"] = cfg.store.text_field
    adapter.connect(**connect_settings)
    return adapter


def _write_snapshot(
    cfg: KBGuardConfig, adapter: VectorStoreAdapter, collection: str, snapshot_path: Path
) -> Snapshot:
    embedder = get_embedder(cfg.embeddings)
    writer = SnapshotWriter(
        snapshot_path, collection, cfg.store.adapter, cfg.embeddings.model, iteration_mode=adapter.iteration_mode
    )
    for chunk in export_chunks(adapter, collection, cfg.metadata_map, embedder, cfg.embeddings.reuse_stored):
        writer.write_chunk(chunk)
    return writer.close()


def _dry_run(cfg: KBGuardConfig, adapter: VectorStoreAdapter, collection: str) -> str:
    """Reads the collection into a throwaway snapshot and counts the judge
    calls a real scan would make."""
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_path = Path(tmp) / "dry-run"
        snapshot = _write_snapshot(cfg, adapter, collection, snapshot_path)
        header = f"Dry run: {snapshot.chunk_count} chunks. Nothing was written."

        check_config = cfg.checks.contradictions
        if not check_config.enabled:
            return f"{header}\nNo judge calls: the contradictions check is disabled."
        if cfg.judge is None:
            raise ConfigError("judge: must be configured to run the contradictions check")

        judge = DryRunJudge(_build_judge(cfg.judge))
        ctx = CheckContext(config=check_config, judge=judge)
        list(load_check("contradictions")().run(SnapshotReader(snapshot_path), ctx))

    summary = (
        f"{header}\ncontradictions: {judge.total} candidate pair(s), {judge.total - judge.new} already cached, "
        f"up to {judge.new} new judge calls to {judge.model}."
    )
    if cfg.judge.max_calls is not None and judge.new > cfg.judge.max_calls:
        summary += f"\njudge.max_calls would stop it after {cfg.judge.max_calls}."
    return summary


def _write_report(cfg: KBGuardConfig, snapshot: Snapshot, snapshot_path: Path) -> None:
    reader = SnapshotReader(snapshot_path)
    summary = summarize_findings(reader)
    health = compute_health(summary, cfg.health)
    results = ScanResults(snapshot=snapshot, health=health, findings=list(reader.findings()))
    results.to_json(snapshot_path / "results.json")
    history = _collect_history(snapshot.collection)
    render_html(results, snapshot_path / "report.html", reader=reader, history=history)


@app.command()
def scan(
    collection: str = typer.Option(..., "--collection", help="Name of the collection to scan"),
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config", help="Path to kbguard.yaml"),
    provider: str | None = _PROVIDER_OPTION,
    model: str | None = _MODEL_OPTION,
    dry_run: bool = typer.Option(False, "--dry-run", help="Only report how many judge calls a scan would make"),
) -> None:
    """Pull a collection through its configured adapter, run every enabled
    check, and write a snapshot plus results.json/report.html."""
    try:
        cfg = _load_config(config, provider, model)

        adapter = _connect_adapter(cfg, cfg.store.adapter)
        if dry_run:
            typer.echo(_dry_run(cfg, adapter, collection))
            return

        snapshot_id = f"{datetime.now(timezone.utc):%Y-%m-%dT%H-%M-%S}_{collection}"
        snapshot_path = Path(".kbguard") / "snapshots" / snapshot_id
        snapshot = _write_snapshot(cfg, adapter, collection, snapshot_path)

        _run_checks(cfg, adapter, collection, snapshot_path)
        _write_report(cfg, snapshot, snapshot_path)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Wrote snapshot {snapshot.id!r}: {snapshot.chunk_count} chunks -> {snapshot.path} "
        f"(report.html, results.json)"
    )


@app.command()
def report(
    snapshot_id: str = typer.Argument(..., help="Snapshot id under .kbguard/snapshots/ to report on"),
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config", help="Path to kbguard.yaml (for health weights)"),
) -> None:
    """Regenerate results.json and report.html from an existing snapshot's
    already-computed findings, without re-scanning the store or re-running
    any check (so no adapter connection and no judge call happen here)."""
    try:
        snapshot_path = Path(".kbguard") / "snapshots" / snapshot_id
        if not snapshot_path.is_dir():
            raise FileNotFoundError(f"no snapshot directory at {snapshot_path}")

        cfg = KBGuardConfig.from_yaml(config)
        reader = SnapshotReader(snapshot_path)
        manifest = reader.manifest()
        snapshot = Snapshot(
            id=manifest["id"],
            collection=manifest["collection"],
            adapter=manifest["adapter"],
            created_at=datetime.fromisoformat(manifest["created_at"]),
            chunk_count=manifest["chunk_count"],
            path=str(snapshot_path),
        )
        _write_report(cfg, snapshot, snapshot_path)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Regenerated report for snapshot {snapshot_id!r} -> {snapshot_path / 'report.html'}")


@app.command()
def init(
    adapter: str = typer.Option("chroma", "--adapter", help=f"Your vector store: {', '.join(ADAPTERS)}"),
    collection: str = typer.Option("my_collection", "--collection", help="Collection to scan"),
    provider: str | None = typer.Option(
        None, "--provider", help="LLM provider for contradiction checks: openai, anthropic, groq or ollama"
    ),
    out: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--out", help="Where to write the config"),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file"),
) -> None:
    """Writes a starter kbguard.yaml."""
    try:
        if adapter not in ADAPTERS:
            raise ConfigError(f"unknown adapter {adapter!r} -- choose one of: {', '.join(ADAPTERS)}")
        if provider is not None:
            JudgeConfig.model_validate({"provider": provider})
        if out.exists() and not force:
            raise ConfigError(f"{out} already exists -- pass --force to overwrite it")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(starter_config(adapter, collection, provider), encoding="utf-8")
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {out}. Next: edit the store settings in it, then run `kbguard doctor`.")


@app.command()
def doctor(
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config", help="Path to kbguard.yaml"),
    provider: str | None = _PROVIDER_OPTION,
    model: str | None = _MODEL_OPTION,
) -> None:
    """Checks the setup before a real run: the config parses, the vector
    store is reachable, and the judge answers (one small LLM call)."""
    try:
        cfg = _load_config(config, provider, model)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"[fail] config: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"[ok]   config: {config}")

    store_ok = _check_store(cfg)
    judge_ok = _check_judge(cfg)
    if not (store_ok and judge_ok):
        raise typer.Exit(code=1)


def _check_store(cfg: KBGuardConfig) -> bool:
    name, collection = cfg.store.adapter, cfg.store.collection
    try:
        adapter = _connect_adapter(cfg, name)
        count = adapter.count(collection)
    except Exception as exc:  # noqa: BLE001 -- a diagnostic reports every failure, never crashes on one
        typer.echo(f"[fail] store: {name}, collection {collection!r}: {exc}")
        return False
    typer.echo(f"[ok]   store: {name}, collection {collection!r} has {count} chunks")
    return True


def _check_judge(cfg: KBGuardConfig) -> bool:
    if cfg.judge is None:
        typer.echo("[skip] judge: not configured (only needed for contradictions and answer metrics)")
        return True
    llm = resolve_model(cfg.judge)
    try:
        _build_judge(cfg.judge).ping()  # ping never uses the cache
    except (JudgeError, ConfigError) as exc:
        typer.echo(f"[fail] judge: {exc}")
        key_env = llm.expected_key_env()
        if key_env is not None:
            typer.echo(f"       check that {key_env} is set (in your shell or in ./.env) and is valid")
        return False
    typer.echo(f"[ok]   judge: {llm.model} responded")
    return True


@golden_app.command("generate")
def golden_generate(
    collection: str = typer.Option(..., "--collection", help="Collection whose snapshot to sample chunks from"),
    n: int = typer.Option(100, "--n", help="How many chunks to sample"),
    out: Path = typer.Option(Path("evals/golden.csv"), "--out", help="Where to write the review CSV"),
    snapshot_id: str | None = typer.Option(None, "--snapshot", help="Defaults to the most recent snapshot"),
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config"),
    provider: str | None = _PROVIDER_OPTION,
    model: str | None = _MODEL_OPTION,
) -> None:
    """Samples chunks and asks the judge to write candidate questions for
    human review — nothing is approved automatically."""
    try:
        cfg = _load_config(config, provider, model)
        if cfg.judge is None:
            raise ConfigError("judge: must be configured in kbguard.yaml to run `kbguard golden generate`")

        snapshot_path = _resolve_snapshot_path(collection, snapshot_id)
        reader = SnapshotReader(snapshot_path)
        judge = _build_judge(cfg.judge)

        df = generate_golden(reader, n, judge, cfg.judge.concurrency)
        _warn_if_limited(judge, "chunk")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {len(df)} candidate questions to {out} -- review and mark 'approved' before freezing")


@golden_app.command("freeze")
def golden_freeze(
    csv_path: Path = typer.Argument(..., help="Reviewed CSV from `kbguard golden generate`"),
    out: Path = typer.Option(Path("evals/golden.jsonl"), "--out", help="Where to write the frozen golden set"),
) -> None:
    """Filters a reviewed CSV down to approved rows and assigns each a
    stable id."""
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        freeze_golden(csv_path, out)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote frozen golden set to {out}")


@app.command("calibrate")
def calibrate_command(
    labels: Path = typer.Option(Path("evals/calibration.jsonl"), "--labels", help="Human-labeled calibration set"),
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config"),
    provider: str | None = _PROVIDER_OPTION,
    model: str | None = _MODEL_OPTION,
) -> None:
    """Scores the calibration set with the judge, reports agreement and
    Cohen's kappa, and writes .kbguard/calibration.json — the one file
    `kbguard eval` reads to decide whether to gate on judge quality."""
    try:
        cfg = _load_config(config, provider, model)
        if cfg.judge is None:
            raise ConfigError("judge: must be configured in kbguard.yaml to run `kbguard calibrate`")

        judge = _build_judge(cfg.judge)
        result = run_calibration(labels, judge, _CALIBRATION_PATH)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Calibration ({result.n} labels): agreement={result.agreement:.2f} kappa={result.kappa:.2f} "
        f"-> {_CALIBRATION_PATH}"
    )


def _check_calibration_gate(cfg: KBGuardConfig) -> None:
    assert cfg.judge is not None  # only called when answer metrics (which need a judge) are configured
    if not _CALIBRATION_PATH.is_file():
        raise ConfigError(f"no calibration found at {_CALIBRATION_PATH} -- run `kbguard calibrate` first")
    import json

    data = json.loads(_CALIBRATION_PATH.read_text())
    judge_model = resolve_model(cfg.judge).model
    if data["model"] != judge_model:
        raise ConfigError(
            f"calibration.json was written for judge model {data['model']!r}, "
            f"but the judge model is now {judge_model!r} -- run `kbguard calibrate` again"
        )
    if data["agreement"] < cfg.judge.min_agreement:
        raise ConfigError(
            f"judge agreement {data['agreement']:.2f} is below judge.min_agreement {cfg.judge.min_agreement} "
            f"-- `kbguard eval` refuses to trust an uncalibrated judge for answer-quality metrics"
        )


@app.command("eval")
def eval_command(
    collection: str = typer.Option(..., "--collection"),
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config"),
    snapshot_id: str | None = typer.Option(None, "--snapshot", help="Defaults to the most recent snapshot"),
    provider: str | None = _PROVIDER_OPTION,
    model: str | None = _MODEL_OPTION,
) -> None:
    """Runs retrieval metrics (always) and configured answer-quality
    metrics (if evals.metrics/target/judge are all set) against the
    golden set, merging results into the snapshot's results.json and
    report.html. One broken question's target call never aborts the
    rest — it's reported as a failed EvalResult instead."""
    try:
        cfg = _load_config(config, provider, model)
        if cfg.evals is None:
            raise ConfigError("evals: must be configured in kbguard.yaml to run `kbguard eval`")

        snapshot_path = _resolve_snapshot_path(collection, snapshot_id)
        reader = SnapshotReader(snapshot_path)
        manifest = reader.manifest()

        golden = load_golden(cfg.evals.golden)
        if not golden:
            raise ConfigError(f"no golden rows found at {cfg.evals.golden}")

        adapter = _connect_adapter(cfg, manifest["adapter"])
        embedder = get_embedder(cfg.embeddings)

        eval_results = evaluate_retrieval(golden, adapter, collection, reader, cfg.evals.k, embedder)

        if cfg.evals.metrics:
            if cfg.judge is None:
                raise ConfigError("judge: must be configured to run answer-quality metrics (evals.metrics)")
            if cfg.target is None:
                raise ConfigError("target: must be configured to run answer-quality metrics (evals.metrics)")
            _check_calibration_gate(cfg)

            judge = _build_judge(cfg.judge)
            target = RagTarget(cfg.target)
            metrics = [_load_metric_plugin(name, embedder) for name in cfg.evals.metrics]

            for row in golden:
                try:
                    answer, contexts = target.answer(row.question)
                except RagTargetError as exc:
                    for metric in metrics:
                        eval_results.append(
                            EvalResult(
                                question_id=row.id, metric=metric.name, value=0.0, passed=False,
                                cause="generation", details={"error": str(exc)},
                            )
                        )
                    continue
                for metric in metrics:
                    try:
                        result = metric.score(row.question, answer, contexts, row.reference_answer, judge)
                    except Exception as exc:  # noqa: BLE001 -- deliberately broad: ragas/deepeval/
                        # litellm each raise their own exceptions for real judge-call failures (rate
                        # limits, timeouts, auth), not just ValueError — a narrower except previously
                        # let a real Groq 429 crash the whole eval and discard already-computed results.
                        eval_results.append(
                            EvalResult(
                                question_id=row.id, metric=metric.name, value=0.0, passed=False,
                                cause="generation", details={"error": str(exc)},
                            )
                        )
                        continue
                    result.question_id = row.id
                    eval_results.append(result)

        results_path = snapshot_path / "results.json"
        existing = ScanResults.from_json(results_path) if results_path.is_file() else None
        snapshot = existing.snapshot if existing is not None else Snapshot(
            id=manifest["id"], collection=manifest["collection"], adapter=manifest["adapter"],
            created_at=datetime.fromisoformat(manifest["created_at"]), chunk_count=manifest["chunk_count"],
            path=str(snapshot_path),
        )
        findings = existing.findings if existing is not None else list(reader.findings())
        health = existing.health if existing is not None else compute_health(summarize_findings(reader), cfg.health)

        results = ScanResults(snapshot=snapshot, health=health, findings=findings, eval_results=eval_results)
        results.to_json(results_path)
        history = _collect_history(snapshot.collection)
        render_html(results, snapshot_path / "report.html", reader=reader, history=history)
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {len(eval_results)} eval results -> {snapshot_path / 'results.json'}")


@app.command("diff")
def diff_command(
    collection: str = typer.Option(..., "--collection"),
    against: str = typer.Option(..., "--against", help="Baseline snapshot id"),
    snapshot_id: str | None = typer.Option(None, "--snapshot", help="Defaults to the most recent snapshot"),
    config: Path = typer.Option(_DEFAULT_CONFIG_PATH, "--config"),
    ignore_file: Path = typer.Option(_DEFAULT_IGNORE_PATH, "--ignore-file"),
) -> None:
    """Compares a snapshot against a baseline and exits non-zero when any
    fail_on rule triggers — the single `--against <baseline> [--snapshot
    <new>]` CLI form (spec section 12, as fixed)."""
    try:
        cfg = KBGuardConfig.from_yaml(config)
        baseline_path = Path(".kbguard") / "snapshots" / against
        if not baseline_path.is_dir():
            raise FileNotFoundError(f"no snapshot directory at {baseline_path}")
        current_path = _resolve_snapshot_path(collection, snapshot_id)

        baseline = SnapshotReader(baseline_path)
        current = SnapshotReader(current_path)
        suppressions = load_suppressions(ignore_file)
        baseline_evals = _read_eval_results(baseline_path)
        current_evals = _read_eval_results(current_path)

        result, exit_code = diff_snapshots(
            baseline, current, cfg.fail_on, suppressions, cfg.health, baseline_evals, current_evals
        )
    except _USER_FACING_ERRORS as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Health: {result.health_delta:+d} | "
        f"New findings: {len(result.new_findings)} ({len(result.suppressed_fingerprints)} suppressed) | "
        f"Resolved: {len(result.resolved_findings)}"
    )
    for metric, delta in sorted(result.metric_deltas.items()):
        typer.echo(f"  {metric}: {delta:+.3f}")
    raise typer.Exit(code=exit_code)


def _read_eval_results(snapshot_path: Path) -> list[EvalResult]:
    results_path = snapshot_path / "results.json"
    if not results_path.is_file():
        return []
    return ScanResults.from_json(results_path).eval_results


if __name__ == "__main__":
    app()
