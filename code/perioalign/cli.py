from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml

from .accrual import partition, read_manifest
from .adaptation import fit
from .assays import assay_report
from .budget_series import fit_series
from .cohort_audit import audit_cohort
from .comparison_fit import comparison_experiment
from .drift import monthly_report
from .eligibility import eligibility_report
from .extension import extension_report
from .film_bank import FilmRecipe, continue_visual, film_index
from .heldout import evaluate_weights
from .interval_panel import evaluate_calibration
from .notes import NoteLinker
from .overlap import map_overlap
from .paired_comparison import paired_report
from .plan_audit import plan_report
from .readers import crossed_report
from .recipe import Recipe
from .reference_geometry import reference_report
from .reference_panel import observations, panels
from .report_corpus import fit_writer
from .silent_window import silent_report
from .study_counts import study_counts
from .weights import encode_library, import_vision, openclip_encoder


def with_recipe(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")


def with_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perioalign")
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser(
        "accrual", help="Count the volume-ordered adaptation and evaluation partitions"
    )
    split.add_argument("manifest", type=Path)
    split.add_argument("--budget", type=int, default=8)
    counts = commands.add_parser(
        "study-counts", help="Compare the custodian export with published cohort denominators"
    )
    counts.add_argument("manifest", type=Path)
    counts.add_argument("--films", type=Path)
    counts.add_argument("--screening", type=Path)
    counts.add_argument("--encounters", type=Path)
    convert = commands.add_parser(
        "visual-weights", help="Import local biomedical ViT trunk weights"
    )
    with_recipe(convert)
    convert.add_argument("source", type=Path)
    convert.add_argument("output", type=Path)
    prompts = commands.add_parser(
        "sentences", help="Encode trait sentences with a named OpenCLIP text tower"
    )
    with_device(prompts)
    prompts.add_argument("definitions", type=Path)
    prompts.add_argument("output", type=Path)
    prompts.add_argument("--model", required=True)
    prompts.add_argument("--pretrained")
    prompts.add_argument("--domain", choices=("biomedical", "general"), required=True)
    prompts.add_argument("--length", type=int, default=256)
    prompts.add_argument("--batch", type=int, default=16)
    warm = commands.add_parser(
        "film-training", help="Continue visual pretraining on unlabelled radiographs"
    )
    with_recipe(warm)
    with_device(warm)
    warm.add_argument("films", type=Path)
    warm.add_argument("manifest", type=Path)
    warm.add_argument("base", type=Path)
    warm.add_argument("settings", type=Path)
    warm.add_argument("output", type=Path)
    for name, description in (
        ("adapt", "Fit the few-volume mapping and description objectives"),
        ("measure", "Score annotated teeth in reserved windows"),
    ):
        cmd = commands.add_parser(name, help=description)
        with_recipe(cmd)
        with_device(cmd)
        cmd.add_argument("manifest", type=Path)
        cmd.add_argument("ontology", type=Path)
        cmd.add_argument("state", type=Path)
        if name == "adapt":
            cmd.add_argument("--base", type=Path, required=True)
            cmd.add_argument("--writer-state", type=Path)
            cmd.add_argument("--resume", action="store_true")
        else:
            cmd.add_argument("--development-manifest", type=Path)
            cmd.add_argument("--involved", action="append", required=True)
    for name, help_text in (
        ("geometry", "Summarize mapping and transport endpoints"),
        ("ranges", "Audit depth intervals and furcation calibration"),
        ("screening", "Summarize retrospective eligibility and case mix"),
        ("silent", "Tabulate the six-month silent window"),
        ("extension", "Tabulate the open-label decision endpoint"),
        ("readers", "Analyze the crossed reader panel"),
        ("assays", "Compare technical averages within each experiment"),
        ("months", "Audit distribution shift and rolling surgical-reference error"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("records", type=Path)
        if name == "geometry":
            cmd.add_argument("--resamples", type=int, default=1000)
            cmd.add_argument("--seed", type=int, default=31)
        elif name == "ranges":
            cmd.add_argument("--coverage", type=float, default=0.9)
            cmd.add_argument("--bins", type=int, default=10)
        elif name == "assays":
            cmd.add_argument("--control", required=True)
        elif name == "months":
            cmd.add_argument("--baseline-depths", type=Path, required=True)
    compare = commands.add_parser(
        "paired", help="Compare two score files on identical reference teeth"
    )
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    compare.add_argument("--window", default="held_out")
    compare.add_argument("--resamples", type=int, default=1000)
    compare.add_argument("--seed", type=int, default=31)
    series = commands.add_parser(
        "budgets", help="Compare nested adaptation budgets on a fixed test population"
    )
    with_recipe(series)
    with_device(series)
    series.add_argument("manifest", type=Path)
    series.add_argument("ontology", type=Path)
    series.add_argument("base", type=Path)
    series.add_argument("output", type=Path)
    series.add_argument("--volumes", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    series.add_argument("--involved", action="append", required=True)
    plans = commands.add_parser(
        "plans", help="Audit archived plan dispositions and decision curves"
    )
    plans.add_argument("records", type=Path)
    plans.add_argument("--thresholds", nargs="+", type=float, default=[0.20])
    for name, help_text in (
        ("reference", "Audit paired-reader geometry and physical calipers"),
        ("overlap", "Score co-registered foreground label maps"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("records", type=Path)
    comparator = commands.add_parser("comparator", help="Fit a few-shot comparison arm")
    with_recipe(comparator)
    with_device(comparator)
    comparator.add_argument(
        "variant", choices=("vit_linear", "prompt_regression", "prototype", "unet")
    )
    comparator.add_argument("manifest", type=Path)
    comparator.add_argument("ontology", type=Path)
    comparator.add_argument("base", type=Path)
    comparator.add_argument("output", type=Path)
    comparator.add_argument("--involved", action="append", required=True)
    comparator.add_argument("--capacity", type=int, default=8)
    notes = commands.add_parser(
        "link-notes", help="Encode protected paired reports into a local training manifest"
    )
    with_recipe(notes)
    with_device(notes)
    notes.add_argument("source", type=Path)
    notes.add_argument("output", type=Path)
    notes.add_argument("folder")
    notes.add_argument("--model", required=True)
    notes.add_argument("--pretrained")
    data_audit = commands.add_parser(
        "audit-teeth", help="Check film ownership, annotation coverage and partition content"
    )
    with_recipe(data_audit)
    data_audit.add_argument("manifest", type=Path)
    data_audit.add_argument("ontology", type=Path)
    writer = commands.add_parser(
        "report-training", help="Fit the description decoder on unpaired report embeddings"
    )
    with_recipe(writer)
    with_device(writer)
    writer.add_argument("corpus", type=Path)
    writer.add_argument("manifest", type=Path)
    writer.add_argument("ontology", type=Path)
    writer.add_argument("output", type=Path)
    return parser


def recipe_for(args: argparse.Namespace) -> Recipe:
    overrides = {}
    for assignment in args.set:
        name, sep, value = assignment.partition("=")
        if not sep or name in overrides or not name:
            raise ValueError("invalid or repeated configuration override")
        overrides[name] = yaml.safe_load(value)
    return Recipe.load(args.recipe, overrides)


def run(args: argparse.Namespace) -> Any:
    name = args.command
    if name == "audit-teeth":
        return audit_cohort(recipe_for(args), args.manifest, args.ontology)
    if name == "report-training":
        return fit_writer(
            recipe_for(args),
            args.corpus,
            args.manifest,
            args.ontology,
            args.output,
            torch.device(args.device),
        )
    if name == "study-counts":
        return study_counts(args.manifest, args.films, args.screening, args.encounters)
    if name == "accrual":
        return partition(read_manifest(args.manifest), args.budget).counts()
    if name == "visual-weights":
        return {"visual_parameters": import_vision(recipe_for(args), args.source, args.output)}
    if name in ("sentences", "link-notes"):
        import importlib

        if not args.model.startswith("hf-hub:") and not args.pretrained:
            raise ValueError(
                "a named pretrained weight set is required for local model architectures"
            )
        library = importlib.import_module("open_clip")
        model, _, _ = library.create_model_and_transforms(args.model, pretrained=args.pretrained)
        tokenizer = library.get_tokenizer(args.model)
        if name == "link-notes":
            cfg = recipe_for(args)
            encode = openclip_encoder(model, tokenizer, cfg.note_limit, torch.device(args.device))
            linker = NoteLinker(
                encode,
                lambda lines: tokenizer(list(lines), context_length=cfg.note_limit),
                cfg.vocabulary,
                cfg.note_limit,
                cfg.batch,
            )
            return linker.link(args.source, args.output, args.folder)
        encode = openclip_encoder(model, tokenizer, args.length, torch.device(args.device))
        origin = (
            args.model if args.pretrained is None else args.model + "@" + Path(args.pretrained).name
        )
        built = encode_library(
            args.definitions, args.output, args.domain + ":" + origin, encode, args.batch
        )
        return {"library": built.name}
    if name == "film-training":
        cfg = recipe_for(args)
        selection = partition(read_manifest(args.manifest), cfg.budget)
        forbidden = {r.patient for r in (*selection.held_out, *selection.transport)}
        films = film_index(args.films, forbidden)
        return continue_visual(
            cfg,
            FilmRecipe.load(args.settings),
            films,
            args.base,
            args.output,
            torch.device(args.device),
        )
    if name == "adapt":
        return asdict(
            fit(
                recipe_for(args),
                args.manifest,
                args.ontology,
                args.base,
                args.state,
                torch.device(args.device),
                args.resume,
                args.writer_state,
            )
        )
    if name == "measure":
        return evaluate_weights(
            recipe_for(args),
            args.manifest,
            args.ontology,
            args.state,
            torch.device(args.device),
            set(args.involved),
            development_manifest=args.development_manifest,
        )
    if name == "budgets":
        return fit_series(
            recipe_for(args),
            args.manifest,
            args.ontology,
            args.base,
            args.output,
            set(args.involved),
            tuple(args.volumes),
            torch.device(args.device),
        )
    if name == "comparator":
        return comparison_experiment(
            recipe_for(args),
            args.variant,
            args.manifest,
            args.ontology,
            args.base,
            args.output,
            torch.device(args.device),
            set(args.involved),
            args.capacity,
        )
    if name == "plans":
        return plan_report(args.records, args.thresholds)
    if name == "paired":
        return paired_report(args.first, args.second, args.window, args.resamples, args.seed)
    if name == "geometry":
        return panels(observations(args.records), args.resamples, args.seed)
    if name == "ranges":
        return evaluate_calibration(observations(args.records), args.coverage, args.bins)
    if name == "months":
        baseline = json.loads(args.baseline_depths.read_text(encoding="utf-8"))
        return monthly_report(args.records, baseline)
    if name == "assays":
        return assay_report(args.records, args.control)
    reports = {
        "reference": reference_report,
        "overlap": map_overlap,
        "screening": eligibility_report,
        "silent": silent_report,
        "readers": crossed_report,
        "extension": extension_report,
    }
    return reports[name](args.records)


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments().parse_args(argv)
    try:
        result = run(args)
    except (ValueError, OSError, ImportError, FloatingPointError) as exc:
        logging.error("%s", exc)
        return 1
    if args.command in ("adapt", "budgets") and int(os.environ.get("RANK", "0")) != 0:
        return 0
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")
    return int(args.command == "audit-teeth" and bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
