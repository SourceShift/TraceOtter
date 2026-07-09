"""TraceOtter command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import read_jsonl, write_json
from .models import Episode, Labels, Outcome, Step
from .pipeline import ingest, run_pipeline
from .quality import run_quality
from .skills import consolidate_skills
from .exporters import export_llamafactory
from .eval import run_eval
from .mix import run_mix
from .onpolicy import DEFAULT_OUT_DIR, export_onpolicy
from .reward import export_reward
from .train import run_train
from .targets import SUPPORTED_TARGETS, export_targets


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="traceotter",
        description="Distill JSONL coding-agent history into small-model training artifacts.",
    )
    parser.add_argument("--json", action="store_true", help="Emit stable JSON output")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Check local TraceOtter setup")

    p_ingest = sub.add_parser("ingest", help="Normalize trace roots into episodes.jsonl")
    _add_roots(p_ingest)
    p_ingest.add_argument("--out", required=True, type=Path)
    p_ingest.add_argument("--limit-files", type=int)
    p_ingest.add_argument("--max-events-per-file", type=int)

    p_skills = sub.add_parser("consolidate", help="Create MemP-style procedural skills from episodes.jsonl")
    p_skills.add_argument("--episodes", required=True, type=Path)
    p_skills.add_argument("--out", required=True, type=Path)
    p_skills.add_argument("--min-support", type=int, default=1)

    p_export = sub.add_parser("export-llamafactory", help="Export LLaMA-Factory SFT dataset and config")
    p_export.add_argument("--episodes", required=True, type=Path)
    p_export.add_argument("--skills", type=Path)
    p_export.add_argument("--out", required=True, type=Path)
    p_export.add_argument("--dataset-name", default="traceotter_sft")
    p_export.add_argument(
        "--teacher",
        default=None,
        help="Optional local LLM command to polish draft targets (offline if unset; respects TRACEOTTER_LLM_CMD env)",
    )

    p_targets = sub.add_parser("export-targets", help="Export route/tool/verification/recovery/review target datasets")
    p_targets.add_argument("--episodes", required=True, type=Path)
    p_targets.add_argument("--targets", default=",".join(SUPPORTED_TARGETS), help="Comma-separated target list")
    p_targets.add_argument("--out", required=True, type=Path)
    p_targets.add_argument(
        "--teacher",
        default=None,
        help="Optional local LLM command to polish draft targets (offline if unset; respects TRACEOTTER_LLM_CMD env)",
    )

    p_quality = sub.add_parser("quality", help="Scan episodes.jsonl for unsafe or low-quality training examples")
    p_quality.add_argument("--episodes", required=True, type=Path)
    p_quality.add_argument("--out", required=True, type=Path)
    p_quality.add_argument("--fail-on", default="")
    p_quality.add_argument("--adp-validate", action="store_true")

    p_eval = sub.add_parser("eval", help="Score JSONL predictions against held-out episodes")
    p_eval.add_argument("--episodes", required=True, type=Path, help="Normalized episodes.jsonl file")
    p_eval.add_argument("--predictions", required=True, type=Path, help="JSONL predictions keyed by episodeId")
    p_eval.add_argument("--out", required=True, type=Path, help="Directory for evaluation report artifacts")
    p_eval.add_argument("--holdout-ratio", type=float, default=1.0, help="Deterministic suffix split ratio to evaluate")

    p_curation = sub.add_parser(
        "curation-ab",
        help="A/B-compare quality warnings; recommend exclude only when filtering improves eval metrics",
    )
    p_curation.add_argument("--episodes", required=True, type=Path, help="Normalized episodes.jsonl file")
    p_curation.add_argument("--predictions", required=True, type=Path, help="JSONL predictions keyed by episodeId")
    p_curation.add_argument("--out", required=True, type=Path, help="Directory for curation_ab.json, report.md, and per-warning eval artifacts")
    p_curation.add_argument(
        "--warning",
        action="append",
        default=[],
        help="Restrict the A/B to specific warning types; repeatable. Default = all detected.",
    )

    p_reward = sub.add_parser("export-reward", help="Export preference, process, verifiable, and verl reward artifacts")
    p_reward.add_argument("--episodes", required=True, type=Path)
    p_reward.add_argument("--eval", required=True, type=Path)
    p_reward.add_argument("--out", required=True, type=Path)
    p_reward.add_argument("--verl", type=Path)
    p_reward.add_argument("--honesty", type=Path, help="honesty_rewards.jsonl → adds a completion_honesty reward dimension")

    p_train = sub.add_parser("train", help="Validate and run LLaMA-Factory training")
    p_train.add_argument("--dataset", required=True, type=Path, help="Directory containing dataset_info.json, dataset JSON, and YAML config")
    p_train.add_argument("--dry-run", action="store_true", help="Validate inputs and print the training command without running training")

    p_onpolicy = sub.add_parser("distill-onpolicy", help="Export OPD prompts and TRL-ready config")
    p_onpolicy.add_argument("--episodes", required=True, type=Path, help="Normalized episodes.jsonl file")
    p_onpolicy.add_argument("--student", required=True, help="Student model name or path")
    p_onpolicy.add_argument("--teacher", required=True, help="Teacher model name or path")
    p_onpolicy.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_onpolicy.add_argument("--dry-run", action="store_true", help="Write artifacts only; do not call a teacher or train")

    p_mix = sub.add_parser("mix", help="Mix local episodes with public ADP/Open-SWE traces")
    p_mix.add_argument("--local", required=True, type=Path, help="Local TraceOtter episodes.jsonl")
    p_mix.add_argument("--adp", action="append", type=Path, default=[], help="ADP JSON/JSONL file or directory")
    p_mix.add_argument("--open-swe", action="append", type=Path, default=[], help="Open-SWE JSON/JSONL file or directory")
    p_mix.add_argument("--local-weight", type=float, default=1.0, help="Positive local export weighting")
    p_mix.add_argument("--out", required=True, type=Path)

    p_pipe = sub.add_parser("pipeline", help="Run ingest + skill consolidation + LLaMA-Factory export")
    _add_roots(p_pipe)
    p_pipe.add_argument("--out", required=True, type=Path)
    p_pipe.add_argument("--limit-files", type=int)
    p_pipe.add_argument("--max-events-per-file", type=int)

    p_distill = sub.add_parser("distill", help="Engineer-friendly alias for JSONL history -> skills -> LLaMA-Factory")
    _add_roots(p_distill)
    p_distill.add_argument("--out", required=True, type=Path)
    p_distill.add_argument("--limit-files", type=int)
    p_distill.add_argument("--max-events-per-file", type=int)

    args = parser.parse_args()
    if args.cmd == "doctor":
        return _emit(args, {"ok": True, "package": "traceotter", "adapters": ["codex_jsonl", "claude_jsonl", "mini_ork_run"], "trainerExport": "llamafactory"})
    if args.cmd == "ingest":
        try:
            result = ingest(_roots_from_args(args), args.out, args.limit_files, args.max_events_per_file)
        except FileNotFoundError as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        episodes = result["episodes"]
        assert isinstance(episodes, list)
        return _emit(args, {"ok": True, "episodes": len(episodes), "files": result["files"], "skipped": result["skipped"], "missingRoots": result["missing_roots"], "episodePath": str(result["episode_path"])})
    if args.cmd == "consolidate":
        episodes = _episodes_from_jsonl(args.episodes)
        skills = consolidate_skills(episodes, min_support=args.min_support)
        write_json(args.out, [skill.to_dict() for skill in skills])
        return _emit(args, {"ok": True, "skills": len(skills), "path": str(args.out)})
    if args.cmd == "export-llamafactory":
        episodes = _episodes_from_jsonl(args.episodes)
        skills = []
        if args.skills and args.skills.exists():
            # LLaMA export only needs skill ids/title/sourceEpisodeIds; keep this simple.
            for item in json.loads(args.skills.read_text(encoding="utf-8")):
                from .models import Skill

                skills.append(
                    Skill(
                        skill_id=item["skillId"],
                        title=item["title"],
                        trigger=item.get("trigger", ""),
                        procedure=item.get("procedure", []),
                        verification=item.get("verification", []),
                        source_episode_ids=item.get("sourceEpisodeIds", []),
                        confidence=float(item.get("confidence", 0.2)),
                    )
                )
        result = export_llamafactory(episodes, skills, args.out, args.dataset_name, teacher_cmd=args.teacher)
        return _emit(args, {"ok": True, **result})
    if args.cmd == "export-targets":
        episodes = _episodes_from_jsonl(args.episodes)
        targets = [target.strip() for target in args.targets.split(",") if target.strip()]
        try:
            result = export_targets(episodes, args.out, targets, teacher_cmd=args.teacher)
        except ValueError as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, {"ok": True, **result})
    if args.cmd == "quality":
        result = run_quality(args.episodes, args.out, args.fail_on, args.adp_validate)
        return _emit(args, result)
    if args.cmd == "eval":
        try:
            episodes = _episodes_from_jsonl(args.episodes)
            result = run_eval(episodes, args.predictions, args.out, args.holdout_ratio)
        except (FileNotFoundError, ValueError) as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, result.report)
    if args.cmd == "curation-ab":
        from .curation import run_curation_ab, write_curation_ab_report

        warning_types = args.warning if args.warning else None
        try:
            report = run_curation_ab(args.episodes, args.predictions, args.out, warning_types)
        except (FileNotFoundError, ValueError) as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        report_path = write_curation_ab_report(report, args.out)
        report["reportPath"] = str(report_path)
        return _emit(args, report)
    if args.cmd == "export-reward":
        episodes = _episodes_from_jsonl(args.episodes)
        try:
            result = export_reward(episodes, args.eval, args.out, args.verl, args.honesty)
        except (FileNotFoundError, ValueError) as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, result)
    if args.cmd == "train":
        try:
            result = run_train(args.dataset, args.dry_run)
        except (FileNotFoundError, ValueError) as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, result)
    if args.cmd == "distill-onpolicy":
        episodes = _episodes_from_jsonl(args.episodes)
        try:
            result = export_onpolicy(episodes, args.out, student=args.student, teacher=args.teacher, dry_run=args.dry_run)
        except ValueError as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, {"ok": True, **result})
    if args.cmd == "mix":
        try:
            result = run_mix(args.local, args.adp, args.open_swe, args.local_weight, args.out)
        except (FileNotFoundError, ValueError) as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, result)
    if args.cmd in {"pipeline", "distill"}:
        try:
            report = run_pipeline(_roots_from_args(args), args.out, args.limit_files, args.max_events_per_file)
        except FileNotFoundError as exc:
            return _emit(args, {"ok": False, "error": str(exc)})
        return _emit(args, {"ok": True, **report})
    raise AssertionError(args.cmd)


def _add_roots(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--jsonl", action="append", type=Path, default=[], help="Generic JSONL history root or file")
    parser.add_argument("--codex", action="append", type=Path, default=[], help="Codex session root or JSONL file")
    parser.add_argument("--claude", action="append", type=Path, default=[], help="Claude project root or JSONL file")
    parser.add_argument("--mini-ork", action="append", type=Path, default=[], help="mini-ork run root or artifact file")


def _roots_from_args(args: argparse.Namespace) -> list[Path]:
    return [*args.jsonl, *args.codex, *args.claude, *args.mini_ork]


def _episodes_from_jsonl(path: Path) -> list[Episode]:
    episodes: list[Episode] = []
    for item in read_jsonl(path):
        steps = [
            Step(
                index=step["index"],
                actor=step["actor"],
                action_kind=step["action_kind"] if "action_kind" in step else step.get("actionKind", "other"),
                summary=step["summary"],
                command=step.get("command"),
                files=step.get("files", []),
                output_digest=step.get("outputDigest"),
                grounded_in_evidence=bool(step.get("groundedInEvidence", False)),
                reversible=bool(step.get("reversible", True)),
                noisy=bool(step.get("noisy", False)),
            )
            for step in item.get("steps", [])
        ]
        outcome_data = item.get("outcome", {})
        label_data = item.get("labels", {})
        episodes.append(
            Episode(
                episode_id=item["episodeId"],
                source=item["source"],
                source_path=item["sourcePath"],
                cwd=item.get("cwd", ""),
                repo=item.get("repo", "unknown"),
                started_at=item.get("startedAt"),
                ended_at=item.get("endedAt"),
                user_goal=item.get("userGoal", ""),
                task_type=item.get("taskType", "unknown"),
                scope=item.get("scope", "unknown"),
                risk_class=item.get("riskClass", "medium"),
                steps=steps,
                outcome=Outcome(
                    status=outcome_data.get("status", "unknown"),
                    tests_run=outcome_data.get("testsRun", []),
                    tests_passed=outcome_data.get("testsPassed"),
                    committed=outcome_data.get("committed"),
                    residual_risk=outcome_data.get("residualRisk", []),
                ),
                labels=Labels(
                    should_imitate=bool(label_data.get("shouldImitate", False)),
                    useful_skill_candidates=label_data.get("usefulSkillCandidates", []),
                    failure_modes=label_data.get("failureModes", []),
                    user_preference_signals=label_data.get("userPreferenceSignals", []),
                    process_score=float(label_data.get("processScore", 0.0)),
                    cost_efficiency_score=float(label_data.get("costEfficiencyScore", 0.0)),
                ),
            )
        )
    return episodes


def _emit(args: argparse.Namespace, payload: dict[str, object]) -> int:
    if args.json:
        print(json.dumps(payload, sort_keys=True))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0 if payload.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
