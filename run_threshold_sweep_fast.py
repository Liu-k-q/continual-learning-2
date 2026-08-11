"""Efficient decoupled threshold sweeps for FACADE.

Temporary LoRA training is independent of FACADE matching thresholds. This
script trains each task once and updates multiple threshold-specific FACADE
states from the same extracted components, which is much faster than launching
one full experiment per threshold.
"""

from __future__ import annotations

import argparse
import csv
import copy
import json
import math
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch

import experiment as exp


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class DatasetConfig:
    label: str
    name: str
    data_root: str
    num_tasks: int
    classes_per_task: int


DATASETS = (
    DatasetConfig("cifar100_20t", "cifar100", "data", 20, 5),
    DatasetConfig("imagenet_r_10t", "imagenet_r", "data/imagenet-r-split", 10, 20),
    DatasetConfig("imagenet_r_20t", "imagenet_r", "data/imagenet-r-split", 20, 10),
    DatasetConfig("imagenet_r_40t", "imagenet_r", "data/imagenet-r-split", 40, 5),
    DatasetConfig("embodied_ego_10t", "embodied_ego", "data/embodied-ego", 10, 5),
    DatasetConfig("embodied_ego_b_10t", "embodied_ego_b", "data/embodied-ego-b", 10, 5),
)

DATASET_BY_LABEL = {dataset.label: dataset for dataset in DATASETS}


@dataclass(frozen=True)
class RunConfig:
    dataset: DatasetConfig
    sweep: str
    threshold: float
    tau_sh: float
    tau_cand: float

    @property
    def key(self) -> str:
        value = f"{self.threshold:.1f}".replace(".", "p")
        return f"{self.dataset.label}_{self.sweep}_{value}"


@dataclass
class FACADEState:
    shared_pool: Dict[str, List[exp.Component]] = field(default_factory=dict)
    private_pool: Dict[int, List[exp.Component]] = field(default_factory=dict)
    task_shared_pool: Dict[int, List[exp.Component]] = field(default_factory=dict)
    candidate_pool: exp.CandidatePool = field(default_factory=exp.CandidatePool)
    alignment_records: List[Dict[str, object]] = field(default_factory=list)
    promotion_records: List[Dict[str, object]] = field(default_factory=list)
    similarity_diagnostics: List[Dict[str, object]] = field(default_factory=list)


def build_runs(datasets: Sequence[DatasetConfig], thresholds: Iterable[float]) -> list[RunConfig]:
    runs: list[RunConfig] = []
    for dataset in datasets:
        for threshold in thresholds:
            runs.append(RunConfig(dataset, "tau_sh", threshold, threshold, 0.7))
        for threshold in thresholds:
            runs.append(RunConfig(dataset, "tau_cand", threshold, 0.7, threshold))
    return runs


def make_experiment_args(base_args: argparse.Namespace, dataset: DatasetConfig) -> argparse.Namespace:
    args = copy.copy(base_args)
    args.dataset = dataset.name
    args.data_root = dataset.data_root
    args.num_tasks = dataset.num_tasks
    args.classes_per_task = dataset.classes_per_task
    args.threshold = 0.7
    args.candidate_threshold = 0.7
    args.methods = ["facade"]
    args.disable_candidate_promotion = False
    args.disable_probe_buffer = False
    args.match_type = "functional"
    args.signature_source = "probe"
    args.bootstrap_shared = False
    args.no_pretrained = False
    args.no_download = False
    args.freeze_head = False
    args.train_head = True
    return args


def clone_components_by_layer(
    components_by_layer: Dict[str, List[exp.Component]],
) -> Dict[str, List[exp.Component]]:
    return {
        layer_name: [component.clone_detached() for component in components]
        for layer_name, components in components_by_layer.items()
    }


def update_state(
    state: FACADEState,
    run: RunConfig,
    task_id: int,
    components_by_layer: Dict[str, List[exp.Component]],
    probe_activations: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> None:
    state.private_pool.setdefault(task_id, [])
    state.task_shared_pool.setdefault(task_id, [])

    for layer_name, components in clone_components_by_layer(components_by_layer).items():
        existing_shared = state.shared_pool.get(layer_name, [])
        for shared_component in existing_shared:
            shared_component.signature = exp.component_signature(
                shared_component,
                probe_activations.get(layer_name),
                match_type=args.match_type,
            )

        new_signatures = torch.stack([component.signature for component in components])
        if existing_shared:
            shared_signatures = torch.stack([component.signature for component in existing_shared])
        else:
            shared_signatures = new_signatures.new_empty(0, new_signatures.shape[1])

        shared_indices, private_indices, best_indices, best_scores = exp.cosine_match(
            new_signatures,
            shared_signatures,
            run.tau_sh,
            match_type=args.match_type,
        )
        state.similarity_diagnostics.append(
            exp.make_similarity_diagnostic(
                task_id=task_id,
                layer_name=layer_name,
                pool_name="shared",
                scores=best_scores,
                matched_indices=shared_indices,
                threshold=run.tau_sh,
                has_candidates=bool(existing_shared),
            )
        )

        for index in shared_indices:
            matched_shared_index = int(best_indices[index].item())
            matched_shared = existing_shared[matched_shared_index]
            matched_shared.usage_count += 1
            exp.append_unique_component(state.task_shared_pool[task_id], matched_shared)
            state.alignment_records.append(
                {
                    "task_id": task_id,
                    "layer_name": layer_name,
                    "local_component_id": f"{layer_name}:{components[index].rank_index}",
                    "shared_component_id": matched_shared.component_id,
                    "similarity": float(best_scores[index].item()),
                }
            )

        unmatched_after_shared = [components[index] for index in private_indices]
        candidate_items = state.candidate_pool.get(layer_name)
        for candidate in candidate_items:
            candidate.signature = exp.component_signature(
                candidate,
                probe_activations.get(layer_name),
                match_type=args.match_type,
            )

        if unmatched_after_shared and candidate_items:
            unmatched_signatures = torch.stack(
                [component.signature for component in unmatched_after_shared]
            )
            candidate_signatures = torch.stack([candidate.signature for candidate in candidate_items])
            cand_shared_indices, cand_private_indices, cand_best_indices, cand_best_scores = exp.cosine_match(
                unmatched_signatures,
                candidate_signatures,
                run.tau_cand,
                match_type=args.match_type,
            )
            state.similarity_diagnostics.append(
                exp.make_similarity_diagnostic(
                    task_id=task_id,
                    layer_name=layer_name,
                    pool_name="candidate",
                    scores=cand_best_scores,
                    matched_indices=cand_shared_indices,
                    threshold=run.tau_cand,
                    has_candidates=True,
                )
            )

            promoted_candidates: Dict[str, exp.Component] = {}
            for local_index in cand_shared_indices:
                candidate_index = int(cand_best_indices[local_index].item())
                candidate = candidate_items[candidate_index]
                candidate_id = candidate.component_id or str(uuid.uuid4())
                if candidate_id in promoted_candidates:
                    shared_atom = promoted_candidates[candidate_id]
                    shared_atom.usage_count += 1
                else:
                    state.candidate_pool.remove(layer_name, candidate.component_id)
                    shared_atom = candidate.clone_detached()
                    shared_atom.component_id = candidate_id
                    shared_atom.usage_count = 2
                    state.shared_pool.setdefault(layer_name, []).append(shared_atom)
                    promoted_candidates[candidate_id] = shared_atom
                    exp.remove_private_component(
                        state.private_pool, shared_atom.task_id, shared_atom.component_id
                    )
                    exp.append_unique_component(
                        state.task_shared_pool[shared_atom.task_id], shared_atom
                    )
                exp.append_unique_component(state.task_shared_pool[task_id], shared_atom)
                state.promotion_records.append(
                    {
                        "task_id": task_id,
                        "layer_name": layer_name,
                        "candidate_component_id": candidate.component_id,
                        "shared_component_id": shared_atom.component_id,
                        "matched_local_component_id": f"{layer_name}:{unmatched_after_shared[local_index].rank_index}",
                        "similarity": float(cand_best_scores[local_index].item()),
                    }
                )
                state.alignment_records.append(
                    {
                        "task_id": task_id,
                        "layer_name": layer_name,
                        "local_component_id": f"{layer_name}:{unmatched_after_shared[local_index].rank_index}",
                        "shared_component_id": shared_atom.component_id,
                        "similarity": float(cand_best_scores[local_index].item()),
                        "source": "candidate_promotion",
                    }
                )

            for local_index in cand_private_indices:
                component = unmatched_after_shared[local_index]
                private_component = component.clone_detached()
                private_component.component_id = str(uuid.uuid4())
                state.private_pool[task_id].append(private_component)
                state.candidate_pool.add(private_component)
        else:
            if unmatched_after_shared and candidate_items:
                state.similarity_diagnostics.append(
                    exp.make_similarity_diagnostic(
                        task_id=task_id,
                        layer_name=layer_name,
                        pool_name="candidate",
                        scores=torch.empty(0),
                        matched_indices=[],
                        threshold=run.tau_cand,
                        has_candidates=False,
                    )
                )
            for component in unmatched_after_shared:
                private_component = component.clone_detached()
                private_component.component_id = str(uuid.uuid4())
                state.private_pool[task_id].append(private_component)
                state.candidate_pool.add(private_component)


def evaluate_state(
    state: FACADEState,
    tasks: Sequence[Dict[str, object]],
    head_states: Dict[int, Dict[str, torch.Tensor]],
    args: argparse.Namespace,
) -> list[list[float]]:
    model = exp.create_model(args)
    row: list[float] = []
    final_task_id = int(tasks[-1]["task_id"])
    for task in tasks:
        task_id = int(task["task_id"])
        exp.load_head_state(model, head_states[task_id])
        exp.set_component_mode(
            model,
            state.task_shared_pool.get(task_id, []) + state.private_pool.get(task_id, []),
        )
        row.append(exp.evaluate(model, task["test_loader"], args.device))
    matrix = [[math.nan for _ in tasks] for _ in tasks]
    matrix[final_task_id] = row
    return matrix


def summarize_state(
    run: RunConfig,
    state: FACADEState,
    acc_matrix: list[list[float]],
    components_per_task: int,
    trainable_params: int,
    output_path: Path,
) -> dict[str, object]:
    mechanism = exp.build_facade_mechanism_summary(
        state.shared_pool,
        state.private_pool,
        state.task_shared_pool,
        state.candidate_pool,
        state.alignment_records,
        state.promotion_records,
        components_per_task,
    )
    final_row = [value for value in acc_matrix[-1] if not math.isnan(value)]
    avg_acc = sum(final_row) / len(final_row)
    result = {
        "average_accuracy": avg_acc,
        "forgetting": 0.0,
        "trainable_parameters": trainable_params,
        "shared_components": exp.pool_component_count(state.shared_pool),
        "private_components": exp.pool_component_count(state.private_pool),
        "candidate_components": len(state.candidate_pool),
        "alignment_records": state.alignment_records,
        "promotion_records": state.promotion_records,
        "similarity_diagnostics": state.similarity_diagnostics,
        "mechanism_summary": mechanism,
        "accuracy_matrix": acc_matrix,
    }
    output = {
        "config": {
            "dataset": run.dataset.name,
            "dataset_label": run.dataset.label,
            "num_tasks": run.dataset.num_tasks,
            "classes_per_task": run.dataset.classes_per_task,
            "seed": None,
            "threshold": run.tau_sh,
            "candidate_threshold": run.tau_cand,
            "sweep": run.sweep,
            "sweep_threshold": run.threshold,
        },
        "dataset": run.dataset.name,
        "dataset_label": run.dataset.label,
        "num_tasks": run.dataset.num_tasks,
        "classes_per_task": run.dataset.classes_per_task,
        "results": {"facade": result},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)
    return result


def row_from_result(run: RunConfig, result: dict[str, object], output_path: Path, seed: int) -> dict[str, object]:
    mechanism = result["mechanism_summary"]
    return {
        "dataset": run.dataset.name,
        "dataset_label": run.dataset.label,
        "sweep": run.sweep,
        "threshold": run.threshold,
        "tau_sh": run.tau_sh,
        "tau_cand": run.tau_cand,
        "seed": seed,
        "avg_acc": result["average_accuracy"],
        "forgetting": result["forgetting"],
        "inference_components": mechanism["inference_components_total"],
        "memory_ratio": mechanism["memory_ratio_vs_independent_inference"],
        "shared": result["shared_components"],
        "private": result["private_components"],
        "candidates": result["candidate_components"],
        "promotions": len(result["promotion_records"]),
        "alignments": len(result["alignment_records"]),
        "json_path": str(output_path),
    }


def run_dataset(dataset: DatasetConfig, all_runs: Sequence[RunConfig], args: argparse.Namespace) -> list[dict[str, object]]:
    rows = []
    pending_runs = []
    for run in all_runs:
        output_path = args.output_dir / f"{run.key}.json"
        if args.skip_existing and output_path.exists():
            with output_path.open("r", encoding="utf-8") as file:
                result = json.load(file)["results"]["facade"]
            rows.append(row_from_result(run, result, output_path, args.seed))
        else:
            pending_runs.append(run)
    if not pending_runs:
        return rows

    exp_args = make_experiment_args(args, dataset)
    exp.set_seed(exp_args.seed)
    tasks = exp.build_task_stream(exp_args)
    states = {run.key: FACADEState() for run in pending_runs}
    head_states: Dict[int, Dict[str, torch.Tensor]] = {}
    probe_buffer = exp.ProbeBuffer(exp_args.probe_buffer_size)
    trainable_params = 0
    components_per_task = exp.lora_component_count(exp.create_model(exp_args))

    for task in tasks:
        task_id = int(task["task_id"])
        model = exp.create_model(exp_args)
        trainable_params = exp.trainable_parameter_count(model)
        exp.train_one_task(model, task["train_loader"], exp_args)
        head_states[task_id] = exp.get_head_state(model)
        exp.update_probe_buffer(
            probe_buffer,
            task["train_loader"],
            max_samples=exp_args.probe_samples_per_task,
        )
        signature_loader = probe_buffer.loader(exp_args.batch_size)
        components_by_layer = exp.extract_components_with_signatures(
            model, task_id, signature_loader, exp_args
        )
        probe_activations = exp.collect_activations(
            model, signature_loader, exp_args.device, exp_args.probe_batches
        )
        for run in pending_runs:
            update_state(
                states[run.key],
                run,
                task_id,
                components_by_layer,
                probe_activations,
                exp_args,
            )
        print(f"  {dataset.label} task {task_id + 1:02d}/{dataset.num_tasks} trained")

    for run in pending_runs:
        output_path = args.output_dir / f"{run.key}.json"
        acc_matrix = evaluate_state(states[run.key], tasks, head_states, exp_args)
        result = summarize_state(
            run,
            states[run.key],
            acc_matrix,
            components_per_task,
            trainable_params,
            output_path,
        )
        rows.append(row_from_result(run, result, output_path, exp_args.seed))
        print(
            f"  {run.key}: acc={100 * result['average_accuracy']:.2f} "
            f"components={rows[-1]['inference_components']}"
        )
    return rows


def write_csv(rows: Sequence[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fast FACADE threshold sweeps")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/threshold_sweep_fast"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/threshold_sweep_fast/summary.csv"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--probe-batches", type=int, default=2)
    parser.add_argument("--probe-buffer-size", type=int, default=200)
    parser.add_argument("--probe-samples-per-task", type=int, default=20)
    parser.add_argument("--max-train-per-class", type=int, default=20)
    parser.add_argument("--max-test-per-class", type=int, default=20)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(DATASET_BY_LABEL),
        default=list(DATASET_BY_LABEL),
    )
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    selected_datasets = [DATASET_BY_LABEL[label] for label in args.datasets]
    for dataset in selected_datasets:
        print(f"Running fast sweep for {dataset.label}")
        runs = [run for run in build_runs((dataset,), args.thresholds)]
        rows.extend(run_dataset(dataset, runs, args))
    write_csv(rows, args.summary)
    print(f"Saved summary to {args.summary}")


if __name__ == "__main__":
    main()
