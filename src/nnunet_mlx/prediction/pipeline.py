"""MLX-native nnU-Net raw-case prediction orchestration."""

from __future__ import annotations

import tempfile
from collections import deque
from collections.abc import Callable, Generator, Iterator, Sequence, Set
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import islice
from math import prod
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from nnunet_mlx.contracts import parse_integer, parse_string
from nnunet_mlx.data.cases import RawInputCase, discover_input_cases, matches_file_ending
from nnunet_mlx.errors import ContractError
from nnunet_mlx.host import default_inflight_bytes
from nnunet_mlx.model.folder import ModelBundle
from nnunet_mlx.prediction.export import (
    ExportedFiles,
    RestoredPrediction,
    completion_receipt_path,
    export_prediction,
    infer_prediction,
    prediction_is_complete,
    prediction_output_files,
    publish_prediction,
    require_prediction_destination,
    restore_inference,
)
from nnunet_mlx.prediction.inference import (
    ArrayPredictor,
    LogitArray,
    average_fold_logits,
    combine_fold_logits,
)
from nnunet_mlx.prediction.io import (
    PreparedPredictionInput,
    prediction_input_signature,
    prepare_prediction_input,
)
from nnunet_mlx.prediction.sliding_window import compute_steps
from nnunet_mlx.runtime import compile_inference_model
from nnunet_mlx.storage.filesystem import publish_files, require_distinct_outputs
from nnunet_mlx.storage.imageio import (
    image_reader_input_sidecars,
    segmentation_reader_input_sidecar,
)

if TYPE_CHECKING:
    from nibabel.nifti1 import Nifti1Image

    from nnunet_mlx.medmlx_types import CaseAdapter
    from nnunet_mlx.prediction.nifti import NiftiPrediction


@dataclass(frozen=True, slots=True)
class PredictionMetrics:
    """Wall-clock timings (seconds) and workload size for one ``predict_case`` call.

    ``tile_count`` is the number of sliding-window tiles run, summed over folds (and
    over slices for 2-D models), not counting mirrored forward passes. ``padded_shape``
    is the spatial shape after minimum-size padding and ``patch_size`` the patch shape,
    both in the plans' axis order. ``tile_inference_s`` covers network and fold
    inference; ``restoration_export_s`` covers restoration, on Metal or the host,
    and file export.
    """

    preprocessing_s: float
    tile_inference_s: float
    restoration_export_s: float
    total_wall_s: float
    tile_count: int
    padded_shape: tuple[int, ...]
    patch_size: tuple[int, ...]

    def to_payload(self) -> dict[str, object]:
        """Serialize the recorded prediction metrics."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RawPredictionResult:
    """Outputs of one predicted case.

    ``preprocessed_shape`` is the ``(C, *spatial)`` shape of the network input after
    preprocessing. ``metrics`` is only filled by ``predict_case``.
    """

    files: ExportedFiles
    folds: tuple[int | str, ...]
    preprocessed_shape: tuple[int, ...]
    metrics: PredictionMetrics | None = None
    accumulation: str = "float32"
    decoding: str = "logit-argmax"

    def to_payload(self) -> dict[str, object]:
        """Serialize output files, fold selection and preprocessing details."""
        return {
            "files": self.files.to_payload(),
            "folds": list(self.folds),
            "preprocessed_shape": list(self.preprocessed_shape),
            "metrics": None if self.metrics is None else self.metrics.to_payload(),
            "accumulation": self.accumulation,
            "decoding": self.decoding,
        }


@dataclass(frozen=True, slots=True)
class CasePredictionResult:
    """Result for one case of a folder prediction."""

    identifier: str
    prediction: RawPredictionResult

    def to_payload(self) -> dict[str, object]:
        """Serialize one case identifier and its prediction result."""
        return {
            "identifier": self.identifier,
            "prediction": self.prediction.to_payload(),
        }


@dataclass(frozen=True, slots=True)
class FolderPredictionResult:
    """Result of ``predict_folder`` for one partition.

    ``skipped`` lists identifiers whose outputs were already complete for the same
    inputs and options (``continue_existing``).
    """

    output_folder: Path
    predictions: tuple[CasePredictionResult, ...]
    skipped: tuple[str, ...]
    part_id: int
    num_parts: int

    def to_payload(self) -> dict[str, object]:
        """Serialize partition results, output folder and skipped cases."""
        return {
            "output_folder": str(self.output_folder),
            "predictions": [result.to_payload() for result in self.predictions],
            "skipped": list(self.skipped),
            "part_id": self.part_id,
            "num_parts": self.num_parts,
        }


@dataclass(frozen=True, slots=True)
class _PredictionCasePlan:
    case: RawInputCase
    output_prefix: Path
    previous_stage_file: Path | None
    identity: dict[str, object]
    input_files: tuple[Path, ...] = ()


@dataclass(frozen=True, slots=True)
class _DeferredPreparation:
    """Size notice for a case that must run after queued payloads have drained."""

    required_bytes: int


class ModelFolderPredictor:
    """Predict raw cases from an MLX-native model folder.

    Args:
        bundle: Loaded model folder (see ``load_model_bundle``).
        step_fraction: Sliding-window stride as a fraction of the patch size, in (0, 1].
        patch_size: Optional provider-validated inference tile in plans axis order.
            Defaults to the configured patch.
        compile_models: Compile models inside the supported compilation envelope
            (``fast-fp32`` arithmetic only). Off by default: the fused native kernels
            make compiled forwards no faster. Ordered ``source-fp32`` arithmetic
            and checkpoint-backed multi-fold models reject ``True``.
        accumulation: ``"float32"`` or ``"nnunet-fp16"`` window accumulation; see
            ``predict_host_logits``.

    Raises:
        ContractError: If compilation is requested with ordered arithmetic, or a model
            is outside the supported inference envelope.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        *,
        step_fraction: float = 0.5,
        patch_size: tuple[int, ...] | None = None,
        compile_models: bool = False,
        accumulation: str = "float32",
    ) -> None:
        """Configure the model bundle, sliding-window settings and compilation policy."""
        self.bundle = bundle
        if bundle.precision == "source-fp32" and compile_models:
            raise ContractError("ordered inference arithmetic requires compile_models=False")
        if bundle.precision != "fast-fp32" and compile_models:
            raise ContractError(f"{bundle.precision} inference requires compile_models=False")
        self.compilation_enabled = compile_models
        models = (
            tuple(compile_inference_model(model) for model in bundle.models)
            if compile_models
            else bundle.models
        )
        self.predictor = ArrayPredictor(
            models,
            patch_size=bundle.plans.configuration.patch_size if patch_size is None else patch_size,
            num_outputs=bundle.semantics.output_channels,
            mirroring_axes=bundle.mirroring_axes,
            regions_class_order=bundle.semantics.regions_class_order,
            step_fraction=step_fraction,
            accumulation=accumulation,
        )

    def predict_nifti(self, image: Nifti1Image) -> Nifti1Image:
        """Return local labels on one NIfTI-1 image's XYZ voxel grid without file I/O.

        The single-channel 3-D image follows the bundle's medical-image reader
        orientation, plans transpose, nonzero crop and normalization. Unsupported
        readers, cascades and region models raise ``ContractError``;
        file/probability prediction remains available through ``predict_case``
        and ``predict_folder``.

        Model execution and ordered Gaussian accumulation stay on Metal. One
        fold without logit resampling reduces labels slab by slab; ensembles
        and resampled logits are averaged and restored on Metal, using host
        restoration only where the fused kernel does not apply. The label-only
        path corresponds to ``predict_case(..., save_probabilities=False)``;
        requesting probabilities can change a class label at float32 near ties.
        Uncrop and inverse transpose
        restore the source shape, affine and orientation. Reader-specific spacing
        units apply during preprocessing; output retains the input header units
        and coded forms. Output uses the same
        uint8/uint16 label dtype selection as the existing NIfTI writer. The
        input image and its data are not modified, and no output is saved.
        """
        from nnunet_mlx.prediction.nifti import predict_nifti

        return predict_nifti(self, image)

    def predict_nifti_probabilities(self, image: Nifti1Image) -> NiftiPrediction:
        """Return source-grid labels, reader-grid probabilities and geometry without I/O.

        Uses the same single-channel 3-D class-model admission as predict_nifti,
        and exactly the probability restoration path of predict_case. The
        probabilities retain reader axes; the returned properties include reader
        geometry, crop and label metadata. No source filenames are invented.
        SimpleITKIO additionally requires consistent coded NIfTI forms and
        orthonormal axes; ambiguous geometry raises ContractError.
        """
        from nnunet_mlx.prediction.nifti import predict_nifti_probabilities

        return predict_nifti_probabilities(self, image)

    def predict_case(
        self,
        image_files: Sequence[str | Path],
        output_prefix: str | Path,
        *,
        previous_stage_file: str | Path | None = None,
        save_probabilities: bool = False,
        overwrite: bool = False,
        logits_file: str | Path | None = None,
        probability_stem: str | None = None,
    ) -> RawPredictionResult:
        """Predict one raw case and export labels (and optionally probabilities).

        Args:
            image_files: One image per modality, in channel order, read with the
                bundle's image reader.
            output_prefix: Output path without the dataset file ending.
            previous_stage_file: Previous-stage label map; required by cascade models.
            save_probabilities: Also write ``<prefix>.npz`` (``probabilities``,
                ``(C, D, H, W)`` float32 in the reader's array grid) and
                ``<prefix>.pkl`` with geometry properties. A reorienting reader's
                probability grid need not have the source NIfTI's axis order.
            overwrite: Replace existing outputs instead of raising.
            logits_file: If given, also save the fold-averaged network logits,
                ``(C, *spatial)`` in preprocessed space (before resampling back to
                the input grid), as a ``.npy`` stream: float16 with ``nnunet-fp16``
                accumulation, float32 otherwise.
            probability_stem: Optional basename for both probability files in the
                output directory. The output prefix supplies the default basename.

        Raises:
            ContractError: If outputs or ``logits_file`` already exist without
                ``overwrite``, any output overlaps an input, logits overlap a
                prediction output, or any
                input violates the model contract.
        """
        started = perf_counter()
        expected = prediction_output_files(
            output_prefix,
            file_ending=self.bundle.file_ending,
            image_reader_writer=self.bundle.image_reader_writer,
            save_probabilities=True,
            probability_stem=probability_stem,
        )
        inputs = _case_input_files(
            self.bundle.image_reader_writer, image_files, previous_stage_file,
        )
        require_prediction_destination(
            expected, overwrite=overwrite, input_files=inputs,
            extra_paths=(completion_receipt_path(output_prefix),),
        )
        logits_path = None if logits_file is None else Path(logits_file)
        if logits_path is not None:
            forbidden = {Path(path).resolve() for path in inputs}
            for destination in (
                expected.segmentation,
                expected.probabilities,
                expected.properties,
                expected.image_properties,
                completion_receipt_path(output_prefix),
            ):
                if destination is not None:
                    forbidden.add(destination.resolve())
            if logits_path.resolve() in forbidden or any(
                logits_path.exists() and Path(path).exists() and logits_path.samefile(path)
                for path in inputs
            ):
                raise ContractError(
                    "logits destination overlaps a prediction input or segmentation"
                )
            if logits_path.is_dir() and not logits_path.is_symlink():
                raise ContractError(f"logits destination is a directory: {logits_path}")
            if not overwrite and (logits_path.exists() or logits_path.is_symlink()):
                raise ContractError(f"logits destination already exists: {logits_path}")
        identity = self._prediction_identity(image_files, previous_stage_file, save_probabilities)
        if self.bundle.fold_plans:
            inference_started = perf_counter()
            inference, properties, shape, preprocessing_s = self._predict_per_fold_logits(
                image_files, previous_stage_file
            )
            tile_inference_s = perf_counter() - inference_started - preprocessing_s
            device_restoration_s = 0.0
        else:
            preprocessing_started = perf_counter()
            prepared = self._prepare_input(image_files, previous_stage_file)
            preprocessing_s = perf_counter() - preprocessing_started
            inference_started = perf_counter()
            inference, device_restoration_s = infer_prediction(
                self.predictor, prepared.data, prepared.properties, self.bundle.plans,
                self.bundle.semantics, host_logits=save_probabilities or logits_path is not None,
            )
            # Restoration needs geometry and metrics need only the shape. Release
            # the network input before allocating reader-grid probabilities.
            properties, shape = prepared.properties, tuple(prepared.data.shape)
            del prepared
            tile_inference_s = perf_counter() - inference_started - device_restoration_s
        export_started = perf_counter()
        output = restore_inference(
            inference, properties, self.bundle.plans, self.bundle.semantics,
            return_probabilities=save_probabilities,
        )
        files = export_prediction(
            output, properties, output_prefix,
            file_ending=self.bundle.file_ending,
            image_reader_writer=self.bundle.image_reader_writer,
            overwrite=overwrite, completion_identity=identity, input_files=inputs,
            probability_stem=probability_stem,
        )
        del output
        restoration_export_s = perf_counter() - export_started + device_restoration_s
        if logits_path is not None:
            if isinstance(inference, RestoredPrediction):
                raise ContractError("requested logits export lacks host logits")
            logits_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=f".{logits_path.name}.", dir=logits_path.parent
            ) as staging:
                staged = Path(staging) / logits_path.name
                # Passing a stream preserves the exact filename, even without .npy.
                with staged.open("wb") as stream:
                    np.save(stream, inference)
                publish_files(((staged, logits_path),), overwrite=overwrite, name="logits")
        return self._case_result(
            files, shape, preprocessing_s, tile_inference_s, restoration_export_s, started,
            save_probabilities=save_probabilities,
        )

    def predict_checked_case(
        self, source: Path, prefix: Path, generation: ExportedFiles, adapter: CaseAdapter, *,
        overwrite: bool,
    ) -> tuple[RawPredictionResult, tuple[int, ...], str]:
        """Run a single NIfTI adapter before replacing any generation members."""
        from nnunet_mlx.prediction.nifti import CaseTiming, predict_nifti

        started = perf_counter()
        identity = self._prediction_identity([source], None, False)
        identity["tensor_adapter"] = adapter.__name__
        files = ExportedFiles(generation.segmentation)
        timing = CaseTiming()
        attempts = 0
        completed = False

        def predict(image: Nifti1Image) -> Nifti1Image:
            nonlocal attempts, completed
            attempts += 1
            if attempts > 1:
                raise ContractError("A case adapter may predict only once")
            labels = predict_nifti(self, image, timing=timing)
            completed = True
            return labels

        prefix.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{prefix.name}.", dir=prefix.parent) as folder:
            staged = ExportedFiles(Path(folder) / files.segmentation.name)
            shape, dtype = adapter.predict_case(source, staged.segmentation, predict)
            if (
                not completed or attempts > 1 or not timing.shape
                or staged.segmentation.is_symlink()
                or not staged.segmentation.is_file() or not staged.segmentation.stat().st_size
            ):
                raise ContractError("Case adapter did not produce a prediction")
            publish_prediction(
                staged, files, generation=generation, output_prefix=prefix, overwrite=overwrite,
                input_files=[source], completion_identity=identity,
            )
        result = self._case_result(
            files, timing.shape, timing.preprocessing_s, timing.inference_s,
            perf_counter() - started - timing.preprocessing_s - timing.inference_s,
            started, save_probabilities=False,
        )
        return result, shape, dtype

    def _case_result(
        self, files: ExportedFiles, shape: tuple[int, ...], preprocessing_s: float,
        tile_inference_s: float, restoration_export_s: float, started: float, *,
        save_probabilities: bool,
    ) -> RawPredictionResult:
        patch = self.predictor.patch_size
        padded = tuple(
            max(size, tile)
            for size, tile in zip(
                shape[-len(patch) :],
                patch,
                strict=True,
            )
        )
        slices = shape[1] if len(patch) == 2 and len(shape) == 4 else 1
        metrics = PredictionMetrics(
            preprocessing_s,
            tile_inference_s,
            restoration_export_s,
            perf_counter() - started,
            prod(
                len(axis)
                for axis in compute_steps(
                    padded,
                    patch,
                    step_fraction=self.predictor.step_fraction,
                )
            )
            * slices
            * len(self.bundle.folds),
            padded,
            patch,
        )
        return RawPredictionResult(
            files=files,
            folds=self.bundle.folds,
            preprocessed_shape=shape,
            metrics=metrics,
            accumulation=self.predictor.accumulation,
            decoding=self._decoding(save_probabilities),
        )

    def predict_folder(
        self,
        input_folder: str | Path,
        output_folder: str | Path,
        *,
        previous_stage_folder: str | Path | None = None,
        save_probabilities: bool = False,
        overwrite: bool = False,
        continue_existing: bool = False,
        num_parts: int = 1,
        part_id: int = 0,
        preprocessing_processes: int = 0,
        export_processes: int = 0,
        max_inflight_bytes: int | None = None,
    ) -> FolderPredictionResult:
        """Discover and predict one deterministic partition of a raw-data folder.

        Cases are the sorted ``<case>_<NNNN><file_ending>`` groups of ``input_folder``;
        partition ``part_id`` of ``num_parts`` takes every ``num_parts``-th case.
        ``continue_existing`` skips cases whose receipt matches their inputs and
        options, and replaces stale or incomplete owned outputs; it is mutually
        exclusive with ``overwrite``. File matching uses size and modification time,
        not contents. ``preprocessing_processes`` and
        ``export_processes`` set spawned CPU workers (0 runs inline), and
        ``max_inflight_bytes`` bounds the prepared and queued payloads shared by them;
        the default is a quarter of physical memory. A case larger than a worker's share
        runs alone after the queues drain, and is rejected only when it exceeds the
        whole budget while workers are enabled. Inline runs (no preprocessing workers)
        never reject a case on size.
        """

        if overwrite and continue_existing:
            raise ContractError("overwrite and continue-existing are mutually exclusive")
        _validate_prediction_partition(part_id=part_id, num_parts=num_parts)
        _validate_process_count(preprocessing_processes, name="preprocessing processes")
        _validate_process_count(export_processes, name="export processes")
        if max_inflight_bytes is None:
            max_inflight_bytes = default_inflight_bytes()
        elif parse_integer(max_inflight_bytes, name="max-inflight-bytes") < 1:
            raise ContractError("max-inflight-bytes must be positive")
        cases = discover_input_cases(input_folder, self.bundle.file_ending)
        selected = cases[part_id::num_parts]
        destination = _prepare_prediction_folder(output_folder)
        require_distinct_outputs((case.identifier for case in cases), destination)
        input_identities = {_file_identity(file) for case in cases for file in case.image_files}
        previous = _previous_stage_folder(previous_stage_folder)
        plans, skipped = self._prediction_case_plans(
            selected,
            destination,
            previous,
            input_identities=input_identities,
            save_probabilities=save_probabilities,
            continue_existing=continue_existing,
            overwrite=overwrite or continue_existing,
        )
        with (
            _process_pool(export_processes) as exporter,
            _process_pool(preprocessing_processes) as preprocessor,
        ):
            predictions = self._run_prediction_pipeline(
                plans, preprocess_executor=preprocessor, export_executor=exporter,
                save_probabilities=save_probabilities, overwrite=overwrite or continue_existing,
                preprocessing_processes=preprocessing_processes, export_processes=export_processes,
                max_inflight_bytes=max_inflight_bytes,
            )
        return FolderPredictionResult(
            output_folder=destination,
            predictions=tuple(predictions),
            skipped=tuple(skipped),
            part_id=part_id,
            num_parts=num_parts,
        )

    def _prediction_case_plans(
        self,
        cases: Sequence[RawInputCase],
        destination: Path,
        previous_stage_folder: Path | None,
        *,
        input_identities: Set[tuple[int, int]],
        save_probabilities: bool,
        continue_existing: bool,
        overwrite: bool,
    ) -> tuple[tuple[_PredictionCasePlan, ...], tuple[str, ...]]:
        """Plan outputs for each case, returning ``(plans, skipped_identifiers)``.

        With ``continue_existing`` a case whose receipt matches the current prediction
        identity is skipped; otherwise existing outputs raise unless ``overwrite``.
        ``input_identities`` covers the whole input folder, so no partition can
        replace an image that another one reads.
        """
        plans: list[_PredictionCasePlan] = []
        skipped: list[str] = []
        previous_entries = (
            ()
            if previous_stage_folder is None
            else tuple(path for path in previous_stage_folder.iterdir() if path.is_file())
        )
        for case in cases:
            prefix = destination / case.identifier
            previous_file = (
                None
                if previous_stage_folder is None
                else _resolve_previous_stage_file(
                    previous_entries,
                    previous_stage_folder,
                    case.identifier,
                    self.bundle.file_ending,
                )
            )
            identity = self._prediction_identity(
                case.image_files, previous_file, save_probabilities
            )
            generation = prediction_output_files(
                prefix, file_ending=self.bundle.file_ending,
                image_reader_writer=self.bundle.image_reader_writer, save_probabilities=True,
            )
            inputs = _case_input_files(
                self.bundle.image_reader_writer, case.image_files, previous_file,
            )
            require_prediction_destination(generation, overwrite=overwrite, input_files=inputs,
                                           extra_paths=(completion_receipt_path(prefix),))
            _require_unshared_inputs(generation, input_identities)
            if continue_existing:
                expected = (generation if save_probabilities
                            else replace(generation, probabilities=None, properties=None))
                if prediction_is_complete(prefix, expected, identity):
                    skipped.append(case.identifier)
                    continue
            plans.append(
                _PredictionCasePlan(case, prefix, previous_file, identity, inputs)
            )
        return tuple(plans), tuple(skipped)

    def _run_prediction_pipeline(
        self,
        plans: Sequence[_PredictionCasePlan],
        *,
        preprocess_executor: ProcessPoolExecutor | None,
        export_executor: ProcessPoolExecutor | None,
        save_probabilities: bool,
        overwrite: bool,
        preprocessing_processes: int,
        export_processes: int,
        max_inflight_bytes: int,
    ) -> list[CasePredictionResult]:
        """Overlap preprocessing, inference and export across cases.

        Inference runs sequentially in this process (one accelerator). Preprocessing
        runs ahead in worker processes and exports lag behind, bounded to
        ``export_processes`` pending futures. Small payloads share the budget across
        slots. Larger preparations run alone after draining queues; larger exports
        write inline. The budget bounds retained payloads, not preprocessing or
        restoration scratch space in active workers.
        """
        # Reserve payload space for queued preparation, the active input, and exports.
        preparation_slots = preprocessing_processes + 1
        export_slots = export_processes + 1 if export_executor is not None else 0
        allowance = max_inflight_bytes // (preparation_slots + export_slots)
        if allowance < 1:
            raise ContractError("max-inflight-bytes is too small for the requested workers")
        # Inline preparation is resident regardless of the budget, so only worker
        # runs have a whole-budget limit to enforce.
        case_limit = max_inflight_bytes if preprocessing_processes > 0 else None
        predictions: list[CasePredictionResult] = []
        pending_exports: deque[
            tuple[_PredictionCasePlan, tuple[int, ...], Future[ExportedFiles]]
        ] = deque()

        def finish_exports() -> None:
            """Release pending export payloads before a case consumes the full budget."""
            while pending_exports:
                predictions.append(_completed_export(pending_exports.popleft(), self.bundle.folds))

        def restore_and_export(
            plan: _PredictionCasePlan,
            inference: LogitArray | RestoredPrediction,
            properties: dict[str, object],
            shape: tuple[int, ...],
        ) -> None:
            output = restore_inference(
                inference, properties, self.bundle.plans, self.bundle.semantics,
                return_probabilities=save_probabilities,
            )
            export = partial(
                export_prediction, output, properties, plan.output_prefix,
                file_ending=self.bundle.file_ending,
                image_reader_writer=self.bundle.image_reader_writer,
                overwrite=overwrite, completion_identity=plan.identity,
                input_files=plan.input_files,
            )
            output_bytes = output.segmentation.nbytes
            if output.probabilities is not None:
                output_bytes += output.probabilities.nbytes
            if export_executor is None or output_bytes > allowance:
                finish_exports()
                predictions.append(_case_result(plan, shape, export(), self.bundle.folds))
            else:
                pending_exports.append((plan, shape, export_executor.submit(export)))
                if len(pending_exports) > export_processes:
                    predictions.append(
                        _completed_export(pending_exports.popleft(), self.bundle.folds)
                    )
            del export, output

        if self.bundle.fold_plans:
            for plan in plans:
                finish_exports()
                inference, properties, shape, _ = self._predict_per_fold_logits(
                    plan.case.image_files,
                    plan.previous_stage_file,
                    max_output_bytes=case_limit,
                )
                restore_and_export(plan, inference, properties, shape)
                del inference
        else:
            for plan, prepared in self._prepared_cases(
                plans, preprocess_executor, preprocessing_processes, allowance
            ):
                size = (prepared.required_bytes if isinstance(prepared, _DeferredPreparation)
                        else prepared.data.nbytes)
                if size > allowance:
                    # Inline input is already resident. Worker notices carry no input data.
                    finish_exports()
                    if case_limit is not None and size > case_limit:
                        raise ContractError(
                            "preprocessed case exceeds max-inflight-bytes; "
                            "increase the total budget"
                        )
                if isinstance(prepared, _DeferredPreparation):
                    prepared = self._prepare_input(plan.case.image_files, plan.previous_stage_file,
                                                   max_output_bytes=case_limit)
                inference, _ = infer_prediction(
                    self.predictor, prepared.data, prepared.properties, self.bundle.plans,
                    self.bundle.semantics, host_logits=save_probabilities,
                )
                properties, shape = prepared.properties, tuple(prepared.data.shape)
                del prepared
                restore_and_export(plan, inference, properties, shape)
                del inference
        finish_exports()
        order = {plan.case.identifier: index for index, plan in enumerate(plans)}
        predictions.sort(key=lambda result: order[result.identifier])
        return predictions

    def _prepared_cases(
        self,
        plans: Sequence[_PredictionCasePlan],
        executor: ProcessPoolExecutor | None,
        processes: int,
        allowance: int,
    ) -> Iterator[tuple[_PredictionCasePlan, PreparedPredictionInput | _DeferredPreparation]]:
        """Drain small preparations before retrying oversized cases without a queue.

        Workers return only a size notice for oversized results, avoiding their
        serialization into a slot they do not fit. Such a case is prepared again
        after the batch drains. This extra preprocessing is limited to large cases.
        """
        if executor is None:
            for plan in plans:
                yield plan, self._prepare_input(plan.case.image_files, plan.previous_stage_file)
            return
        iterator = iter(plans)
        while batch := tuple(islice(iterator, processes)):
            pending = deque(
                (plan, executor.submit(
                    _prepare_worker_input,
                    self._case_preparation(plan.case.image_files, plan.previous_stage_file),
                    allowance,
                ))
                for plan in batch
            )
            deferred: list[tuple[_PredictionCasePlan, _DeferredPreparation]] = []
            while pending:
                plan, future = pending.popleft()
                prepared = future.result()
                if isinstance(prepared, _DeferredPreparation):
                    deferred.append((plan, prepared))
                else:
                    yield plan, prepared
                del prepared, future
            yield from deferred

    def _predict_per_fold_logits(
        self,
        image_files: Sequence[str | Path],
        previous_stage_file: str | Path | None,
        *,
        max_output_bytes: int | None = None,
    ) -> tuple[LogitArray, dict[str, object], tuple[int, ...], float]:
        preprocessing_s = 0.0
        properties: dict[str, object] | None = None
        shape: tuple[int, ...] | None = None

        def _fold_logits() -> Iterator[LogitArray]:
            nonlocal preprocessing_s, properties, shape
            for model, fold_plan in zip(
                self.predictor.models, self.bundle.fold_plans, strict=True
            ):
                prep_started = perf_counter()
                prepared = prepare_prediction_input(
                    image_files,
                    image_reader_writer=self.bundle.image_reader_writer,
                    image_channels=self.bundle.image_channels,
                    plans=fold_plan,
                    semantics=self.bundle.semantics,
                    previous_stage_file=previous_stage_file,
                    max_output_bytes=max_output_bytes,
                    prefer_mlx=True,
                )
                preprocessing_s += perf_counter() - prep_started
                if properties is None:
                    properties = prepared.properties
                    shape = tuple(prepared.data.shape)
                logits = average_fold_logits(
                    (model,),
                    prepared.data,
                    patch_size=self.predictor.patch_size,
                    num_outputs=self.predictor.num_outputs,
                    mirroring_axes=self.predictor.mirroring_axes,
                    step_fraction=self.predictor.step_fraction,
                    accumulation=self.predictor.accumulation,
                )
                del prepared
                yield logits

        averaged = combine_fold_logits(
            _fold_logits(),
            count=len(self.bundle.fold_plans),
            accumulation=self.predictor.accumulation,
        )
        if properties is None or shape is None:
            raise ContractError("fold prediction requires at least one fold")
        return averaged, properties, shape, preprocessing_s

    def _prepare_input(
        self,
        image_files: Sequence[str | Path],
        previous_stage_file: str | Path | None,
        *,
        max_output_bytes: int | None = None,
    ) -> PreparedPredictionInput:
        """Load and preprocess the requested raw input and previous-stage labels."""
        return self._case_preparation(image_files, previous_stage_file)(
            max_output_bytes=max_output_bytes, prefer_mlx=True,
        )

    def _case_preparation(
        self, image_files: Sequence[str | Path], previous_stage_file: str | Path | None,
    ) -> partial[PreparedPredictionInput]:
        """Bind case inputs without capturing the predictor in a worker job."""
        return partial(
            prepare_prediction_input,
            image_files,
            image_reader_writer=self.bundle.image_reader_writer,
            image_channels=self.bundle.image_channels,
            plans=self.bundle.plans,
            semantics=self.bundle.semantics,
            previous_stage_file=previous_stage_file,
        )

    def _prediction_identity(
        self,
        image_files: Sequence[str | Path],
        previous_stage_file: str | Path | None,
        save_probabilities: bool,
    ) -> dict[str, object]:
        """JSON-native description of everything that determines a case's output.

        Stored as the completion receipt so ``continue_existing`` reruns only when
        inputs, model, settings or precision changed.
        """
        # Receipts round-trip through JSON, so every value must be JSON-native.
        regions_class_order = self.bundle.semantics.regions_class_order
        return {
            "inputs": [str(path) for path in image_files],
            "input_signatures": prediction_input_signature(
                image_files,
                previous_stage_file,
                image_reader_writer=self.bundle.image_reader_writer,
            ),
            "previous_stage": (None if previous_stage_file is None else str(previous_stage_file)),
            "configuration": self.bundle.plans.configuration.name,
            "resolved_configuration": self.bundle.plans.configuration.raw,
            **({"patch_size": list(self.predictor.patch_size)}
               if self.predictor.patch_size != self.bundle.plans.configuration.patch_size else {}),
            # Global plan fields preprocessing and restoration actually consume.
            "preprocessing": {
                "transpose_forward": list(self.bundle.plans.transpose_forward),
                "transpose_backward": list(self.bundle.plans.transpose_backward),
                "image_reader_writer": self.bundle.image_reader_writer,
                "intensity_properties": (
                    [plan.intensity_properties for plan in self.bundle.fold_plans]
                    if self.bundle.fold_plans
                    else self.bundle.plans.intensity_properties
                ),
            },
            "file_ending": self.bundle.file_ending,
            "labels": self.bundle.dataset_json["labels"],
            "regions_class_order": (
                None if regions_class_order is None else list(regions_class_order)
            ),
            "checkpoints": [provenance.to_payload() for provenance in self.bundle.checkpoints],
            # Source-instance checks are local to resume. Keep portable checkpoint
            # provenance and the signatures used to ensemble outputs unchanged.
            "checkpoint_local_identities": [
                None if provenance.local_weights_identity is None
                else list(provenance.local_weights_identity)
                for provenance in self.bundle.checkpoints
            ],
            "folds": list(self.bundle.folds),
            "precision": self.bundle.precision,
            "compiled": self.compilation_enabled,
            "save_probabilities": save_probabilities,
            "decoding": self._decoding(save_probabilities),
            "step_fraction": self.predictor.step_fraction,
            "mirroring_axes": list(self.predictor.mirroring_axes),
            "accumulation": self.predictor.accumulation,
        }

    def _decoding(self, save_probabilities: bool) -> str:
        """Name the nonlinearity/decision path that produced the returned labels."""
        if self.bundle.semantics.has_regions:
            return "sigmoid-region-threshold"
        return "softmax-argmax" if save_probabilities else "logit-argmax"


@contextmanager
def _process_pool(processes: int) -> Generator[ProcessPoolExecutor | None]:
    """Yield a spawned pool and cancel queued work on exit. Zero runs inline."""
    if processes == 0:
        yield None
        return
    executor = ProcessPoolExecutor(max_workers=processes, mp_context=get_context("spawn"))
    try:
        yield executor
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _prepare_worker_input(
    prepare: Callable[[], PreparedPredictionInput], max_output_bytes: int,
) -> PreparedPredictionInput | _DeferredPreparation:
    """Return only a size notice when a prepared payload exceeds its reserved slot."""
    prepared = prepare()
    if prepared.data.nbytes > max_output_bytes:
        return _DeferredPreparation(prepared.data.nbytes)
    return prepared


def _case_result(
    plan: _PredictionCasePlan,
    preprocessed_shape: tuple[int, ...],
    files: ExportedFiles,
    folds: tuple[int | str, ...],
) -> CasePredictionResult:
    """Build a case result from its prediction plan, shape, files and folds."""
    return CasePredictionResult(
        plan.case.identifier,
        RawPredictionResult(
            files=files,
            folds=folds,
            preprocessed_shape=preprocessed_shape,
            accumulation=parse_string(plan.identity["accumulation"], name="accumulation"),
            decoding=parse_string(plan.identity["decoding"], name="decoding"),
        ),
    )


def _completed_export(
    pending: tuple[_PredictionCasePlan, tuple[int, ...], Future[ExportedFiles]],
    folds: tuple[int | str, ...],
) -> CasePredictionResult:
    """Collect one completed export future into a case result."""
    plan, shape, future = pending
    return _case_result(plan, shape, future.result(), folds)


def _validate_prediction_partition(*, part_id: object, num_parts: object) -> None:
    """Require integer partition indices satisfying 0 <= part_id < num_parts."""
    if (
        isinstance(part_id, bool)
        or isinstance(num_parts, bool)
        or not isinstance(part_id, int)
        or not isinstance(num_parts, int)
        or num_parts < 1
        or part_id not in range(num_parts)
    ):
        raise ContractError("prediction partition requires 0 <= part-id < num-parts")


def _validate_process_count(value: object, *, name: str) -> None:
    """Require a nonnegative integer worker count."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{name} must be a non-negative integer")


def _prepare_prediction_folder(output_folder: str | Path) -> Path:
    """Create or validate the prediction output folder."""
    folder = Path(output_folder)
    if folder.exists() and not folder.is_dir():
        raise ContractError(f"prediction output folder is not a directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _previous_stage_folder(folder: str | Path | None) -> Path | None:
    """Validate an optional previous-stage prediction folder."""
    if folder is None:
        return None
    result = Path(folder)
    if not result.is_dir():
        raise ContractError(f"previous-stage prediction folder does not exist: {result}")
    return result


def _resolve_previous_stage_file(
    entries: Sequence[Path], folder: Path, identifier: str, file_ending: str,
) -> Path:
    """Find the one previous-stage label file named exactly for this case."""
    matches = [
        path for path in entries
        if matches_file_ending(path.name, file_ending)
        and path.name[: -len(file_ending)] == identifier
    ]
    if len(matches) > 1:
        raise ContractError(
            f"ambiguous previous-stage file for case {identifier!r}: {matches}"
        )
    if not matches:
        raise ContractError(
            f"previous-stage prediction {identifier}{file_ending} is missing from {folder}"
        )
    return matches[0]


def _require_unshared_inputs(files: ExportedFiles, inputs: Set[tuple[int, int]]) -> None:
    """Keep one case's outputs from replacing another case's input image."""
    for path in files.paths:
        if path.exists() and _file_identity(path) in inputs:
            raise ContractError(f"prediction output would replace an input image: {path}")


def _file_identity(path: Path) -> tuple[int, int]:
    """Identify a file by device and inode, so links and case variants compare equal."""
    metadata = path.stat()
    return metadata.st_dev, metadata.st_ino


def _case_input_files(
    image_reader_writer: str,
    image_files: Sequence[str | Path],
    previous_stage_file: str | Path | None,
) -> tuple[Path, ...]:
    """Return case inputs and reader-consumed sidecars protected from output aliases."""
    sidecars = image_reader_input_sidecars(image_reader_writer, image_files)
    previous_sidecar = (
        None
        if previous_stage_file is None
        else segmentation_reader_input_sidecar(image_reader_writer, previous_stage_file)
    )
    return (
        *(Path(path) for path in image_files),
        *sidecars,
        *((Path(previous_stage_file),) if previous_stage_file is not None else ()),
        *((previous_sidecar,) if previous_sidecar is not None else ()),
    )
