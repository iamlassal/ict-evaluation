"""Separate video adapters for Transformers 4.57.1; one prediction interface.

Heavy imports are local so CLI help and result handling need no model libraries.
"""

import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

from evaluation.prompts import few_shot_conversation

MODEL_IDS = {
    "qwen3vl": "Qwen/Qwen3-VL-2B-Instruct",
    "smolvlm2": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "internvl3": "OpenGVLab/InternVL3-2B-hf",
}
GENERATION = {
    "do_sample": False,
    "num_beams": 1,
    "num_return_sequences": 1,
    "max_new_tokens": 16,
    "return_dict_in_generate": False,
}


def video_timeline(sample):
    """Validate source timing without modifying or sorting the Dataset sample."""
    indices = list(sample["frame_indices"])
    fps, total = sample["fps"], sample["total_frames"]
    if not math.isfinite(fps) or fps <= 0 or type(total) is not int or total < 1:
        raise ValueError("Video needs positive original FPS and total_frames")
    if not indices or len(indices) != len(sample["frames"]):
        raise ValueError("Frames and original frame indices must have equal, nonzero lengths")
    if any(type(i) is not int or not 0 <= i < total for i in indices):
        raise ValueError("Frame indices must be integers within the original recording")
    if any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("Frame indices must be strictly chronological, without duplicates")
    timestamps = [i / fps for i in indices]
    if "timestamps" in sample and sample["timestamps"] != timestamps:
        raise ValueError("Dataset timestamps disagree with original indices/FPS")
    requested = sample.get("requested_frames", len(indices))
    if requested == "all":
        if indices != list(range(total)):
            raise ValueError("All-frames input must contain every original frame")
    elif type(requested) is not int or requested != len(indices):
        raise ValueError("Requested frame count does not match selected frames")
    return {
        "frame_indices": indices, "fps": fps, "total_frames": total,
        "timestamps": timestamps, "duration": total / fps,
        "requested_frames": requested, "selected_frames": len(indices),
    }


def _video_input(sample):
    import numpy as np
    from transformers.video_utils import VideoMetadata

    timing = video_timeline(sample)
    video = np.stack([np.asarray(frame.convert("RGB")) for frame in sample["frames"]])
    metadata = VideoMetadata(
        total_num_frames=timing["total_frames"], fps=timing["fps"],
        duration=timing["duration"], frames_indices=timing["frame_indices"].copy(),
        height=video.shape[1], width=video.shape[2],
    )
    timing["input_shape"] = list(video.shape)
    timing["frame_sha256"] = [hashlib.sha256(frame.tobytes()).hexdigest() for frame in video]
    return video, metadata, timing


def _render(processor, prompt):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    # Render only: never ask apply_chat_template to decode or sample the video.
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _check_metadata(actual, timing, expected_indices):
    if (list(actual.frames_indices) != expected_indices or actual.fps != timing["fps"]
            or actual.total_num_frames != timing["total_frames"]
            or actual.duration != timing["duration"]):
        raise ValueError("Processor changed source video timing or resampled frames")
    timing["processor_frame_indices"] = list(actual.frames_indices)


def _finish_inputs(inputs, timing, expected_indices):
    metadata = inputs.pop("video_metadata")
    if len(metadata) != 1:
        raise ValueError("Expected metadata for exactly one video")
    _check_metadata(metadata[0], timing, expected_indices)
    # 4.57.1 BatchFeature cannot tensorize VideoMetadata. Remove it first.
    inputs.convert_to_tensors("pt")
    timing["tensor_shapes"] = {key: list(value.shape) for key, value in inputs.items()}
    return inputs


def prepare_qwen3vl(processor, sample, prompt):
    video, metadata, timing = _video_input(sample)
    count = len(video)
    if count < 2:
        raise ValueError("Qwen3-VL video processing requires at least two frames")
    if processor.video_processor.temporal_patch_size != 2 or processor.video_processor.merge_size != 2:
        raise ValueError("Unexpected Qwen3-VL temporal/spatial patch configuration")
    rendered = _render(processor, prompt)
    inputs = processor(
        text=[rendered], videos=[video], return_metadata=True,
        text_kwargs={"add_special_tokens": False, "truncation": False},
        videos_kwargs={
            "video_metadata": [metadata], "do_sample_frames": False,
            "input_data_format": "channels_last", "return_tensors": "pt",
        },
    )
    # Qwen pads an odd final frame to form pairs, including its timestamp list.
    # Record this architectural padding; never change the Dataset's indices.
    expected = timing["frame_indices"] + ([timing["frame_indices"][-1]] if count % 2 else [])
    inputs = _finish_inputs(inputs, timing, expected)
    grid = inputs["video_grid_thw"].tolist()
    if len(grid) != 1 or grid[0][0] != (count + 1) // 2:
        raise ValueError("Qwen3-VL temporal grid does not match the supplied frames")
    timing["video_grid_thw"] = grid
    timing["temporal_padding_frames"] = count % 2
    t, h, w = grid[0]
    if inputs["pixel_values_videos"].shape[0] != t*h*w:
        raise ValueError("Qwen3-VL pixel patches do not match the video grid")
    tokens = inputs["input_ids"][0].tolist().count(processor.video_token_id)
    if tokens != t*h*w // 4:
        raise ValueError("Qwen3-VL video tokens do not match the supplied frames")
    timing.update(processed_frames=t*2, video_token_count=tokens)
    timing["timestamp_text"] = [
        f"<{(a / timing['fps'] + b / timing['fps']) / 2:.1f} seconds>"
        for a, b in zip(expected[::2], expected[1::2])
    ]
    return inputs, rendered, timing


def prepare_smolvlm2(processor, sample, prompt):
    video, metadata, timing = _video_input(sample)
    if "presentation_order" in sample:
        # Validate the original timeline first. Only the visual content moves;
        # native timestamps describe fixed presentation slots, not source time.
        order = sample["presentation_order"]
        if sorted(order) != list(range(len(video))):
            raise ValueError("presentation_order must permute the selected frames")
        timing["timeline_basis"] = "presentation slots; see source for original provenance"
        timing["source"] = video_timeline(sample)
        timing["presentation_order"] = order
        timing["presented_source_indices"] = [sample["frame_indices"][i] for i in order]
        timing["presented_source_timestamps"] = [sample["frame_indices"][i] / sample["fps"] for i in order]
        timing["frame_sha256"] = [timing["frame_sha256"][i] for i in order]
        video = video[order]
    rendered = _render(processor, prompt)
    inputs = processor(
        # SmolVLM counts videos per conversation: [batch][video][T,H,W,C].
        # Qwen's flat list is NOT the correct outer layout here.
        text=[rendered], videos=[[video]], return_metadata=True,
        text_kwargs={"add_special_tokens": False, "truncation": False},
        videos_kwargs={
            "video_metadata": [metadata], "do_sample_frames": False,
            "input_data_format": "channels_last", "return_tensors": "pt",
        },
    )
    inputs = _finish_inputs(inputs, timing, timing["frame_indices"])
    if tuple(inputs["pixel_values"].shape[:2]) != (1, len(video)):
        raise ValueError("SmolVLM2 processed frame count does not match the supplied frames")
    timing["temporal_padding_frames"] = 0
    tokens = inputs["input_ids"][0].tolist().count(processor.image_token_id)
    if tokens != len(video) * processor.image_seq_len:
        raise ValueError("SmolVLM2 image tokens do not match the supplied frames")
    timing.update(processed_frames=inputs["pixel_values"].shape[1], video_token_count=tokens)
    # This is the native 4.57.1 format: subsecond precision is retained in the
    # audit metadata, but the processor itself truncates displayed timestamps.
    timing["timestamp_text"] = [
        f"Frame from {int(t // 60):02d}:{int(t % 60):02d}:" for t in timing["timestamps"]
    ]
    return inputs, rendered, timing


def prepare_smolvlm2_text(processor, prompt):
    """Language-only control: no image/video placeholders or visual metadata."""
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor.tokenizer([rendered], return_tensors="pt", add_special_tokens=False,
                                 truncation=False)
    return inputs, rendered, {"input_order": "text-only", "timestamp_text": [],
                              "processed_frames": 0, "video_token_count": 0}


def prepare_qwen3vl_few_shot(processor, sample, prompt, demonstrations):
    messages = few_shot_conversation(sample, prompt, demonstrations)
    samples = [*demonstrations, sample]
    prepared = [_video_input(item) for item in samples]
    if any(len(video) < 2 for video, _, _ in prepared):
        raise ValueError("Qwen3-VL requires at least two frames per video")
    if processor.video_processor.temporal_patch_size != 2 or processor.video_processor.merge_size != 2:
        raise ValueError("Unexpected Qwen3-VL temporal/spatial patch configuration")
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[rendered], videos=[video for video, _, _ in prepared], return_metadata=True,
        text_kwargs={"add_special_tokens": False, "truncation": False},
        videos_kwargs={
            "video_metadata": [metadata for _, metadata, _ in prepared],
            "do_sample_frames": False, "input_data_format": "channels_last", "return_tensors": "pt",
        },
    )
    metadata = inputs.pop("video_metadata")
    grids = inputs["video_grid_thw"].tolist()
    if len(metadata) != len(samples) or len(grids) != len(samples):
        raise ValueError("Qwen3-VL did not return every demonstration and target video")
    audit = []
    for index, (item, (video, _, timing), actual, grid) in enumerate(zip(samples, prepared, metadata, grids)):
        count = len(video)
        expected = timing["frame_indices"] + ([timing["frame_indices"][-1]] if count % 2 else [])
        _check_metadata(actual, timing, expected)
        if grid[0] != (count + 1) // 2:
            raise ValueError(f"Qwen3-VL changed the frame count for {item['trial_id']}")
        timing.update({
            "trial_id": item["trial_id"], "role": "target" if index == len(samples)-1 else "demonstration",
            "video_grid_thw": grid, "temporal_padding_frames": count % 2,
            "processed_frames": grid[0]*2, "video_token_count": math.prod(grid) // 4,
            "timestamp_text": [f"<{(a / timing['fps'] + b / timing['fps']) / 2:.1f} seconds>"
                               for a, b in zip(expected[::2], expected[1::2])],
        })
        audit.append(timing)
    inputs.convert_to_tensors("pt")
    patches = sum(t*h*w for t, h, w in grids)
    if inputs["pixel_values_videos"].shape[0] != patches:
        raise ValueError("Qwen3-VL pixel patches do not match all video grids")
    if inputs["input_ids"][0].tolist().count(processor.video_token_id) != patches // 4:
        raise ValueError("Qwen3-VL video tokens do not match all supplied videos")
    return inputs, rendered, {
        "videos": audit, "conversation": messages,
        "video_token_count": sum(video["video_token_count"] for video in audit),
        "timestamp_text": [text for video in audit for text in video["timestamp_text"]],
        "tensor_shapes": {key: list(value.shape) for key, value in inputs.items()},
    }


def prepare_smolvlm2_few_shot(processor, sample, prompt, demonstrations):
    import torch
    from transformers.feature_extraction_utils import BatchFeature

    messages = few_shot_conversation(sample, prompt, demonstrations)
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    samples = [*demonstrations, sample]
    parts = rendered.split(processor.video_token)
    if len(parts) != len(samples) + 1:
        raise ValueError("SmolVLM2 chat template did not include all video placeholders")
    expanded = parts[0]
    pixels, masks, audit = [], [], []
    for index, item in enumerate(samples):
        video, metadata, timing = _video_input(item)
        # Process separately: 4.57.1's batched video formatter assumes a common
        # frame count. Demonstrations and the target may have different lengths.
        vision = processor.video_processor(
            videos=[video], video_metadata=[metadata], do_sample_frames=False,
            input_data_format="channels_last", return_tensors="pt", return_metadata=True, do_pad=True,
        )
        if tuple(vision["pixel_values"].shape[:2]) != (1, len(video)):
            raise ValueError(f"SmolVLM2 changed the frame count for {item['trial_id']}")
        if len(vision["video_metadata"]) != 1:
            raise ValueError("SmolVLM2 did not return exactly one video's metadata")
        _check_metadata(vision["video_metadata"][0], timing, timing["frame_indices"])
        # Use Smol's own timestamp/image-token expansion for this video only.
        expanded += processor.expand_text_with_video_tokens([processor.video_token], vision)[0] + parts[index+1]
        pixels.append(vision["pixel_values"])
        masks.append(vision["pixel_attention_mask"])
        timing.update({
            "trial_id": item["trial_id"], "role": "target" if index == len(samples)-1 else "demonstration",
            "temporal_padding_frames": 0,
            "processed_frames": vision["pixel_values"].shape[1],
            "video_token_count": vision["pixel_values"].shape[1] * processor.image_seq_len,
            "timestamp_text": [f"Frame from {int(t // 60):02d}:{int(t % 60):02d}:" for t in timing["timestamps"]],
        })
        audit.append(timing)
    # One conversation, all frames on the image axis, in video/turn order.
    # Never treat the separate videos as separate language-model batch items.
    inputs = BatchFeature(dict(processor.tokenizer([expanded], add_special_tokens=False, truncation=False, return_tensors="pt")))
    inputs["pixel_values"] = torch.cat(pixels, dim=1)
    inputs["pixel_attention_mask"] = torch.cat(masks, dim=1)
    total_frames = sum(len(item["frames"]) for item in samples)
    if tuple(inputs["pixel_values"].shape[:2]) != (1, total_frames):
        raise ValueError("SmolVLM2 did not include every demonstration and target frame")
    if inputs["input_ids"][0].tolist().count(processor.image_token_id) != total_frames * processor.image_seq_len:
        raise ValueError("SmolVLM2 image tokens do not match all supplied frames")
    return inputs, rendered, {
        "videos": audit, "conversation": messages, "expanded_prompt": expanded,
        "video_token_count": sum(video["video_token_count"] for video in audit),
        "timestamp_text": [text for video in audit for text in video["timestamp_text"]],
        "tensor_shapes": {key: list(value.shape) for key, value in inputs.items()},
    }


def _internvl_frame_tokens(processor, ids):
    """Count actual context-image IDs inside each native <img>...</img> block."""
    counts, current = [], None
    for token in ids:
        if token == processor.start_image_token_id and current is None:
            current = 0
        elif token == processor.image_token_id and current is not None:
            current += 1
        elif token == processor.end_image_token_id and current:
            counts.append(current)
            current = None
        elif current is not None or token in processor.image_ids:
            raise ValueError("InternVL has malformed frame token blocks")
    if current is not None:
        raise ValueError("InternVL has an unfinished frame token block")
    return counts


def prepare_internvl3(processor, sample, prompt, demonstrations=()):
    """Use native video expansion separately for unequal-length recordings.

    InternVL 4.57.1 drops video metadata from its final output and labels frames
    by ordinal, not time. Preserve this native text and save source timing in
    the audit. No image tiling, timestamp injection, or processor resampling.
    """
    import torch
    from transformers.feature_extraction_utils import BatchFeature

    messages = (few_shot_conversation(sample, prompt, demonstrations) if demonstrations else
                [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}])
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    samples = [*demonstrations, sample]
    parts = rendered.split(processor.video_token)
    if len(parts) != len(samples) + 1:
        raise ValueError("InternVL chat template did not include all video placeholders")
    expanded = parts[0]
    pixels, audit = [], []
    for index, item in enumerate(samples):
        video, metadata, timing = _video_input(item)
        # The native processor assumes a rectangular [videos, frames, C, H, W]
        # tensor. One video per call permits independent demonstration counts.
        vision = processor(
            text=[processor.video_token], videos=[video], return_tensors="pt",
            text_kwargs={"add_special_tokens": False, "truncation": False},
            videos_kwargs={"video_metadata": [metadata], "do_sample_frames": False,
                           "input_data_format": "channels_last", "return_tensors": "pt"},
        )
        values = vision["pixel_values"]
        if len(values.shape) != 4 or tuple(values.shape[:2]) != (len(video), 3):
            raise ValueError("InternVL processed frame count does not match the supplied frames")
        ids = vision["input_ids"][0].tolist()
        counts = _internvl_frame_tokens(processor, ids)
        if len(counts) != len(video) or any(n != processor.image_seq_length for n in counts):
            raise ValueError("InternVL frame tokens do not match all supplied frames")
        native_text = processor.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        frame_labels = [f"Frame{i + 1}:" for i in range(len(video))]
        offset = 0
        for label in frame_labels:
            position = native_text.find(label, offset)
            if position < 0:
                raise ValueError("InternVL native frame labels are missing or out of order")
            offset = position + len(label)
        expanded += native_text + parts[index + 1]
        pixels.append(values)
        timing.update({
            "trial_id": item.get("trial_id"),
            "role": "target" if index == len(samples)-1 else "demonstration",
            "processed_frames": values.shape[0], "temporal_padding_frames": 0,
            "video_token_count": sum(counts), "frame_token_counts": counts,
            "processed_frame_shape": list(values.shape[1:]),
            "frame_labels": frame_labels, "timestamp_text": [],
            "timestamp_encoding": "audit_only; native prompt uses frame ordinals",
            "processor_returns_video_metadata": False,
        })
        audit.append(timing)
    inputs = BatchFeature(dict(processor.tokenizer(
        [expanded], add_special_tokens=False, truncation=False, return_tensors="pt",
    )))
    inputs["pixel_values"] = torch.cat(pixels, dim=0)
    # Check the final conversation too: decoding/re-tokenizing native fragments
    # must preserve every visual block in demonstration/target order.
    counts = [n for video in audit for n in video["frame_token_counts"]]
    if _internvl_frame_tokens(processor, inputs["input_ids"][0].tolist()) != counts:
        raise ValueError("InternVL conversation lost or changed frame tokens")
    summary = {
        "conversation": messages, "expanded_prompt": expanded,
        "timestamp_text": [], "video_token_count": sum(counts),
        "tensor_shapes": {key: list(value.shape) for key, value in inputs.items()},
    }
    return inputs, rendered, ({**audit[0], **summary} if not demonstrations else {"videos": audit, **summary})


def prepare_internvl3_few_shot(processor, sample, prompt, demonstrations):
    if not demonstrations:
        raise ValueError("Few-shot prompting requires at least one visual demonstration")
    return prepare_internvl3(processor, sample, prompt, demonstrations)


def _check_internvl_geometry(inputs, timing, config):
    """Cross-check emitted tokens against actual pixels and vision geometry."""
    _, _, height, width = inputs["pixel_values"].shape
    patch_h, patch_w = config.vision_config.patch_size
    ratio = config.downsample_ratio
    side = height / patch_h * ratio
    if (height != width or patch_h != patch_w or height % patch_h or not side.is_integer()
            or config.vision_feature_select_strategy != "default"):
        raise ValueError("InternVL video tensors have unsupported vision geometry")
    expected = int(side) ** 2
    for video in timing.get("videos", [timing]):
        if any(n != expected for n in video["frame_token_counts"]):
            raise ValueError("InternVL visual tokens disagree with processed resolution and model patch/downsample configuration")
        video["visual_tokens_per_processed_frame"] = expected


def read_adapter_metadata(path):
    """Stage 9 adapters carry the immutable base revision used for training."""
    path = Path(path)
    metadata = json.loads((path / "training_metadata.json").read_text())
    adapter = json.loads((path / "adapter_config.json").read_text())
    if (metadata.get("model_id") != MODEL_IDS["smolvlm2"]
            or adapter.get("base_model_name_or_path") != MODEL_IDS["smolvlm2"]
            or not isinstance(metadata.get("revision"), str)
            or len(metadata["revision"]) != 40
            or any(c not in "0123456789abcdef" for c in metadata["revision"])):
        raise ValueError("Adapter must identify SmolVLM2 and its exact base commit")
    if adapter.get("peft_type") != "LORA":
        raise ValueError("Stage 9 requires a LoRA adapter")
    metadata["adapter_sha256"] = hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
    return metadata


def load_lora_adapter(model, path):
    """Load native PEFT adapters while preserving saved FP32 LoRA precision."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    config = json.loads((Path(path) / "adapter_config.json").read_text())
    expected = {name for name, _ in model.named_modules()
                if re.fullmatch(r"model\.text_model\.layers\.[0-9]+\.self_attn\.(q_proj|v_proj)", name)}
    if (not expected or set(config.get("target_modules", [])) != expected
            or config.get("r") != 8 or config.get("lora_alpha") != 16
            or config.get("lora_dropout") != 0.05 or config.get("bias") != "none"
            or config.get("modules_to_save") or config.get("use_dora") or config.get("use_rslora")):
        raise ValueError("Adapter does not match the approved decoder-only LoRA configuration")
    model.load_adapter(str(path), is_trainable=False)
    for name, parameter in model.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            parameter.data = parameter.data.float()
    state = load_file(str(Path(path) / "adapter_model.safetensors"))
    state = {key.removeprefix("base_model.model."): value for key, value in state.items()}
    loaded = set_peft_model_state_dict(model, state)
    if loaded.unexpected_keys or any(".lora_" in key for key in loaded.missing_keys):
        raise ValueError("Adapter weights do not match the selected base model")
    model.requires_grad_(False)


def load_predictor(name, device="auto", local_files_only=False, revision="main", *, adapter_path=None,
                   max_new_tokens=16):
    """Return (predict(sample, prompt, demonstrations=()), model_info)."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    generation = {**GENERATION, "max_new_tokens": max_new_tokens}
    if name not in MODEL_IDS:
        raise ValueError(f"Unknown model: {name!r}")
    adapter_info = None
    if adapter_path is not None:
        if name != "smolvlm2":
            raise ValueError("Stage 9 adapters are supported only for smolvlm2")
        adapter_info = read_adapter_metadata(adapter_path)
        if revision != "main" and revision != adapter_info["revision"]:
            raise ValueError("Requested revision differs from the adapter's base commit")
        revision = adapter_info["revision"]
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    if transformers.__version__ != "4.57.1":
        raise ValueError("This video integration requires transformers==4.57.1; install the project dependencies")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    expected_type, expected_class, expected_processor = (
        ("qwen3_vl", "Qwen3VLForConditionalGeneration", "Qwen3VLProcessor")
        if name == "qwen3vl" else
        ("smolvlm", "SmolVLMForConditionalGeneration", "SmolVLMProcessor")
        if name == "smolvlm2" else
        ("internvl", "InternVLForConditionalGeneration", "InternVLProcessor")
    )
    model_id = MODEL_IDS[name]
    config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
    if config.model_type != expected_type:
        raise ValueError(f"Unexpected checkpoint model_type: {config.model_type}")
    resolved_revision = getattr(config, "_commit_hash", None) or revision
    processor = AutoProcessor.from_pretrained(
        model_id, revision=resolved_revision, local_files_only=local_files_only,
    )
    if type(processor).__name__ != expected_processor:
        raise ValueError(f"Unexpected processor: {type(processor).__name__}")
    if name == "internvl3":
        if type(processor.video_processor).__name__ != "InternVLVideoProcessor":
            raise ValueError("InternVL requires its native InternVLVideoProcessor")
        if processor.image_token_id != config.image_token_id:
            raise ValueError("InternVL processor and checkpoint image token IDs disagree")
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, config=config, revision=resolved_revision, local_files_only=local_files_only,
        dtype=dtype, attn_implementation="sdpa", use_safetensors=True,
    )
    if type(model).__name__ != expected_class:
        raise ValueError(f"Unexpected model architecture: {type(model).__name__}")
    if adapter_path is not None:
        # Injection starts in the base dtype. Restore saved FP32 LoRA weights
        # after promoting them, avoiding a lossy BF16 round trip at reload.
        load_lora_adapter(model, adapter_path)
    model.to(device).eval()
    prepare = prepare_qwen3vl if name == "qwen3vl" else prepare_smolvlm2
    prepare_few = prepare_qwen3vl_few_shot if name == "qwen3vl" else prepare_smolvlm2_few_shot
    if name == "internvl3":
        prepare, prepare_few = prepare_internvl3, prepare_internvl3_few_shot

    def predict(sample, prompt, demonstrations=()):
        memory_error = None
        peak_bytes = None
        if device == "cuda":  # PyTorch uses this API for ROCm as well.
            torch.cuda.synchronize()
            try:
                torch.cuda.reset_peak_memory_stats()
            except (AttributeError, RuntimeError, NotImplementedError) as exc:
                memory_error = str(exc)
        started = time.perf_counter()
        if sample is None:
            if name != "smolvlm2" or demonstrations:
                raise ValueError("Text-only control supports SmolVLM2 without demonstrations")
            inputs, rendered, timing = prepare_smolvlm2_text(processor, prompt)
        elif demonstrations:
            inputs, rendered, timing = prepare_few(processor, sample, prompt, demonstrations)
        else:
            inputs, rendered, timing = prepare(processor, sample, prompt)
        if name == "internvl3":
            _check_internvl_geometry(inputs, timing, config)
        input_ids = inputs["input_ids"][0].tolist()
        # Check the complete expanded conversation, including demonstrations and
        # the generation budget. Never truncate tokens to fit the checkpoint.
        text_config = getattr(config, "text_config", config)
        limits = [getattr(text_config, "max_position_embeddings", None),
                  getattr(processor.tokenizer, "model_max_length", None)]
        limits = [limit for limit in limits if type(limit) is int and 0 < limit < 10**12]
        if limits and len(input_ids) + generation["max_new_tokens"] > min(limits):
            raise ValueError(
                f"{name} context limit {min(limits)} tokens exceeded: {len(input_ids)} input "
                f"+ {generation['max_new_tokens']} generation tokens. Explicitly reduce --frames "
                "or --shots/--example-frames; input truncation is disabled."
            )
        input_text = processor.tokenizer.decode(input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        offset = 0
        for timestamp in timing["timestamp_text"]:
            position = input_text.find(timestamp, offset)
            if position < 0:
                raise ValueError("Processor prompt is missing the expected chronological video timestamps")
            offset = position + len(timestamp)
        # Tokenizer-only BatchEncoding contains integer tensors and accepts no dtype.
        inputs = inputs.to(device=device) if sample is None else inputs.to(device=device, dtype=dtype)
        if device == "cuda":
            torch.cuda.synchronize()
        prepared = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**inputs, **generation)
        if device == "cuda":
            torch.cuda.synchronize()
        generated_at = time.perf_counter()
        # These checkpoints are decoder-only: retain only the newly generated IDs.
        response = processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]
        if device == "cuda":
            torch.cuda.synchronize()
        finished = time.perf_counter()
        if device == "cuda" and memory_error is None:
            try:
                peak_bytes = torch.cuda.max_memory_allocated()
            except (AttributeError, RuntimeError, NotImplementedError) as exc:
                memory_error = str(exc)
        return {
            "raw_response": response, "rendered_prompt": rendered,
            "model_input_text": input_text, "input_ids": input_ids, "video": timing,
            "preprocessing_seconds": prepared - started,
            "generation_seconds": generated_at - prepared,
            "total_seconds": finished - started,
            "peak_gpu_allocated_bytes": peak_bytes,
            "gpu_memory_unavailable_reason": memory_error if device == "cuda" else "CPU inference",
        }

    # Training uses this same predictor/model so validation cannot drift from
    # the benchmark's preprocessing, generation, decoding or measurements.
    predict.model = model
    predict.processor = processor
    return predict, {
        **({"adapter": {"path": str(Path(adapter_path).resolve()), **adapter_info}} if adapter_info else {}),
        "model_id": model_id, "revision": resolved_revision,
        "architecture": type(model).__name__, "processor": type(processor).__name__,
        "video_processor": type(processor.video_processor).__name__,
        "device": device, "dtype": str(dtype), "attention_implementation": "sdpa",
        "generation": {**model.generation_config.to_dict(), **generation},
        "hardware": {
            "backend": ("rocm" if torch.version.hip else "cuda") if device == "cuda" else "cpu",
            "gpu_name": torch.cuda.get_device_name() if device == "cuda" else None,
            "torch_version": torch.__version__, "rocm_version": torch.version.hip,
            "cuda_version": torch.version.cuda,
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor() or None,
        },
    }
