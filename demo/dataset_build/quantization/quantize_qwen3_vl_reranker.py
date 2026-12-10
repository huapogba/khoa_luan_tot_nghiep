"""Save a bitsandbytes-quantized Qwen3-VL-Reranker-2B checkpoint."""

import argparse
from pathlib import Path

import torch


MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
OUTPUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=[4, 8], default=4, help="bitsandbytes weight precision")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="destination directory (default: quantization/qwen3-vl-reranker-2b-{bits}bit)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("CUDA is required for bitsandbytes quantization.")

    output_dir = args.output or OUTPUT_DIR / f"qwen3-vl-reranker-2b-{args.bits}bit"
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {output_dir}")

    try:
        import bitsandbytes  # noqa: F401
        from sentence_transformers import CrossEncoder
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "Quantization requires bitsandbytes and Transformers. "
            "Install bitsandbytes with: python -m pip install bitsandbytes"
        ) from exc

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if args.bits == 4:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

    print(f"Loading {MODEL_ID} in {args.bits}-bit...")
    model_kwargs = {
        "dtype": dtype,
        "quantization_config": quantization_config,
        "device_map": 0,
        "low_cpu_mem_usage": True,
        "offload_state_dict": True,
    }
    model = CrossEncoder(
        MODEL_ID,
        model_kwargs=model_kwargs,
    )

    model.save_pretrained(output_dir, create_model_card=False, safe_serialization=True)
    print(f"Quantized checkpoint saved to: {output_dir}")


if __name__ == "__main__":
    main()
