"""
Convert a fine-tuned Qwen3.5-0.8B triage model to RKLLM w8a8 format
for deployment on RK3588 NPU.

Usage (on OPi 5 Plus or cross-compile host):
    python -m src.phase5_triage_deployment.scripts.convert_to_rkllm \
        --base-model Qwen/Qwen3.5-0.8B \
        --adapter cmndcntrlcyber/qwen35-08b-triage-sft \
        --output-dir data/rkllm_triage

Requires: rkllm-toolkit (pip install rkllm-toolkit)
"""
import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def merge_adapter(base_model: str, adapter: str, output_dir: Path, token: str | None):
    """Merge LoRA adapter into base model for RKLLM export."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading base model: %s", base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype="auto", token=token
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, token=token)

    logger.info("Merging adapter: %s", adapter)
    model = PeftModel.from_pretrained(model, adapter, token=token)
    model = model.merge_and_unload()

    merged_dir = output_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    logger.info("Merged model saved to %s", merged_dir)
    return merged_dir


def convert_rkllm(merged_dir: Path, output_dir: Path, target_platform: str = "rk3588"):
    """Convert merged HF model to RKLLM w8a8 format."""
    try:
        from rkllm.api import RKLLM
    except ImportError:
        logger.error(
            "rkllm-toolkit not installed. Install with: pip install rkllm-toolkit\n"
            "Note: rkllm-toolkit requires ARM64 Linux (run on the OPi 5 Plus directly)"
        )
        raise SystemExit(1)

    logger.info("Initializing RKLLM converter for %s", target_platform)
    llm = RKLLM()

    logger.info("Loading model from %s", merged_dir)
    llm.load_huggingface(model=str(merged_dir))

    logger.info("Building RKLLM model (w8a8 quantization)...")
    llm.build(
        do_quantization=True,
        optimization_level=1,
        quantized_dtype="w8a8",
        target_platform=target_platform,
    )

    rkllm_path = output_dir / "triage.rkllm"
    llm.export_rkllm(str(rkllm_path))
    logger.info("RKLLM model exported to %s", rkllm_path)
    return rkllm_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert triage model to RKLLM w8a8 for RK3588 NPU"
    )
    parser.add_argument("--base-model", default=None,
                        help="Base model ID (inferred from --config when omitted)")
    parser.add_argument("--adapter", default=None,
                        help="HF Hub adapter ID or local path")
    parser.add_argument("--output-dir", default="data/rkllm_triage")
    parser.add_argument("--target-platform", default=None,
                        choices=["rk3588", "rk3588s"])
    parser.add_argument("--skip-merge", action="store_true",
                        help="Skip merge step if merged model already exists")
    parser.add_argument("--config", default=None,
                        help="Pipeline YAML config (used with --role)")
    parser.add_argument("--role", default=None,
                        help="Swarm role — reads deployment config from <role>")
    parser.add_argument("--wait", action="store_true", help="(ignored, for pipeline compat)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would run and exit")
    args = parser.parse_args()

    base_model = args.base_model
    adapter = args.adapter
    target_platform = args.target_platform or "rk3588"
    output_dir_str = args.output_dir

    if args.config and args.role:
        from src.config.settings import load_config
        config = load_config(args.config)
        role_cfg = config.get(args.role, {})
        deploy_cfg = role_cfg.get("deployment", {})
        if not base_model:
            base_model = role_cfg.get("base_model", "Qwen/Qwen3.5-0.8B")
        if not adapter:
            adapter = deploy_cfg.get("source_adapter") or role_cfg.get("sft", {}).get("output_adapter")
        if not args.target_platform:
            target_platform = deploy_cfg.get("target_platform", "rk3588")

    if not base_model:
        base_model = "Qwen/Qwen3.5-0.8B"
    if not adapter:
        raise SystemExit("--adapter required (or set deployment.source_adapter in config)")

    output_dir = Path(output_dir_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("RKLLM conversion: base=%s adapter=%s platform=%s", base_model, adapter, target_platform)
    if args.dry_run:
        logger.info("--dry-run set — not converting.")
        return

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    merged_dir = output_dir / "merged"
    if not args.skip_merge:
        merged_dir = merge_adapter(base_model, adapter, output_dir, token)
    else:
        if not merged_dir.exists():
            raise FileNotFoundError(f"Merged model not found at {merged_dir}")
        logger.info("Skipping merge, using existing: %s", merged_dir)

    convert_rkllm(merged_dir, output_dir, target_platform)
    logger.info("Triage RKLLM conversion complete.")


if __name__ == "__main__":
    main()
