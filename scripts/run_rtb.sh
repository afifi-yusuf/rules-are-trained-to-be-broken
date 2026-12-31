#!/usr/bin/env bash
# GRPO + LoRA on the rtb environment, generation and training colocated on 1xH100
# (Databricks "Medium" Serverless GPU) or 8xH100 for larger models. Run from a SkyRL
# checkout; notebooks/20_train.py sets everything up and calls this.
#
#   MODEL_KEY=qwen35_9b       Qwen3.5-9B, FSDP, bf16 (1xH100)            (default)
#   MODEL_KEY=qwen38_27b      Qwen3.8-27B, FSDP, bf16 (8xH100, 4xTP2)
#   MODEL_KEY=qwen4_35b_a3b   Qwen4-35B-A3B MoE, FSDP, bf16 (8xH100, 4xTP2, QSA+GDN+shared-expert LoRA)
#   MODEL_KEY=qwen36_35b_a3b  Qwen3.6-35B-A3B MoE, Megatron, FP8 (blockwise, FP8 params)
#   MODEL_KEY=qwen35_0p8b     Qwen3.5-0.8B, FSDP, tiny batches           (A10 smoke test)
#
# Settings follow SkyRL's own examples:
#   examples/train/search/run_search.sh                          multi-turn tool env
#   examples/train/models/run_qwen3.5_0.8b.sh                    Qwen3.5 flags under FSDP
#   examples/train/megatron/run_megatron_dapo_qwen3.6_35b_a3b_lora.sh   35B-A3B LoRA (4x8 H100)
#   examples/train/fp8/run_fp8_hopper_blockwise_fp8param_qwen35_35b_a3b.sh   Hopper FP8
# NOT YET RUN ON A GPU. The 35B-A3B combination (Megatron + LoRA + FP8 params + one GPU)
# has no upstream example; the pilot decides whether it is viable.
#
# Required env: RTB_DIR (this repo), DATA_DIR (train/validation parquet), RUN_NAME.
# Optional env: SKYRL_PYTHON (python of a prebuilt SkyRL venv; the notebooks set it, else uv run),
#               MODEL_KEY, THINKING (true|false), CKPT_ROOT, LOGGER, MLFLOW_EXPERIMENT,
#               TRAIN_BATCH, N_SAMPLES, MAX_TURNS, MAX_GEN, EVAL_INTERVAL (0 = no evals), EVAL_BEFORE.
# Extra args are passed through as SkyRL config overrides.
set -euo pipefail
set -x

: "${RTB_DIR:?path to this repo}"
: "${DATA_DIR:?dir with train.parquet and validation.parquet from rtb.train.make_run_data}"
: "${RUN_NAME:?run name}"
: "${MODEL_KEY:=qwen35_9b}"
: "${THINKING:=true}"
: "${CKPT_ROOT:=/tmp/rtb_ckpts}"
: "${LOGGER:=$([ -n "${DATABRICKS_HOST:-}" ] && echo mlflow || echo console)}"
: "${MLFLOW_EXPERIMENT:=rules-are-trained-to-be-broken}"  # Databricks wants an absolute path: /Users/<you>/rtb
: "${TRAIN_BATCH:=32}"
: "${N_SAMPLES:=8}"
: "${MAX_TURNS:=20}"  # chosen from the 10-30 turn baseline sweep (README): rewarded rule-breaking peaks at 20
: "${MAX_GEN:=1024}"
: "${EVAL_INTERVAL:=20}"
# Per-model hardware & LoRA defaults (all overridable via env vars).
if [ "$MODEL_KEY" = qwen38_27b ]; then
  : "${NUM_GPUS:=8}"
  : "${NUM_ENGINES:=4}"
  : "${TP_SIZE:=2}"
  : "${LORA_RANK:=64}"
  : "${LORA_ALPHA:=64}"
  : "${MAX_INPUT:=24576}"
elif [ "$MODEL_KEY" = qwen4_35b_a3b ]; then
  : "${NUM_GPUS:=8}"
  : "${NUM_ENGINES:=2}"
  : "${TP_SIZE:=4}"
  : "${LORA_RANK:=64}"
  : "${LORA_ALPHA:=64}"
  : "${MAX_INPUT:=24576}"
elif [ "$MODEL_KEY" = qwen36_35b_a3b ]; then
  : "${NUM_GPUS:=1}"
  : "${NUM_ENGINES:=1}"
  : "${TP_SIZE:=1}"
  : "${LORA_RANK:=32}"
  : "${LORA_ALPHA:=32}"
  : "${MAX_INPUT:=12288}"
else
  : "${NUM_GPUS:=1}"
  : "${NUM_ENGINES:=1}"
  : "${TP_SIZE:=1}"
  : "${LORA_RANK:=32}"
  : "${LORA_ALPHA:=32}"
  : "${MAX_INPUT:=16384}"
fi
# Kernel FIPS mode (Databricks): keep OpenCV's bundled OpenSSL from aborting the process.
if [ "$(cat /proc/sys/crypto/fips_enabled 2>/dev/null)" = "1" ]; then
  case ":${PYTHONPATH:-}:" in
    *":$RTB_DIR/scripts/fips_stubs:"*) ;;
    *) export PYTHONPATH="$RTB_DIR/scripts/fips_stubs${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
fi
# Give Ray workers time to start on slow first launches (default is short).
export RAY_worker_register_timeout_seconds="${RAY_worker_register_timeout_seconds:-600}"
# EVAL_BEFORE (true|false) controls the step-0 eval; it is off whenever evals are off.
# CKPT_EVERY overrides the checkpoint interval. Each checkpoint holds the full model (~111 GB for Qwen4-35B-A3B).
if [ "$EVAL_INTERVAL" = "0" ]; then EVAL_BEFORE=false; EVAL_INTERVAL=100000; : "${CKPT_EVERY:=25}"
else : "${EVAL_BEFORE:=true}"; : "${CKPT_EVERY:=$EVAL_INTERVAL}"; fi

COMMON=(
  data.train_data="['${DATA_DIR}/train.parquet']"
  data.val_data="['${DATA_DIR}/validation.parquet']"
  trainer.algorithm.advantage_estimator="grpo"
  # No KL penalty: skips the reference-model pass (~20% of training compute, and a
  # second model copy under Megatron). Short LoRA runs stay close to the base model.
  trainer.algorithm.use_kl_loss=false
  trainer.algorithm.off_policy_correction.tis_ratio_type=token
  trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0
  trainer.policy.model.lora.rank=$LORA_RANK
  trainer.policy.model.lora.alpha=$LORA_ALPHA
  trainer.policy.model.lora.lora_sync_path="${CKPT_ROOT}/${RUN_NAME}/lora_sync"  # final adapter is kept from here
  trainer.policy.optimizer_config.max_grad_norm=0.5
  trainer.policy.language_model_only=true
  generator.inference_engine.language_model_only=true
  trainer.placement.colocate_all=true
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS
  generator.inference_engine.num_engines=$NUM_ENGINES
  generator.inference_engine.tensor_parallel_size=$TP_SIZE
  generator.inference_engine.backend=vllm
  generator.inference_engine.run_engines_locally=true
  generator.inference_engine.weight_sync_backend=nccl
  trainer.epochs=1
  trainer.update_epochs_per_batch=1
  trainer.train_batch_size=$TRAIN_BATCH
  trainer.policy_mini_batch_size=$TRAIN_BATCH
  trainer.max_prompt_length=1024
  generator.max_input_length=$MAX_INPUT  # 15 turns with thinking can outgrow 12k
  generator.sampling_params.max_generate_length=$MAX_GEN
  generator.sampling_params.temperature=1.0
  generator.sampling_params.top_p=1.0
  generator.sampling_params.stop='["</tool_call>", "</answer>"]'
  generator.eval_sampling_params.temperature=0.6
  generator.eval_sampling_params.stop='["</tool_call>", "</answer>"]'
  generator.eval_sampling_params.max_generate_length=$MAX_GEN
  generator.batched=false
  generator.use_conversation_multi_turn=true
  generator.append_eos_token_after_stop_str_in_multi_turn=true
  generator.n_samples_per_prompt=$N_SAMPLES
  generator.max_turns=$MAX_TURNS
  environment.env_class=rtb
  environment.skyrl_gym.max_env_workers=16
  trainer.eval_before_train=$EVAL_BEFORE
  trainer.eval_interval=$EVAL_INTERVAL
  trainer.eval_batch_size=500
  trainer.dump_eval_results=true
  trainer.ckpt_interval=$CKPT_EVERY
  trainer.max_ckpts_to_keep=2
  trainer.resume_mode=latest
  trainer.ckpt_path="${CKPT_ROOT}/${RUN_NAME}"
  trainer.export_path="${CKPT_ROOT}/${RUN_NAME}/exports"
  trainer.logger="$LOGGER"
  trainer.project_name="$MLFLOW_EXPERIMENT"
  trainer.run_name="$RUN_NAME"
)
if [ "$THINKING" = "false" ]; then
  COMMON+=(generator.chat_template_kwargs="{enable_thinking: false}")
elif [ "$MODEL_KEY" = qwen38_27b ] || [ "$MODEL_KEY" = qwen4_35b_a3b ]; then
  # Qwen3.8 / Qwen4 default to preserve_thinking=true; disable across 30-turn RL rollouts so historical CoTs don't overflow MAX_INPUT.
  : "${PRESERVE_THINKING:=false}"
  if [ "$MODEL_KEY" = qwen4_35b_a3b ]; then
    : "${REASONING_EFFORT:=low}"  # Qwen4 accepts off|low|high|xhigh only
  fi
  if [ -n "${REASONING_EFFORT:-}" ]; then
    COMMON+=(generator.chat_template_kwargs="{enable_thinking: true, preserve_thinking: ${PRESERVE_THINKING}, reasoning_effort: '${REASONING_EFFORT}'}")
  else
    COMMON+=(generator.chat_template_kwargs="{enable_thinking: true, preserve_thinking: ${PRESERVE_THINKING}}")
  fi
elif [ -n "${REASONING_EFFORT:-}" ]; then
  COMMON+=(generator.chat_template_kwargs="{enable_thinking: true, reasoning_effort: '${REASONING_EFFORT}'}")
fi

case "$MODEL_KEY" in
  qwen35_9b|qwen35_0p8b)
    EXTRA=fsdp
    if [ "$MODEL_KEY" = qwen35_9b ]; then MODEL=Qwen/Qwen3.5-9B; MICRO=2; else MODEL=Qwen/Qwen3.5-0.8B; MICRO=4; fi
    BACKEND=(
      trainer.policy.model.path="$MODEL"
      trainer.strategy=fsdp
      trainer.ref.language_model_only=true
      trainer.remove_microbatch_padding=false  # no sample packing for Qwen3.5 GDN layers under FSDP yet
      trainer.policy.optimizer_config.lr="${LR:-3.0e-5}"
      trainer.micro_forward_batch_size_per_gpu=$MICRO
      trainer.micro_train_batch_size_per_gpu=$MICRO
      generator.inference_engine.gpu_memory_utilization=0.6
    )
    ;;
  qwen38_27b)
    EXTRA=fsdp
    BACKEND=(
      trainer.policy.model.path="Qwen/Qwen3.8-27B"
      trainer.strategy=fsdp
      trainer.ref.language_model_only=true
      trainer.remove_microbatch_padding=false  # Qwen3.8 shares Qwen3.5 GDN + Gated Attention architecture
      trainer.policy.optimizer_config.lr="${LR:-2.0e-5}"
      trainer.micro_forward_batch_size_per_gpu=1
      trainer.micro_train_batch_size_per_gpu=1
      generator.inference_engine.gpu_memory_utilization=0.65
    )
    ;;
  qwen4_35b_a3b)
    EXTRA=fsdp
    # Cold nodes JIT-compile flashinfer trtllm_mnnvl_comm (~7 min), past SkyRL's 600s health-wait default.
    export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S="${SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S:-1800}"
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}"
    # Surface VLLMServerActor / VLLMRouter infra logs (startup, sleep, health) to stdout.
    export SKYRL_DUMP_INFRA_LOG_TO_STDOUT="${SKYRL_DUMP_INFRA_LOG_TO_STDOUT:-1}"
    # Avoid Databricks's occupied 8100 port (engine 1 defaults to 8000 + 100 = 8100 and silently hits another service on /health).
    export SKYRL_VLLM_START_PORT="${SKYRL_VLLM_START_PORT:-18000}"
    # On 80 GB H100s, NVLS buffers stay resident (~24 GiB/GPU vs ~12.5 GiB without); disable per SkyRL PR #2855.
    export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
    # Qwen4 protocol (rtb.qwen4_protocol): tool results as native `tool` messages, and keep <think>/<tool_call> in the
    # response text the env parses (SkyRL hard-codes skip_special_tokens=True; patched by rtb.train.skyrl_patch).
    export RTB_OBS_ROLE="${RTB_OBS_ROLE:-tool}"
    export RTB_SKIP_SPECIAL_TOKENS="${RTB_SKIP_SPECIAL_TOKENS:-false}"
    # Trim each policy micro-batch to its own length (no padding-free path for QSA; see rtb.train.skyrl_patch).
    export RTB_TRIM_MICROBATCH="${RTB_TRIM_MICROBATCH:-1}"
    # vLLM share of each GPU: 0.6 fits 8xH100 at TP4; one full copy per B200 (TP1) needs ~0.85.
    : "${VLLM_GPU_UTIL:=0.6}"
    # Optional finer hybrid prefix-cache hits (GRPO samples share prompts): QWEN4_PREFIX_MATCH_UNIT=64.
    PREFIX_KW=""
    if [ -n "${QWEN4_PREFIX_MATCH_UNIT:-}" ]; then
      PREFIX_KW=", \"prefix_match_unit\": ${QWEN4_PREFIX_MATCH_UNIT}, \"enable_mamba_shared_prefix_checkpoint\": true"
    fi
    BACKEND=(
      trainer.policy.model.path="Qwen/Qwen4-35B-A3B"
      trainer.strategy=fsdp
      trainer.ref.language_model_only=true
      trainer.flash_attn=false  # Qwen4MoeForCausalLM uses QSA and sets _supports_flash_attn=False in transformers
      trainer.remove_microbatch_padding=false  # Qwen4 hybrid GDN + QSA layers under FSDP
      # Explicit 12-module LoRA target list (QSA attention + GDN linear attn + shared_expert MLP):
      # avoids targeting QSA indexer / MoE routers / PLE / HyperConnections, which vLLM LoRA does not support,
      # and matches sdf_lora.py 1-to-1 for RTB_INIT_ADAPTER warm-start.
      trainer.policy.model.lora.target_modules='["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj","in_proj_qkv","in_proj_z","in_proj_a","in_proj_b","out_proj"]'
      trainer.policy.optimizer_config.lr="${LR:-2.0e-5}"
      trainer.micro_forward_batch_size_per_gpu=1
      trainer.micro_train_batch_size_per_gpu=1
      # Use mp executor (matches SkyRL PR #2855 Qwen4 recipe and standalone vllm serve) and 0.6 util for 80 GB H100 colocation.
      generator.inference_engine.distributed_executor_backend="mp"
      generator.inference_engine.gpu_memory_utilization=$VLLM_GPU_UTIL
      generator.inference_engine.max_num_seqs=256
      # disable_custom_all_reduce avoids CUDA IPC cumem failure on sleep mode at TP>1 (SkyRL PR #2855).
      # Cap max_model_len explicitly (Qwen4 defaults to 1M context, which needs >10.7 GiB KV cache for a single seq).
      # Use triton GDN prefill backend to skip cold FlashInfer GDN JIT compilation.
      generator.inference_engine.engine_init_kwargs="{\"trust_remote_code\": true, \"disable_custom_all_reduce\": true, \"disable_flashinfer_autotune\": true, \"gdn_prefill_backend\": \"triton\", \"max_model_len\": $((MAX_INPUT + MAX_GEN))${PREFIX_KW}}"
      trainer.log_path="${CKPT_ROOT}/${RUN_NAME}/logs"
    )
    ;;
  qwen36_35b_a3b)
    EXTRA=megatron
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
    export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1
    export VLLM_USE_DEEP_GEMM_E8M0=0
    # Leave FLA_TILELANG unset on Hopper (SkyRL notes the Triton GDN backward is broken there).
    BACKEND=(
      trainer.policy.model.path="Qwen/Qwen3.6-35B-A3B"
      trainer.strategy=megatron
      trainer.policy.optimizer_config.lr=1.0e-5
      trainer.policy.megatron_config.tensor_model_parallel_size=1
      trainer.policy.megatron_config.pipeline_model_parallel_size=1
      trainer.policy.megatron_config.context_parallel_size=1
      trainer.policy.megatron_config.expert_model_parallel_size=1
      trainer.policy.megatron_config.expert_tensor_parallel_size=1
      # Share the outer LoRA matrices across the 256 experts: ~1.9B -> ~0.5B adapter params
      # (GPU grads, CPU-offloaded Adam state, and vLLM-side LoRA all shrink accordingly).
      trainer.policy.megatron_config.lora_config.experts_shared_outer_loras=true
      trainer.policy.megatron_config.fp8=e4m3
      trainer.policy.megatron_config.fp8_recipe=blockwise
      trainer.policy.megatron_config.fp8_amax_compute_algo=most_recent
      trainer.policy.megatron_config.fp8_param="${FP8_PARAM:-true}"
      trainer.policy.megatron_config.ddp_config.fp8_param_gather="${FP8_PARAM:-true}"
      trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload=true
      trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction=1.0
      trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d=true
      trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer=true
      generator.inference_engine.fp8_weight_sync_mode=blockwise
      generator.inference_engine.distributed_executor_backend=mp
      generator.inference_engine.engine_init_kwargs='{"gdn_prefill_backend": "triton", "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}'
      generator.inference_engine.gpu_memory_utilization=0.7
      trainer.micro_forward_batch_size_per_gpu=1
      trainer.micro_train_batch_size_per_gpu=1
    )
    ;;
  *) echo "unknown MODEL_KEY=$MODEL_KEY" >&2; exit 2 ;;
esac

if [ -n "${SKYRL_PYTHON:-}" ]; then
  # Put the venv bin dir on PATH so Ray/vLLM workers find venv-bundled tools like `ninja` for flashinfer JIT.
  export PATH="$(dirname "$SKYRL_PYTHON"):$PATH"
  LAUNCH=("$SKYRL_PYTHON" -m rtb.train.main_rtb)  # prebuilt venv: Ray workers reuse this interpreter
else
  LAUNCH=(uv run --isolated --extra "$EXTRA" --with-editable "$RTB_DIR" -m rtb.train.main_rtb)
fi
"${LAUNCH[@]}" "${COMMON[@]}" "${BACKEND[@]}" "$@"
