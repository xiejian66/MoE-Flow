#!/usr/bin/env bash
# Preserve the installed PP call sites and their wheel identity for offline inspection.
set -euo pipefail
id=${1:?unique run ID}
project=$(pwd -P)
dest="$project/runs/$id"
mkdir "$dest"
source /workspace/moe/venv/bin/activate
site=$(python -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))')
printf '%q ' bash cuda/capture_contract.sh "$id" > "$dest/command.txt"
printf '\n' >> "$dest/command.txt"
date -Iseconds > "$dest/captured-at.txt"
python -c 'import importlib.metadata as m,sys; print(sys.version); print("vllm",m.version("vllm")); print("torch",m.version("torch")); print("safetensors",m.version("safetensors"))' > "$dest/versions.txt"
files=(vllm/distributed/parallel_state.py vllm/v1/worker/gpu_worker.py
       vllm/v1/worker/gpu/model_runner.py vllm/v1/worker/gpu/input_batch.py
       vllm/v1/worker/gpu/pp_utils.py vllm/model_executor/models/qwen3_moe.py)
cd "$site"
sha256sum "${files[@]}" > "$dest/installed-files.sha256"
tar -czf "$dest/installed-vllm-source.tar.gz" "${files[@]}"
grep -nE 'class (PPHandler|InputBatch|AsyncIntermediateTensors|Qwen3Moe|GroupCoordinator)|def (record_batch|prepare_inputs|execute_model|receive|broadcast|_reap_completed_isends|i(send|recv)_tensor_dict)|step_timing.record_batch|kv_connector.(pre_forward|finish_forward)|_pp_send_work =|return self.pp_handler.relay_aux_hidden_states|num_computed_prefill_tokens_np=batch_req_state|main_stream.wait_event' "${files[@]}" > "$dest/call-sites.txt"
