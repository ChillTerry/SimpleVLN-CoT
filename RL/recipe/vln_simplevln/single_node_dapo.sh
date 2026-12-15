#!/usr/bin/env bash
# Device and batch configuration shared by the single-node DAPO launchers.

greatest_common_divisor() {
  local left=$1 right=$2 remainder
  while (( right != 0 )); do
    remainder=$((left % right))
    left=$right
    right=$remainder
  done
  printf '%s\n' "$left"
}

nearest_default_batch_size() {
  local multiple=$1
  local lower=$((32 / multiple * multiple))
  local upper=$((lower + multiple))
  if (( lower > 0 && 32 - lower <= upper - 32 )); then
    printf '%s\n' "$lower"
  else
    printf '%s\n' "$upper"
  fi
}

configure_single_node_batches() {
  local name
  for name in ROLLOUT_N PPO_MICRO_BATCH_SIZE TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE; do
    if [[ -v $name && ! ${!name} =~ ^[1-9][0-9]*$ ]]; then
      echo "${name} must be a positive integer" >&2
      return 2
    fi
  done

  local micro_batch_total=$((NGPUS * PPO_MICRO_BATCH_SIZE))
  # The trainer multiplies both batches by ROLLOUT_N before distributing rows.
  local train_multiple=$((NGPUS / $(greatest_common_divisor "$NGPUS" "$ROLLOUT_N")))
  local mini_multiple=$((micro_batch_total / $(greatest_common_divisor "$micro_batch_total" "$ROLLOUT_N")))
  local train_is_set=${TRAIN_BATCH_SIZE+x} mini_is_set=${PPO_MINI_BATCH_SIZE+x}

  if [[ $train_is_set ]] && (( TRAIN_BATCH_SIZE % train_multiple != 0 )); then
    echo "TRAIN_BATCH_SIZE must be a multiple of ${train_multiple} for ${NGPUS} devices and ROLLOUT_N=${ROLLOUT_N}" >&2
    return 2
  fi
  if [[ $mini_is_set ]]; then
    if (( PPO_MINI_BATCH_SIZE % mini_multiple != 0 )); then
      printf 'PPO_MINI_BATCH_SIZE must be a multiple of %s with these devices, ROLLOUT_N and PPO_MICRO_BATCH_SIZE\n' \
        "$mini_multiple" >&2
      return 2
    fi
  else
    PPO_MINI_BATCH_SIZE=$(nearest_default_batch_size "$mini_multiple")
    if [[ $train_is_set ]] && (( PPO_MINI_BATCH_SIZE > TRAIN_BATCH_SIZE )); then
      PPO_MINI_BATCH_SIZE=$((TRAIN_BATCH_SIZE / mini_multiple * mini_multiple))
      if (( PPO_MINI_BATCH_SIZE == 0 )); then
        echo "TRAIN_BATCH_SIZE must be at least ${mini_multiple} to fit a PPO_MINI_BATCH_SIZE" >&2
        return 2
      fi
    fi
  fi

  if [[ ! $train_is_set ]]; then
    TRAIN_BATCH_SIZE=$PPO_MINI_BATCH_SIZE
    if [[ $mini_is_set ]]; then
      TRAIN_BATCH_SIZE=$(nearest_default_batch_size "$train_multiple")
      if (( TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE )); then
        TRAIN_BATCH_SIZE=$PPO_MINI_BATCH_SIZE
      fi
    fi
  fi
  if (( TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE )); then
    echo "TRAIN_BATCH_SIZE must be at least PPO_MINI_BATCH_SIZE" >&2
    return 2
  fi
  if [[ ! $train_is_set && $TRAIN_BATCH_SIZE != 32 || ! $mini_is_set && $PPO_MINI_BATCH_SIZE != 32 ]]; then
    printf 'Using TRAIN_BATCH_SIZE=%s and PPO_MINI_BATCH_SIZE=%s for %s devices\n' \
      "$TRAIN_BATCH_SIZE" "$PPO_MINI_BATCH_SIZE" "$NGPUS" >&2
  fi
  export TRAIN_BATCH_SIZE PPO_MINI_BATCH_SIZE
}

configure_single_node_dapo() {
  local backend=$1
  shift
  if ! [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]]; then
    echo 'Set CUDA_VISIBLE_DEVICES to a comma-separated list of device IDs, e.g. 0,1,2,3' >&2
    return 2
  fi

  local -a devices
  local -A seen=()
  local device
  IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
  for device in "${devices[@]}"; do
    if [[ ${seen[$device]+present} ]]; then
      echo "CUDA_VISIBLE_DEVICES contains duplicate device ID ${device}" >&2
      return 2
    fi
    seen[$device]=1
  done
  local device_count=${#devices[@]}
  if [[ ${NGPUS-$device_count} != "$device_count" ]]; then
    echo "NGPUS must match the ${device_count} devices in CUDA_VISIBLE_DEVICES" >&2
    return 2
  fi
  if [[ ${NNODES-1} != 1 ]]; then
    echo 'NNODES must be 1 for a single-node launcher' >&2
    return 2
  fi
  export NGPUS=$device_count NNODES=1

  # Use explicit Hydra values as inputs to the same topology and batch checks.
  local override raw_key key name value
  for override in "$@"; do
    raw_key=${override%%=*}
    key=${raw_key#++}
    key=${key#[+~]}
    case $key in
      trainer|data|actor_rollout_ref|actor_rollout_ref.actor|actor_rollout_ref.actor.fsdp_config|actor_rollout_ref.rollout)
        echo "Use individual Hydra options under ${key} for single-node training" >&2
        return 2
        ;;
      trainer.nnodes) name=NNODES ;;
      trainer.n_gpus_per_node) name=NGPUS ;;
      actor_rollout_ref.actor.fsdp_config.fsdp_size) name=FSDP_SIZE ;;
      actor_rollout_ref.rollout.tensor_model_parallel_size) name=ROLLOUT_TP ;;
      actor_rollout_ref.rollout.n) name=ROLLOUT_N ;;
      data.train_batch_size) name=TRAIN_BATCH_SIZE ;;
      actor_rollout_ref.actor.ppo_mini_batch_size) name=PPO_MINI_BATCH_SIZE ;;
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu) name=PPO_MICRO_BATCH_SIZE ;;
      *) continue ;;
    esac
    value=${override#*=}
    if [[ $override != *=* || $raw_key == "+$key" || $raw_key == "~$key" || ! $value =~ ^[1-9][0-9]*$ ]]; then
      echo "Set ${key} to a positive integer with ${key}=N" >&2
      return 2
    fi
    if [[ ( $name == NNODES || $name == NGPUS ) && $value != "${!name}" ]]; then
      echo "${key} must match ${name}=${!name} for this single-node launcher" >&2
      return 2
    fi
    export "$name=$value"
  done

  local default_tp=1 default_micro=4
  if [[ $backend == gpu ]]; then
    default_micro=2
    if (( NGPUS % 2 == 0 )); then
      default_tp=2
    fi
  fi
  export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
  export FSDP_SIZE=${FSDP_SIZE:-$NGPUS} ROLLOUT_TP=${ROLLOUT_TP:-$default_tp}
  export ROLLOUT_N=${ROLLOUT_N-8} PPO_MICRO_BATCH_SIZE=${PPO_MICRO_BATCH_SIZE-$default_micro}
  export LOG_PROB_MICRO=${LOG_PROB_MICRO:-4} GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-48}
  export ROLLOUT_WINDOW=${ROLLOUT_WINDOW:-${VLN_ROLLOUT_WINDOW:-$((NGPUS * ${VLN_DEFAULT_WORKERS_PER_GPU:-6}))}}
  export NUM_WORKERS=${NUM_WORKERS:-$ROLLOUT_WINDOW}
  configure_single_node_batches
}
