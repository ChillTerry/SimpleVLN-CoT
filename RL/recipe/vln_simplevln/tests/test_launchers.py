import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra import compose, initialize_config_dir
import pytest

RECIPE = Path(__file__).resolve().parents[1]


def launch(preset='qwen3vl_4b', **overrides):
    return launch_script(f'run_dapo_4node_{preset}.sh', **overrides)


def launcher_env(**overrides):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('VLN_', 'MODEL_', 'TRAIN_', 'PPO_', 'ROLLOUT_'))
           and key not in ('CUDA_VISIBLE_DEVICES', 'EXPERIMENT', 'FSDP_SIZE', 'GEN_BATCH_SIZE',
                           'GPU_MEM_UTIL', 'LOG_PROB_MICRO', 'MAX_MODEL_LEN', 'MAX_PROMPT_LENGTH',
                           'MAX_RESPONSE_LENGTH', 'NGPUS', 'NNODES', 'NUM_WORKERS', 'POLICY_FORMAT',
                           'COT_PROMPT_VERSION', 'PPU_SDK', 'PYTHON', 'RAY_ADDRESS', 'RAY_BIN', 'USE_REMOVE_PADDING')}
    env.update(MODEL_PATH='/path/to/model', DRY_RUN='1')
    env.update({key: str(value) for key, value in overrides.items()})
    return env


def launch_script(script, *args, **overrides):
    return subprocess.run(['bash', str(RECIPE / script), *args],
                          cwd='/tmp', env=launcher_env(**overrides), capture_output=True, text=True)


def launch_single_node(backend='gpu', *args, **overrides):
    defaults = {'PPU_SDK': '/vendor/sdk', **overrides}
    return launch_script(f'run_dapo_1node_qwen3vl_4b_{backend}.sh', *args, **defaults)


@pytest.mark.parametrize('preset,micro,logprob,padding', [
    ('qwen3vl_4b', '16', '32', 'True'), ('qwen3vl_8b', '16', '32', 'True'),
    ('qwen35_4b', '4', '8', 'False'), ('qwen35_9b', '2', '4', 'False'),
])
def test_presets_produce_valid_hydra_arguments(preset, micro, logprob, padding):
    result = launch(preset)
    assert result.returncode == 0, result.stderr
    args = shlex.split(result.stdout)
    OverridesParser.create().parse_overrides(args[3:])
    with initialize_config_dir(config_dir=str(RECIPE.parents[1] / 'verl/trainer/config'), version_base=None):
        config = compose(config_name='ppo_trainer', overrides=args[3:])
    assert config.algorithm.filter_groups.enable
    assert config.actor_rollout_ref.rollout.agent.default_agent_loop == 'vln_full_episode_agent'
    values = dict(arg.split('=', 1) for arg in args[3:])
    assert values['actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu'] == micro
    assert values['actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu'] == logprob
    assert values['actor_rollout_ref.model.use_remove_padding'] == padding
    assert Path(config.actor_rollout_ref.rollout.agent.agent_loop_config_path).is_file()
    assert values['trainer.logger'] == '[console]'
    assert values['actor_rollout_ref.rollout.max_model_len'] == '9216'


@pytest.mark.parametrize('override', [
    {'POLICY_FORMAT': 'legacy'}, {'VLN_POLICY_FORMAT': 'legacy'}, {'COT_PROMPT_VERSION': 'v3'},
    {'COT_PROMPT_VERSION': 'historical'}, {'VLN_COT_PROMPT_VERSION': 'v4'},
    {'NGPUS': '0'}, {'NUM_WORKERS': '0'}, {'ROLLOUT_TP': '3'},
    {'ROLLOUT_SCHEDULER': 'bad'}, {'MAX_MODEL_LEN': '4096'},
])
def test_invalid_settings_fail_before_startup(override):
    assert launch(**override).returncode != 0


@pytest.mark.parametrize('window', [2, 9])
def test_window_size_does_not_have_to_divide_worker_count(window):
    result = launch(ROLLOUT_SCHEDULER='window', NUM_WORKERS='8', ROLLOUT_WINDOW=window)
    assert result.returncode == 0, result.stderr


def test_remote_url_and_filter_flag_reach_ray_workers():
    result = launch(VLN_ENV_SERVER_URL='http://env.example:8002', FILTER_GROUPS_ENABLE='false')
    assert result.returncode == 0, result.stderr
    args = shlex.split(result.stdout)
    parsed = OverridesParser.create().parse_overrides(args[3:])
    values = {item.key_or_group: item.value() for item in parsed}
    assert values['ray_kwargs.ray_init.runtime_env.env_vars.VLN_ENV_SERVER_URL'] == 'http://env.example:8002'
    assert values['algorithm.filter_groups']['enable'] is False
    assert 'data.gen_batch_size' not in values


@pytest.mark.parametrize('name', [
    'model with spaces', 'model,checkpoint', "owner's-model", 'checkpoint=final',
    'model[final]{v1}', 'model"quoted"', 'model\\with\\slashes',
    'model\\"quoted"\\', '123',
])
def test_paths_and_names_remain_literal_hydra_strings(name):
    root = f'/tmp/{name}'
    result = launch(MODEL_PATH=root, TRAIN_FILE=f'{root}/train.parquet',
                    VAL_FILE=f'{root}/val.parquet', AGENT_CFG=f'{root}/agent.yaml',
                    CKPT_DIR=f'{root}/output', PROJECT=name, EXPERIMENT=name)
    assert result.returncode == 0, result.stderr
    args = shlex.split(result.stdout)[3:]
    with initialize_config_dir(config_dir=str(RECIPE.parents[1] / 'verl/trainer/config'), version_base=None):
        config = compose(config_name='ppo_trainer', overrides=args)
    assert config.actor_rollout_ref.model.path == root
    assert list(config.data.train_files) == [f'{root}/train.parquet']
    assert config.data.val_files == f'{root}/val.parquet'
    assert config.actor_rollout_ref.rollout.agent.agent_loop_config_path == f'{root}/agent.yaml'
    assert config.trainer.default_local_dir == f'{root}/output'
    assert config.trainer.project_name == name
    assert config.trainer.experiment_name == name


def test_launch_creates_log_and_preserves_training_failure(tmp_path):
    model = tmp_path / 'model with spaces'
    model.mkdir()
    data = tmp_path / 'episodes.parquet'
    data.touch()
    fake_python = tmp_path / 'python'
    fake_python.write_text(f'#!{sys.executable}\nprint("trainer started")\nraise SystemExit(17)\n')
    fake_python.chmod(0o755)
    log = tmp_path / 'new' / 'train.log'
    result = launch(DRY_RUN='0', PYTHON=fake_python, MODEL_PATH=model,
                    TRAIN_FILE=data, VAL_FILE=data, LOG_FILE=log, RAY_TMPDIR=tmp_path / 'ray')
    assert result.returncode == 17
    assert 'trainer started' in log.read_text()


@pytest.mark.parametrize('backend,count,tp,batch', [
    ('gpu', 1, 1, 32), ('gpu', 3, 1, 33), ('gpu', 4, 1, 32),
    ('ppu', 1, 1, 32), ('ppu', 6, 1, 33), ('ppu', 10, 1, 30),
    ('ppu', 16, 1, 32),
])
def test_single_node_defaults_follow_visible_devices(backend, count, tp, batch):
    devices = ','.join(map(str, range(count)))
    result = launch_single_node(backend, CUDA_VISIBLE_DEVICES=devices)
    assert result.returncode == 0, result.stderr
    args = shlex.split(result.stdout)[3:]
    with initialize_config_dir(config_dir=str(RECIPE.parents[1] / 'verl/trainer/config'), version_base=None):
        config = compose(config_name='ppo_trainer', overrides=args)

    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    ray_env = config.ray_kwargs.ray_init.runtime_env.env_vars
    assert (config.trainer.nnodes, config.trainer.n_gpus_per_node) == (1, count)
    assert (actor.fsdp_config.fsdp_size, rollout.tensor_model_parallel_size) == (count, tp)
    assert (config.data.train_batch_size, actor.ppo_mini_batch_size) == (batch, batch)
    assert (config.data.gen_batch_size, rollout.n) == (48, 8)
    size = count * (12 if backend == 'gpu' else 6)
    assert (rollout.agent.num_workers, ray_env.VLN_ROLLOUT_WINDOW) == (size, str(size))
    assert ray_env.VLN_POLICY_FORMAT == 'cot'
    assert ray_env.VLN_COT_PROMPT_VERSION == 'simplevln_subgoals_summary_v3'
    length = 9216
    assert rollout.max_model_len == (16384 if backend == 'gpu' else length)
    assert rollout.log_prob_max_token_len_per_gpu == length
    assert rollout.enable_prefix_caching
    if backend == 'gpu':
        assert actor.ppo_micro_batch_size_per_gpu == 4
        assert rollout.log_prob_micro_batch_size_per_gpu == 4
        assert rollout.gpu_memory_utilization == 0.8 and not rollout.enforce_eager
        assert rollout.engine_kwargs.vllm.async_scheduling
        assert rollout.engine_kwargs.vllm.mm_processor_kwargs.max_pixels == config.data.mm_processor_kwargs.max_pixels == 307200
    assert rollout.free_cache_engine == (backend == 'gpu')
    name = f'qwen3vl_4b_1node_{count}{backend}'
    if backend == 'gpu':
        name += f'_bs{batch}_n8'
    assert config.trainer.experiment_name == name + '_cot_simplevln_subgoals_summary_v3'
    if batch != 32:
        assert f'TRAIN_BATCH_SIZE={batch}' in result.stderr
        assert f'PPO_MINI_BATCH_SIZE={batch}' in result.stderr


@pytest.mark.parametrize('overrides,train,mini', [
    ({'TRAIN_BATCH_SIZE': 24}, 24, 24),
    ({'PPO_MINI_BATCH_SIZE': 12}, 33, 12),
    ({'PPO_MINI_BATCH_SIZE': 36}, 36, 36),
    ({'TRAIN_BATCH_SIZE': 36, 'PPO_MINI_BATCH_SIZE': 24}, 36, 24),
])
def test_single_node_batch_overrides(overrides, train, mini):
    result = launch_single_node(CUDA_VISIBLE_DEVICES='0,2,4,5,6,7', NGPUS=6, ROLLOUT_WINDOW=7, NUM_WORKERS=9,
                                ROLLOUT_TP=1, FSDP_SIZE=3, GEN_BATCH_SIZE=54, **overrides)
    assert result.returncode == 0, result.stderr
    values = dict(arg.split('=', 1) for arg in shlex.split(result.stdout)[3:])
    assert values['data.train_batch_size'] == str(train)
    assert values['actor_rollout_ref.actor.ppo_mini_batch_size'] == str(mini)
    assert values['+data.gen_batch_size'] == '54'
    assert values['actor_rollout_ref.rollout.tensor_model_parallel_size'] == '1'
    assert values['actor_rollout_ref.actor.fsdp_config.fsdp_size'] == '3'
    assert values['actor_rollout_ref.rollout.agent.num_workers'] == '9'
    assert values['++ray_kwargs.ray_init.runtime_env.env_vars.VLN_ROLLOUT_WINDOW'] == '"7"'


def test_single_node_hydra_batch_override_also_resolves_default_mini_batch():
    result = launch_single_node('gpu', 'data.train_batch_size=24', CUDA_VISIBLE_DEVICES='0,2,4')
    assert result.returncode == 0, result.stderr
    values = dict(arg.split('=', 1) for arg in shlex.split(result.stdout)[3:])
    assert values['data.train_batch_size'] == values['actor_rollout_ref.actor.ppo_mini_batch_size'] == '24'
    for override in ('trainer.nnodes=2', 'trainer.n_gpus_per_node=4', 'data.train_batch_size=32',
                     'trainer={nnodes:2}', 'data={train_batch_size:32}', '+trainer.nnodes=1'):
        bad = launch_single_node('gpu', override, CUDA_VISIBLE_DEVICES='0,2,4')
        assert bad.returncode == 2
        assert not bad.stdout


@pytest.mark.parametrize('backend', ['gpu', 'ppu'])
def test_single_node_requires_an_explicit_device_list(backend):
    result = launch_single_node(backend)
    assert result.returncode == 2
    assert 'CUDA_VISIBLE_DEVICES' in result.stderr


@pytest.mark.parametrize('window_var', ['ROLLOUT_WINDOW', 'VLN_ROLLOUT_WINDOW'])
def test_single_node_workers_follow_an_overridden_window(window_var):
    result = launch_single_node(CUDA_VISIBLE_DEVICES='0,2', **{window_var: 5})
    assert result.returncode == 0, result.stderr
    values = dict(arg.split('=', 1) for arg in shlex.split(result.stdout)[3:])
    assert values['actor_rollout_ref.rollout.agent.num_workers'] == '5'
    assert values['++ray_kwargs.ray_init.runtime_env.env_vars.VLN_ROLLOUT_WINDOW'] == '"5"'


@pytest.mark.parametrize('overrides,message', [
    ({'CUDA_VISIBLE_DEVICES': ''}, 'CUDA_VISIBLE_DEVICES'),
    ({'CUDA_VISIBLE_DEVICES': '0,,3'}, 'CUDA_VISIBLE_DEVICES'),
    ({'CUDA_VISIBLE_DEVICES': '0,2,'}, 'CUDA_VISIBLE_DEVICES'),
    ({'CUDA_VISIBLE_DEVICES': '0,-1'}, 'CUDA_VISIBLE_DEVICES'),
    ({'CUDA_VISIBLE_DEVICES': '0,2,0'}, 'duplicate'),
    ({'NGPUS': 2}, 'NGPUS'),
    ({'NNODES': 2}, 'NNODES'),
    ({'ROLLOUT_TP': 2}, 'ROLLOUT_TP'),
    ({'FSDP_SIZE': 2}, 'FSDP_SIZE'),
    ({'TRAIN_BATCH_SIZE': 32}, 'TRAIN_BATCH_SIZE'),
    ({'PPO_MINI_BATCH_SIZE': 32}, 'PPO_MINI_BATCH_SIZE'),
    ({'TRAIN_BATCH_SIZE': 24, 'PPO_MINI_BATCH_SIZE': 36}, 'TRAIN_BATCH_SIZE'),
    ({'TRAIN_BATCH_SIZE': 3, 'PPO_MICRO_BATCH_SIZE': 16}, 'PPO_MINI_BATCH_SIZE'),
])
def test_single_node_invalid_resources_fail_early(overrides, message):
    settings = {'CUDA_VISIBLE_DEVICES': '0,2,4', **overrides}
    result = launch_single_node(**settings)
    assert result.returncode == 2
    assert message in result.stderr
    assert not result.stdout


@pytest.mark.parametrize('overrides,log_dir,spill_dir,threshold', [
    ({}, '/data/simplevln-ray', '/data/simplevln-ray/spill', 0.99),
    ({'RAY_LOG_DIR': '/custom/ray logs', 'RAY_SPILL_DIR': '/custom/spill dir',
      'RAY_LOCAL_FS_CAPACITY_THRESHOLD': '0.97'}, '/custom/ray logs', '/custom/spill dir', 0.97),
])
def test_start_ray_resolves_storage_and_forwards_arguments(tmp_path, overrides, log_dir, spill_dir, threshold):
    capture = tmp_path / 'capture-ray'
    capture.write_text(f'#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n')
    capture.chmod(0o755)
    env = {key: value for key, value in os.environ.items()
           if key not in ('RAY_LOG_DIR', 'RAY_TMPDIR', 'RAY_SPILL_DIR', 'RAY_LOCAL_FS_CAPACITY_THRESHOLD')}
    env.update(RAY_BIN=str(capture), **overrides)
    result = subprocess.run(['bash', str(RECIPE / 'start_ray.sh'), '--block', '--num-gpus=4'],
                            cwd='/tmp', env=env, text=True, capture_output=True, check=True)
    args = json.loads(result.stdout)
    assert args[:2] == ['start', '--head']
    assert f'--temp-dir={log_dir}' in args
    assert f'--object-spilling-directory={spill_dir}' in args
    config = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--system-config='))
    assert json.loads(config)['local_fs_capacity_threshold'] == threshold
    assert args[-2:] == ['--block', '--num-gpus=4']


def test_ppu_ray_and_trainer_use_the_same_vendor_environment(tmp_path):
    sdk = tmp_path / 'vendor sdk'
    (sdk / 'CUDA_SDK' / 'lib64').mkdir(parents=True)
    bin_dir = tmp_path / 'vendor env' / 'bin'
    bin_dir.mkdir(parents=True)
    for name in ('ray', 'python'):
        capture = bin_dir / name
        capture.write_text(
            f'#!{sys.executable}\nimport json, os, sys\n'
            "keys = ('CUDA_HOME', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'RAY_ADDRESS', 'PYTHON')\n"
            'print(json.dumps([sys.argv[1:], {key: os.environ.get(key) for key in keys}]))\n'
        )
        capture.chmod(0o755)
    model = tmp_path / 'model'
    model.mkdir()
    train_file = tmp_path / 'episodes.parquet'
    train_file.touch()
    env = launcher_env(PYTHON=bin_dir / 'python', CUDA_VISIBLE_DEVICES='0,3',
                       DRY_RUN=0, TRAIN_FILE=train_file, MODEL_PATH=model, LOG_FILE=tmp_path / 'train.log',
                       RAY_LOG_DIR=tmp_path / 'ray', RAY_TMPDIR=tmp_path / 'ray')
    result = subprocess.run(
        ['bash', '-ec', 'PPU_SDK=$1\nsource "$2"\nbash "$3" --num-gpus=2\nbash "$4"', 'ppu', str(sdk),
         str(RECIPE / 'ppu_env.sh'), str(RECIPE / 'start_ray.sh'), str(RECIPE / 'run_dapo_1node_qwen3vl_4b_ppu.sh')],
        cwd='/tmp', env=env, text=True, capture_output=True, check=True,
    )
    (ray_args, ray_env), (train_args, train_env) = [json.loads(line) for line in result.stdout.splitlines()]
    assert ray_args[:2] == ['start', '--head'] and ray_args[-1] == '--num-gpus=2'
    assert train_args[:2] == ['-m', 'verl.trainer.main_ppo']
    assert ray_env['RAY_ADDRESS'] is None
    assert train_env['RAY_ADDRESS'] == 'auto'
    for key, value in ray_env.items():
        if key != 'RAY_ADDRESS':
            assert train_env[key] == value
    library_path = str(sdk / 'CUDA_SDK/lib64')
    assert ray_env['LD_LIBRARY_PATH'].split(':').count(library_path) == 1
