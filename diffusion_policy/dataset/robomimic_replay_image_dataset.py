"""
@File: robomimic_replay_image_dataset.py
@Description: Robomimic-format image sequence dataset used by the LIBERO-Long VLA experiments.
              Supports cached sequence access, fixed task-language embeddings, and
              zero-shift symmetric normalization for relative actions.
"""

import os
import copy
import shutil
import logging
import warnings
from typing import Dict, Optional

import h5py
import numpy as np
import torch
import zarr
from filelock import FileLock
from tqdm import tqdm
import concurrent.futures

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask
from diffusion_policy.common.normalize_util import (
    robomimic_abs_action_only_normalizer_from_stat,
    robomimic_abs_action_only_dual_arm_normalizer_from_stat,
    get_range_normalizer_from_stat,
    get_image_range_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats
)

warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
register_codecs()
logger = logging.getLogger(__name__)


def _get_symmetric_normalizer(stat: Dict[str, np.ndarray]) -> SingleFieldLinearNormalizer:
    """
    计算对称归一化器。
    采用逐维度求取绝对最大值的方式，将数据拉伸至 [-1, 1] 区间，
    并保持零动作映射到归一化空间中的零点。
    """
    max_abs = np.maximum(np.abs(stat['max']), np.abs(stat['min']))
    # 设定下限，防止完全静止的维度发生除以零的错误
    max_abs = np.clip(max_abs, 1e-4, None) 
    
    scale = 1.0 / max_abs
    offset = np.zeros_like(stat['max'])
    
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, 
        offset=offset, 
        input_stats_dict=stat
    )


class RobomimicReplayImageDataset(BaseImageDataset):
    """
    针对 Robomimic 数据格式的重放图像数据集。
    采用全显存映射机制，大幅加速视觉动作模型的训练采样速度。
    """
    def __init__(
            self,
            shape_meta: dict,
            dataset_path: str,
            horizon: int = 1,
            pad_before: int = 0,
            pad_after: int = 0,
            n_obs_steps: Optional[int] = None,
            abs_action: bool = False,
            rotation_rep: str = 'rotation_6d',
            use_legacy_normalizer: bool = False,
            use_cache: bool = True,
            seed: int = 42,
            val_ratio: float = 0.0,
            # Project-specific dataset options
            device: str = "cuda:0",
            task_emb_path: Optional[str] = None,
            dino_feats_path: Optional[str] = None,
            episodes_per_task: int = 50
        ):

        super().__init__()
        self._initialized = False
        self.device = torch.device(device)

        if rotation_rep == 'axis_angle':
            rotation_transformer = None
        else:
            rotation_transformer = RotationTransformer(from_rep='axis_angle', to_rep=rotation_rep)

        rgb_keys = []
        lowdim_keys = []
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            if attr.get('type', 'low_dim') == 'rgb':
                rgb_keys.append(key)
            else:
                lowdim_keys.append(key)

        # 缓存文件路径配置
        cache_zarr_path = dataset_path + '.zarr.zip'
        cache_lock_path = cache_zarr_path + '.lock'
        
        self.gpu_data = {}
        self.numpy_data = {} 
        
        # 1. Build or load the cached replay buffer.
        with FileLock(cache_lock_path):
            if not os.path.exists(cache_zarr_path):
                logger.info("未找到 Zarr 缓存，正在基于原始数据集构建...")
                temp_buffer = _convert_robomimic_to_replay(
                    store=zarr.MemoryStore(), 
                    shape_meta=shape_meta, 
                    dataset_path=dataset_path,
                    abs_action=abs_action, 
                    rotation_transformer=rotation_transformer
                )
                with zarr.ZipStore(cache_zarr_path) as zip_store:
                    temp_buffer.save_to_store(store=zip_store)

            logger.info(f"正在将缓存数据载入设备: {self.device}")
            with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                disk_buffer = ReplayBuffer(root=zarr.group(store=zip_store))
                
                for key in rgb_keys + lowdim_keys + ['action']:
                    logger.debug(f"正在挂载特征到显存: {key}")
                    raw_np = disk_buffer[key][:]
                    # 保留一维状态的 CPU 视图，供后续计算特征统计量使用
                    if key in lowdim_keys + ['action']:
                        self.numpy_data[key] = raw_np
                    # Materialize tensors on the configured dataset device.
                    self.gpu_data[key] = torch.from_numpy(raw_np).to(self.device)
                
                self.episode_ends = disk_buffer.meta['episode_ends'][:]
                n_episodes = disk_buffer.n_episodes

        self.replay_buffer = self.numpy_data

        # 2. 语言特征与离线视觉特征注入
        self.episodes_per_task = episodes_per_task
        
        if task_emb_path and os.path.exists(task_emb_path):
            self.task_embs = torch.load(task_emb_path, map_location=self.device)
            logger.info(f"语言特征已成功载入显存，共包含 {len(self.task_embs)} 条指令嵌入。")
        else:
            self.task_embs = None

        if dino_feats_path and os.path.exists(dino_feats_path):
            with zarr.ZipStore(dino_feats_path, mode='r') as dino_zs:
                dino_root = zarr.open(dino_zs, mode='r')
                dino_np = dino_root['dino_cls_token'][:]  
                self.dino_features = torch.from_numpy(dino_np).to(self.device)
            logger.info("预计算的离线视觉特征已成功载入显存。")
        else:
            self.dino_features = None

        # 3. 构建索引采样器
        key_first_k = {k: n_obs_steps for k in rgb_keys + lowdim_keys}
        val_mask = get_val_mask(n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
        self.train_mask = ~val_mask
        
        # 定义轻量化伪装缓冲区，仅用于辅助采样器计算序列索引
        class DummyBuffer:
            def __init__(self, n_epi, epi_ends):
                self.n_episodes = n_epi
                self.episode_ends = epi_ends
                self.meta = {'episode_ends': epi_ends}
            def keys(self): return []
        
        self.sampler = SequenceSampler(
            replay_buffer=DummyBuffer(n_episodes, self.episode_ends), 
            sequence_length=horizon, pad_before=pad_before, pad_after=pad_after,
            episode_mask=self.train_mask, key_first_k=key_first_k
        )

        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.abs_action = abs_action
        self.n_obs_steps = n_obs_steps
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.use_legacy_normalizer = use_legacy_normalizer
        self._initialized = True

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        使用 PyTorch 索引读取固定长度的时间序列样本。
        """
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = self.sampler.indices[idx]
        
        # 提取当前时间窗内的有效帧索引
        indices = np.arange(buffer_start_idx, buffer_end_idx)
        
        # 根据采样器规则计算所需的边缘填充数量
        pad_before = sample_start_idx
        pad_after = self.horizon - sample_end_idx
        
        # 执行边界填充逻辑：通过复制首尾帧来补齐固定序列长度
        if pad_before > 0:
            indices = np.concatenate([np.full(pad_before, indices[0]), indices])
        if pad_after > 0:
            indices = np.concatenate([indices, np.full(pad_after, indices[-1])])
            
        # Move indices to the configured dataset device.
        idx_tensor = torch.from_numpy(indices).long().to(self.device)
        idx_tensor_obs = idx_tensor[:self.n_obs_steps]

        obs_dict = {}
        # 针对图像特征的高级切片与实时归一化操作
        for key in self.rgb_keys:
            chunk = self.gpu_data[key][idx_tensor_obs]
            obs_dict[key] = chunk.permute(0, 3, 1, 2).float() / 255.0
            
        for key in self.lowdim_keys:
            obs_dict[key] = self.gpu_data[key][idx_tensor_obs].float()

        torch_data = {
            'obs': obs_dict,
            'action': self.gpu_data['action'][idx_tensor].float()
        }

        # Inject the fixed task-language condition when available.
        if self.task_embs is not None:
            # 动态计算当前回合对应的任务标识
            episode_idx = np.searchsorted(self.episode_ends, buffer_start_idx, side='right')
            task_id = episode_idx // self.episodes_per_task
            task_id = min(task_id, len(self.task_embs) - 1)
            emb = self.task_embs[task_id]
            torch_data['obs']['task_emb'] = emb.unsqueeze(0).expand(self.n_obs_steps, -1)

        if self.dino_features is not None:
            torch_data['obs']['dino_precomp'] = self.dino_features[idx_tensor_obs]

        return torch_data

    def cleanup(self):
        """清理生命周期中产生的临时资源"""
        if hasattr(self, 'tmp_dir') and self.tmp_dir is not None:
            if os.path.exists(self.tmp_dir): 
                shutil.rmtree(self.tmp_dir)
            self.tmp_dir = None

    def get_validation_dataset(self):
        """克隆当前实例并翻转掩码，生成对应的验证集"""
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.sampler.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, pad_after=self.pad_after,
            episode_mask=~self.train_mask
        )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        """根据当前数据集状态计算相应的特征归一化器"""
        normalizer = LinearNormalizer()
        stat = array_to_stats(self.replay_buffer['action'])
        if self.abs_action:
            if stat['mean'].shape[-1] > 10:
                this_normalizer = robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat)
            else:
                this_normalizer = robomimic_abs_action_only_normalizer_from_stat(stat)
            if self.use_legacy_normalizer: 
                this_normalizer = _get_symmetric_normalizer(stat)
        else:
            # 调用模块级函数，执行对称归一化，保障动作空间的零点准确性
            this_normalizer = _get_symmetric_normalizer(stat)
        normalizer['action'] = this_normalizer

        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])
            if key.endswith('pos'): this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('quat'): this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith('qpos'): this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('ori'): this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('states'): this_normalizer = get_range_normalizer_from_stat(stat)
            else: this_normalizer = get_range_normalizer_from_stat(stat)
            normalizer[key] = this_normalizer

        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        """获取全量动作张量"""
        return torch.from_numpy(self.replay_buffer['action'])

    def __len__(self):
        return len(self.sampler)


def _convert_actions(raw_actions, abs_action, rotation_transformer):
    """根据动作配置规范化动作表示形式"""
    actions = raw_actions
    if abs_action:
        is_dual_arm = False
        if raw_actions.shape[-1] == 14:
            raw_actions = raw_actions.reshape(-1, 2, 7)
            is_dual_arm = True
        pos = raw_actions[..., :3]
        rot = raw_actions[..., 3:6]
        gripper = raw_actions[..., 6:]
        if rotation_transformer is not None:
            rot = rotation_transformer.forward(rot)
        raw_actions = np.concatenate([pos, rot, gripper], axis=-1).astype(np.float32)
        if is_dual_arm: 
            raw_actions = raw_actions.reshape(-1, 20)
        actions = raw_actions
    return actions


def _convert_robomimic_to_replay(
        store, shape_meta, dataset_path, abs_action, rotation_transformer, 
        n_workers=None, max_inflight_tasks=None
    ):
    """将原始 HDF5 格式转换为适配内存流式读取的 Zarr 格式"""
    n_workers = 1
    max_inflight_tasks = 1

    rgb_keys, lowdim_keys = [], []
    for key, attr in shape_meta['obs'].items():
        if attr.get('type', 'low_dim') == 'rgb': 
            rgb_keys.append(key)
        else: 
            lowdim_keys.append(key)
    
    root = zarr.group(store)
    data_group = root.require_group('data', overwrite=True)
    meta_group = root.require_group('meta', overwrite=True)

    with h5py.File(dataset_path) as file:
        demos = file['data']
        episode_ends = []
        prev_end = 0
        for i in range(len(demos)):
            episode_length = demos[f'demo_{i}']['actions'].shape[0]
            episode_end = prev_end + episode_length
            prev_end = episode_end
            episode_ends.append(episode_end)
        n_steps = episode_ends[-1]
        episode_starts = [0] + episode_ends[:-1]
        _ = meta_group.array('episode_ends', episode_ends, dtype=np.int64, compressor=None, overwrite=True)

        for key in tqdm(lowdim_keys + ['action'], desc="正在载入低维物理数据"):
            data_key = 'actions' if key == 'action' else 'obs/' + key
            this_data = np.concatenate([demos[f'demo_{i}'][data_key][:].astype(np.float32) for i in range(len(demos))], axis=0)
            if key == 'action':
                this_data = _convert_actions(this_data, abs_action, rotation_transformer)
            _ = data_group.array(name=key, data=this_data, shape=this_data.shape, chunks=this_data.shape, compressor=None, dtype=this_data.dtype)
        
        def img_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx):
            zarr_arr[zarr_idx] = hdf5_arr[hdf5_idx]
            return True

        with tqdm(total=n_steps*len(rgb_keys), desc="正在载入图像数据", mininterval=1.0) as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = set()
                for key in rgb_keys:
                    c, h, w = tuple(shape_meta['obs'][key]['shape'])
                    img_arr = data_group.require_dataset(name=key, shape=(n_steps, h, w, c), chunks=(1, h, w, c), compressor=None, dtype=np.uint8)
                    for episode_idx in range(len(demos)):
                        hdf5_arr = demos[f'demo_{episode_idx}']['obs'][key]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                completed, futures = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                                pbar.update(len(completed))
                            zarr_idx = episode_starts[episode_idx] + hdf5_idx
                            futures.add(executor.submit(img_copy, img_arr, zarr_idx, hdf5_arr, hdf5_idx))
                completed, futures = concurrent.futures.wait(futures)
                pbar.update(len(completed))

    return ReplayBuffer(root)