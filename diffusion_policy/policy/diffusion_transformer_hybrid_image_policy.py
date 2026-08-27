"""
@File: diffusion_transformer_hybrid_image_policy.py
@Description: 基于 Diffusion Transformer 的 VLA (视觉-语言-动作) 策略网络。
              用于 LIBERO-Long 等长序列具身操作任务的连续动作生成。
@Core_Innovation: 
    1. Progress MLP: 动态自适应软门控机制，用于多视角视觉特征的融合。
    2. Zero-Shift Action Representation: 配合底层的对称归一化机制，原生保障夹爪等静止动作的高精度预测。
"""

from typing import Dict, Optional, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.common.robomimic_config_util import get_robomimic_config
from robomimic.algo import algo_factory
from robomimic.algo.algo import PolicyAlgo
import robomimic.utils.obs_utils as ObsUtils
import robomimic.models.base_nets as rmbn
import diffusion_policy.model.vision.crop_randomizer as dmvc
from diffusion_policy.common.pytorch_util import dict_apply, replace_submodules


class DiffusionTransformerHybridImagePolicy(BaseImagePolicy):
    """
    Diffusion Transformer 混合图像策略网络 (Hybrid Image Policy)。
    融合了多视角视觉特征 (ResNet)、物理本体感知特征 (Proprioception) 与语言指令嵌入 (Language Embeddings)。
    """
    def __init__(
        self, 
        shape_meta: dict, 
        noise_scheduler: DDPMScheduler,
        horizon: int, 
        n_action_steps: int, 
        n_obs_steps: int,
        num_inference_steps: Optional[int] = None,
        crop_shape: tuple = (76, 76),
        obs_encoder_group_norm: bool = False,
        eval_fixed_crop: bool = False,
        # VLA 架构参数
        lang_dim: int = 384,
        prog_mlp_dim: int = 5,
        # Transformer 架构参数
        n_layer: int = 8, 
        n_cond_layers: int = 0, 
        n_head: int = 4, 
        n_emb: int = 256,
        p_drop_emb: float = 0.0, 
        p_drop_attn: float = 0.3, 
        causal_attn: bool = True,
        time_as_cond: bool = True, 
        obs_as_cond: bool = True,
        pred_action_steps_only: bool = False, 
        robomimic_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        super().__init__()
        
        # 1. 解析特征维度配置并检查约束
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1, "动作维度必须是一维向量。"
        self.action_dim = action_shape[0]
        
        obs_shape_meta = shape_meta['obs']
        obs_config = {'low_dim': [], 'rgb': [], 'depth': [], 'scan': []}
        obs_key_shapes = dict()
        
        for key, attr in obs_shape_meta.items():
            obs_key_shapes[key] = list(attr['shape'])
            obs_type = attr.get('type', 'low_dim')
            if obs_type in obs_config:
                obs_config[obs_type].append(key)
            else:
                raise RuntimeError(f"不支持的观测类型: {obs_type}")

        # 2. 动态配置 Robomimic 视觉观测编码器
        # Robomimic requires a valid template task/dataset pair to construct the observation encoder.
        rm_kwargs = robomimic_kwargs or {
            'algo_name': 'bc_rnn', 
            'hdf5_type': 'image', 
            'task_name': 'square', 
            'dataset_type': 'ph'
        }
        config = get_robomimic_config(**rm_kwargs)
        
        with config.unlocked():
            config.observation.modalities.obs = obs_config
            if crop_shape is None:
                for _, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality['obs_randomizer_class'] = None
            else:
                crop_h, crop_w = crop_shape
                for _, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality.obs_randomizer_kwargs.crop_height = crop_h
                        modality.obs_randomizer_kwargs.crop_width = crop_w

        ObsUtils.initialize_obs_utils_with_config(config)
        policy: PolicyAlgo = algo_factory(
            algo_name=config.algo_name, 
            config=config,
            obs_key_shapes=obs_key_shapes, 
            ac_dim=self.action_dim, 
            device='cpu'
        )
        
        # 3. 提取并改造视觉编码器 (支持 GroupNorm 与固定裁剪)
        obs_encoder = policy.nets['policy'].nets['encoder'].nets['obs']
        if obs_encoder_group_norm:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=x.num_features//16, num_channels=x.num_features)
            )
        
        if eval_fixed_crop:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, rmbn.CropRandomizer),
                func=lambda x: dmvc.CropRandomizer(
                    input_shape=x.input_shape, crop_height=x.crop_height,
                    crop_width=x.crop_width, num_crops=x.num_crops, pos_enc=x.pos_enc
                )
            )

        self.obs_encoder = obs_encoder
        self.obs_feature_dim = self.obs_encoder.output_shape()[0] + lang_dim
        

        # 4. 初始化 Diffusion Transformer 主干网络
        input_dim = self.action_dim if obs_as_cond else (self.obs_feature_dim + self.action_dim)
        cond_dim = self.obs_feature_dim if obs_as_cond else 0
        
        self.model = TransformerForDiffusion(
            input_dim=input_dim, output_dim=input_dim, horizon=horizon,
            n_obs_steps=n_obs_steps, cond_dim=cond_dim,
            n_layer=n_layer, n_head=n_head, n_emb=n_emb,
            p_drop_emb=p_drop_emb, p_drop_attn=p_drop_attn,
            causal_attn=causal_attn, time_as_cond=time_as_cond,
            obs_as_cond=obs_as_cond, n_cond_layers=n_cond_layers
        )

        # 5. Progress MLP (动态自适应软门控)
        # 输入: 物理状态 (例如 ee_pos(3) + gripper(2) = 5D)
        self.progress_mlp = nn.Sequential(
            nn.Linear(prog_mlp_dim, 64), 
            nn.ReLU(), 
            nn.Linear(64, 1), 
            nn.Sigmoid()
        )

        
        # 6. 配置噪声调度器与掩码生成器
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=self.action_dim,
            obs_dim=0 if obs_as_cond else self.obs_feature_dim,
            max_n_obs_steps=n_obs_steps, fix_obs_steps=True, action_visible=False
        )
        self.normalizer = LinearNormalizer()
        
        # 记录超参数
        self.horizon = horizon
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_cond = obs_as_cond
        self.pred_action_steps_only = pred_action_steps_only
        self.kwargs = kwargs
        self.num_inference_steps = num_inference_steps or noise_scheduler.config.num_train_timesteps

    def _extract_obs_features(self, normalized_obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        多模态条件特征提取器
        提取并融合视觉特征、物理状态和语言指令。使用 Progress MLP 对双路视觉特征进行自适应软门控。
        
        Args:
            normalized_obs_dict: 归一化后的观测字典，张量形状已展平为 (B*To, ...)
        Returns:
            torch.Tensor: 拼接后的综合特征张量，形状为 (B*To, obs_feature_dim)
        """
        # 1. Progress MLP 计算软门控权重 Alpha (由 5 维物理状态推导)
        prog_in = torch.cat([
            normalized_obs_dict['ee_pos'], 
            normalized_obs_dict['gripper_states']
        ], dim=-1)
        alpha = self.progress_mlp(prog_in) # (B*To, 1)

        feature_list = []
        
        # 2. 视觉特征提取与自适应软融合 (Visual Feature Extraction & Soft Fusion)
        for key, net in self.obs_encoder.obs_nets.items():
            obs_tensor = normalized_obs_dict[key]

            # 保持 Channels Last 以触发底层硬件 (如 RTX 6000) 的计算加速
            if len(obs_tensor.shape) == 4:
                obs_tensor = obs_tensor.contiguous(memory_format=torch.channels_last)
            
            # 图像裁切增强
            if (hasattr(self.obs_encoder, 'obs_randomizers') and 
                self.obs_encoder.obs_randomizers is not None and 
                key in self.obs_encoder.obs_randomizers):
                randomizer = self.obs_encoder.obs_randomizers[key]
                if randomizer is not None:
                    obs_tensor = randomizer(obs_tensor)
            
            feat = net(obs_tensor) if net is not None else obs_tensor
            feat = feat.reshape(feat.shape[0], -1)
            
            # 根据 Alpha 权重动态分配第三人称与第一人称视角的注意力
            if key == 'agentview_rgb':
                feat = feat * alpha
            elif key == 'eye_in_hand_rgb':
                feat = feat * (1.0 - alpha)
                
            feature_list.append(feat)

        # 3. 语言指令特征注入 (Language Feature Injection)
        if 'task_emb' in normalized_obs_dict:
            emb_feat = normalized_obs_dict['task_emb'].reshape(normalized_obs_dict['task_emb'].shape[0], -1)
            feature_list.append(emb_feat)
        
        return torch.cat(feature_list, dim=-1)

    def conditional_sample(self, condition_data, condition_mask, cond=None, generator=None, **kwargs):
        """执行 DDPM 逆向去噪采样过程。"""
        model = self.model
        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=condition_data.shape, dtype=condition_data.dtype,
            device=condition_data.device, generator=generator
        )
        scheduler.set_timesteps(self.num_inference_steps)
        
        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            model_output = model(trajectory, t, cond)
            step_res = scheduler.step(model_output=model_output, timestep=t, sample=trajectory)
            trajectory = step_res.prev_sample
            
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        端到端动作预测 (End-to-End Action Prediction)
        结合当前观测环境，通过条件扩散模型逆向去噪生成未来动作序列。
        """
        assert 'past_action' not in obs_dict
        
        # 剥离无需 Normalizer 处理的特殊特征
        task_emb = obs_dict.pop('task_emb', None)
        normalized_obs = self.normalizer.normalize(obs_dict)
        
        # 状态恢复，避免破坏外部引用
        if task_emb is not None:
            normalized_obs['task_emb'] = task_emb
            obs_dict['task_emb'] = task_emb

        B, obs_horizon = next(iter(normalized_obs.values())).shape[:2]
        T_horizon, D_action, D_obs = self.horizon, self.action_dim, self.obs_feature_dim
        
        if self.obs_as_cond:
            # 展平观测张量进入特征提取器
            flat_nobs = dict_apply(normalized_obs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self._extract_obs_features(flat_nobs)
            cond = nobs_features.reshape(B, self.n_obs_steps, -1)
            
            shape = (B, self.n_action_steps, D_action) if self.pred_action_steps_only else (B, T_horizon, D_action)
            cond_data = torch.zeros(size=shape, device=self.device, dtype=self.dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            # Imprinting 模式
            flat_nobs = dict_apply(normalized_obs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self._extract_obs_features(flat_nobs).reshape(B, T_horizon, -1)
            
            shape = (B, T_horizon, D_action + D_obs)
            cond_data = torch.zeros(size=shape, device=self.device, dtype=self.dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :self.n_obs_steps, D_action:] = nobs_features[:, :self.n_obs_steps, :] 
            cond_mask[:, :self.n_obs_steps, D_action:] = True

        # Diffusion 逆向采样
        nsample = self.conditional_sample(cond_data, cond_mask, cond=cond, **self.kwargs)
        naction_pred = nsample[..., :D_action]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)
        
        if self.pred_action_steps_only:
            action = action_pred
        else:
            start = self.n_obs_steps - 1
            action = action_pred[:, start : start + self.n_action_steps]
        
        return {'action': action, 'action_pred': action_pred}

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def get_optimizer(self, transformer_weight_decay: float, obs_encoder_weight_decay: float, learning_rate: float, betas: tuple):
        optim_groups = self.model.get_optim_groups(weight_decay=transformer_weight_decay)
        encoder_params = list(self.obs_encoder.parameters()) + list(self.progress_mlp.parameters())      
        optim_groups.append({"params": encoder_params, "weight_decay": obs_encoder_weight_decay})
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """计算模型训练阶段的扩散生成 Loss (MSE)。"""
        assert 'valid_mask' not in batch
                  
        task_emb = batch['obs'].pop('task_emb', None)
        normalized_obs = self.normalizer.normalize(batch['obs'])
        
        if task_emb is not None: 
            normalized_obs['task_emb'] = task_emb
            batch['obs']['task_emb'] = task_emb
        
        nactions = self.normalizer['action'].normalize(batch['action'])
           
        batch_size, horizon = nactions.shape[:2]
        cond = None
        trajectory = nactions
        
        if self.obs_as_cond:
            flat_nobs = dict_apply(normalized_obs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            cond = self._extract_obs_features(flat_nobs).reshape(batch_size, self.n_obs_steps, -1)
            
            if self.pred_action_steps_only:
                start = self.n_obs_steps - 1
                trajectory = nactions[:, start : start + self.n_action_steps]
        else:
            flat_nobs = dict_apply(normalized_obs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self._extract_obs_features(flat_nobs).reshape(batch_size, horizon, -1)
            trajectory = torch.cat([nactions, nobs_features], dim=-1).detach()

        # 生成掩码与噪声
        condition_mask = torch.zeros_like(trajectory, dtype=torch.bool) if self.pred_action_steps_only else self.mask_generator(trajectory.shape)
        noise = torch.randn_like(trajectory)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (batch_size,), device=trajectory.device).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        
        # 计算 Loss 掩码
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = trajectory[condition_mask]
        
        # 模型预测
        pred = self.model(noisy_trajectory, timesteps, cond)
        pred_type = self.noise_scheduler.config.prediction_type
        
        if pred_type == 'epsilon': 
            target = noise
        elif pred_type == 'sample': 
            target = trajectory
        else: 
            raise ValueError(f"不支持的预测类型 (prediction_type): {pred_type}")
        
        # 计算 MSE Loss
        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        
        return loss.mean()