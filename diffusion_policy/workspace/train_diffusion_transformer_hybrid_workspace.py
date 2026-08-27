"""
@File: train_diffusion_transformer_hybrid_workspace.py
@Description: VLA (Vision-Language-Action) 扩散模型训练工作区 (Trainer Workspace)。
              作为主入口，负责编排数据加载、模型初始化、EMA (指数移动平均) 更新、梯度累加以及验证环境的闭环测试 (Rollout)。
@Core_Innovation: 
    1. 高效训练管线: 完美集成 Hydra 配置驱动、梯度累加与 WandB 实验追踪。
    2. EMA 平滑权重: 维护独立的 EMA 模型副本，极大提升 Diffusion 策略在多步去噪推理时的稳定性与成功率。
"""

import os
import sys
import copy
import random
import pathlib
import logging

if __name__ == "__main__":
    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import hydra
import torch
import numpy as np
import tqdm
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.diffusion_transformer_hybrid_image_policy import DiffusionTransformerHybridImagePolicy
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

# 注册 Hydra 评估解析器
OmegaConf.register_new_resolver("eval", eval, replace=True)
logger = logging.getLogger(__name__)


class TrainDiffusionTransformerHybridWorkspace(BaseWorkspace):
    """
    Diffusion Transformer 混合架构的训练工作区类。
    管理整个训练生命周期，包括优化器步进、EMA 更新、日志记录与断点续训。
    """
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir: str = None):
        super().__init__(cfg, output_dir=output_dir)

        # 1. 设定全局随机种子，保证实验的可复现性
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # 2. 实例化核心策略模型
        self.model: DiffusionTransformerHybridImagePolicy = hydra.utils.instantiate(cfg.policy)

        # 3. 初始化 EMA (指数移动平均) 模型
        self.ema_model: DiffusionTransformerHybridImagePolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        # 4. 配置优化器与初始训练状态
        self.optimizer = self.model.get_optimizer(**cfg.optimizer)
        self.global_step = 0
        self.epoch = 0

    def run(self):
        """执行主训练循环"""
        cfg = copy.deepcopy(self.cfg)

        # 1. 断点续训 (Resume Training)
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                logger.info(f"正在从检查点恢复训练: {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # 2. 配置训练与验证数据集
        dataset: BaseImageDataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset), "数据集必须继承自 BaseImageDataset"
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        # 获取并同步归一化器 (Normalizer)
        normalizer = dataset.get_normalizer()
        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # 3. 配置学习率调度器
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs
            ) // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1
        )

        # 4. 配置 EMA 更新器
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)

        # 5. 配置环境闭环评估器 (Env Runner)
        env_runner: BaseImageRunner = hydra.utils.instantiate(
            cfg.task.env_runner, output_dir=self.output_dir
        )
        assert isinstance(env_runner, BaseImageRunner), "Runner 必须继承自 BaseImageRunner"

        # 6. 初始化 WandB 实验追踪
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update({"output_dir": self.output_dir})

        # 7. 配置 Top-K 检查点管理器
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # 8. 设备内存转移 (Device Transfer)
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)
        
        train_sampling_batch = None

        # 极速调试模式支持
        if cfg.training.debug:
            logger.warning("当前处于 DEBUG 模式，将大幅缩减训练步数与验证周期！")
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # ==========================================
        # 主训练循环 (Main Training Loop)
        # ==========================================
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):
                step_log = dict()
                train_losses = list()

                # --- 阶段 1: 模型训练 ---
                with tqdm.tqdm(train_dataloader, desc=f"训练 Epoch {self.epoch}", 
                               leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        # 前向传播与损失计算
                        raw_loss = self.model.compute_loss(batch)
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        loss.backward()

                        # 优化器步进与梯度清零 (支持梯度累加)
                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                        
                        # 同步更新 EMA 模型
                        if cfg.training.use_ema:
                            ema.step(self.model)

                        # 记录当前批次日志
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader) - 1))
                        if not is_last_batch:
                            # 最后一个 batch 的日志会留待与验证集结果合并后一起提交
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) and batch_idx >= (cfg.training.max_train_steps - 1):
                            break

                # 计算当前 Epoch 的平均训练损失
                step_log['train_loss'] = np.mean(train_losses)

                # --- 阶段 2: 验证与评估 ---
                # Use the EMA policy for rollout evaluation when enabled.
                policy = self.ema_model if cfg.training.use_ema else self.model
                policy.eval()

                # 2.1 Closed-loop simulator rollout evaluation
                if (self.epoch % cfg.training.rollout_every) == 0:
                    runner_log = env_runner.run(policy)
                    step_log.update(runner_log)

                # 2.2 离线验证集损失计算
                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"验证 Epoch {self.epoch}", 
                                       leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss = self.model.compute_loss(batch)
                                val_losses.append(loss)
                                if (cfg.training.max_val_steps is not None) and batch_idx >= (cfg.training.max_val_steps - 1):
                                    break
                                    
                        if len(val_losses) > 0:
                            step_log['val_loss'] = torch.stack(val_losses).mean().item()

                # 2.3 训练集采样重构误差分析
                if (self.epoch % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        result = policy.predict_action(batch['obs'])
                        mse = torch.nn.functional.mse_loss(result['action_pred'], batch['action'])
                        step_log['train_action_mse_error'] = mse.item()
                        
                        # 显式释放显存
                        del batch, result, mse
                
                # --- 阶段 3: 权重保存 (Checkpointing) ---
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    # 清洗监控指标的名称 (适配文件系统路径限制)
                    metric_dict = {key.replace('/', '_'): val for key, val in step_log.items()}
                    
                    monitor_key = cfg.checkpoint.topk.monitor_key
                    if monitor_key in metric_dict:
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                        if topk_ckpt_path is not None:
                            self.save_checkpoint(path=topk_ckpt_path)
                    else:
                        logger.debug(f"当前 Epoch 缺少 TopK 监控指标 '{monitor_key}'，跳过最佳权重筛选。")

                policy.train()

                # 提交当前 Epoch 的总日志
                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem
)
def main(cfg):
    workspace = TrainDiffusionTransformerHybridWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()