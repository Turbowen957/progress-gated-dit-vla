"""
@File: train.py
@Description: VLA 扩散策略模型的全局训练入口。
              基于 Hydra 组合配置，动态实例化 Workspace 并启动训练生命周期。
@Usage:
    python train.py --config-name=train_diffusion_transformer_hybrid_workspace
"""

import os
import sys

# 强制使用行缓冲模式刷新标准输出与错误流，防止日志在集群分布式训练时丢失或阻塞
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
import pathlib
from omegaconf import OmegaConf
from diffusion_policy.workspace.base_workspace import BaseWorkspace

# 注册 eval 解析器，允许在 YAML 配置文件中执行合法的 Python 表达式 (例如计算 horizon 步数)
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath('diffusion_policy', 'config'))
)
def main(cfg: OmegaConf):
    # 立即解析配置，确保所有的 ${now:} 时间戳解析器能在同一时间对齐
    OmegaConf.resolve(cfg)

    # 基于 Hydra 动态获取并实例化目标 Workspace 类
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)

    # 🚀 启动工作区的训练与验证主循环
    # (注: 断点续训逻辑已在 Workspace 内部被 cfg.training.resume 优雅接管，无需在此处侵入式指定路径)
    workspace.run()

if __name__ == "__main__":
    main()