"""
@File: libero_runner.py
@Description: LIBERO benchmark runner for closed-loop VLA evaluation.
              It loads the simulator, formats observations, injects task-language
              embeddings, executes the policy, and reports per-task success rates.
"""

import os
# 强制指定 EGL 后端，防止多进程渲染时 X11 崩溃
os.environ['MUJOCO_GL'] = 'egl'
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import collections
import logging
from typing import Dict, Any, Optional, List

import imageio
import wandb
import numpy as np
import torch
import tqdm

from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
import robosuite.utils.transform_utils as T

# 导入 LIBERO 相关依赖
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

logger = logging.getLogger(__name__)


class LiberoRunner(BaseImageRunner):
    """
    LIBERO 环境评估引擎。
    支持图像观测、语言指令调节 (Language-Conditioned) 以及端到端闭环测试。
    """
    def __init__(
        self,
        output_dir: str,
        task_suite_name: str = 'libero_10',
        eval_episodes: int = 20,
        max_steps: int = 600,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        fps: int = 10,
        render_obs_key: str = 'agentview_rgb',
        task_emb_path: Optional[str] = None,
        task_order_list: Optional[List[str]] = None,
        # Optional video logging
        log_video: bool = False,
        video_dir: str = "eval_videos",
        video_fps: int = 10,
        save_failures_only: bool = False,
        log_wandb_video: bool = False,
        max_videos_per_task: int = 3
    ):
        super().__init__(output_dir)
        self.task_suite_name = task_suite_name
        self.eval_episodes = eval_episodes
        self.max_steps = max_steps
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.fps = fps
        self.render_obs_key = render_obs_key

        logger.info(f"正在加载 LIBERO 基准测试集: {task_suite_name}...")
        self.benchmark_dict = benchmark.get_benchmark_dict()
        self.task_suite = self.benchmark_dict[task_suite_name]()
        logger.info(f"成功加载测试集: 包含 {self.task_suite.n_tasks} 个任务。")

        # VLA 语言特征加载与映射
        self.task_embs = None
        self.task_order = task_order_list or []
        self._task_emb_path = task_emb_path

        # Video logging configuration
        self.log_video = log_video
        self.video_dir = video_dir
        self.video_fps = video_fps
        self.save_failures_only = save_failures_only
        self.log_wandb_video = log_wandb_video
        self.max_videos_per_task = max_videos_per_task

    def _load_task_embeddings(self, device: torch.device):
        """延迟加载语言特征，确保张量分配在与策略网络相同的设备上"""
        if self._task_emb_path and os.path.exists(self._task_emb_path):
            self.task_embs = torch.load(self._task_emb_path, map_location=device)
            logger.info(f"✅ VLA 语言特征字典加载成功! 维度: {self.task_embs.shape}")
            if not self.task_order:
                logger.warning("未提供 task_order_list，语言指令映射可能会发生错位！")
        else:
            logger.warning("未提供有效的语言特征路径，语言条件注入机制将失效。")

    def _get_render_gpu_id(self, device: torch.device) -> int:
        """动态提取并解析用于渲染的物理 GPU ID"""
        if isinstance(device, torch.device) and device.type == 'cuda':
            return device.index if device.index is not None else 0
        elif isinstance(device, str) and device.startswith('cuda:'):
            return int(device.split(':')[1])
        return 0

    def run(self, policy) -> Dict[str, float]:
        """执行环境的闭环评估，并返回测试结果统计字典"""
        device = policy.device
        policy.eval()

        # 初始化语言特征与渲染设备
        if self.task_embs is None and self._task_emb_path:
            self._load_task_embeddings(device)
            
        render_gpu_id = self._get_render_gpu_id(device)
        all_success_rates = []
        log_data = dict()

        # 创建全局视频保存目录
        video_dir_path = os.path.join(self.output_dir, self.video_dir)
        if self.log_video:
            os.makedirs(video_dir_path, exist_ok=True)
        
        for i in range(self.task_suite.n_tasks):
            task = self.task_suite.get_task(i)
            task_name = task.name
            logger.info(f"正在评估任务 {i+1}/{self.task_suite.n_tasks}: {task_name}")

            init_states = self.task_suite.get_task_init_states(i)
            task_bddl_file = self.task_suite.get_task_bddl_file_path(i)
            
            env_args = {
                "bddl_file_name": task_bddl_file,
                "camera_widths": [128, 128],
                "camera_heights": [128, 128],
                "camera_names": ["agentview", "robot0_eye_in_hand"],
                "render_gpu_device_id": render_gpu_id
            }
            
            try:
                env = OffScreenRenderEnv(**env_args)
            except Exception as e:
                logger.error(f"环境创建失败，跳过该任务: {e}")
                continue

            env.seed(0)
            task_successes = 0
            saved_video_count = 0
            
            try:
                for ep in tqdm.tqdm(range(self.eval_episodes), desc=f"评估进度 {task_name}"):
                    env.reset()
                    init_state = init_states[ep % len(init_states)]
                    obs = env.set_init_state(init_state)

                    if obs is None:
                        if hasattr(env, 'env'):
                            obs = env.env._get_observations()
                        elif hasattr(env, 'unwrapped'):
                            obs = env.unwrapped._get_observations()
                        else:
                            raise RuntimeError("无法穿透 Wrapper 找到底层的 _get_observations 方法")

                    # Capture the initial frame when video logging is enabled.
                    video_frames = []
                    if self.log_video and 'agentview_image' in obs:
                        # 翻转画面防止倒置
                        video_frames.append(np.flipud(obs['agentview_image'].copy()))

                    obs_deque = collections.deque(maxlen=self.n_obs_steps)
                    formatted_obs = self._format_obs(obs)
                    for _ in range(self.n_obs_steps):
                        obs_deque.append(formatted_obs)

                    steps = 0
                    success = False
                    
                    while steps < self.max_steps:
                        policy_input = dict()
                        for key in formatted_obs.keys():
                            val = np.stack([x[key] for x in obs_deque])
                            policy_input[key] = torch.from_numpy(val[None, ...]).to(device)

                        # VLA 架构：动态指令注入
                        if self.task_embs is not None:
                            clean_task_name = task_name.replace('_demo', '') 
                            if clean_task_name in self.task_order:
                                true_idx = self.task_order.index(clean_task_name)
                            else:
                                logger.debug(f"任务名 {clean_task_name} 不在映射列表中，默认使用索引 0")
                                true_idx = 0
                                
                            emb = self.task_embs[true_idx]
                            emb_seq = emb.unsqueeze(0).expand(self.n_obs_steps, -1)
                            policy_input['task_emb'] = emb_seq.unsqueeze(0)

                        with torch.no_grad():
                            action_dict = policy.predict_action(policy_input)
                            action = action_dict['action'].cpu().numpy()[0]

                        execution_steps = min(self.n_action_steps, action.shape[0])

                        for j in range(execution_steps):
                            next_obs, reward, done, info = env.step(action[j])
                            steps += 1
                            
                            # Capture executed frames when video logging is enabled.
                            if self.log_video and next_obs is not None and 'agentview_image' in next_obs:
                                video_frames.append(np.flipud(next_obs['agentview_image'].copy()))
                                
                            formatted_obs = self._format_obs(next_obs)
                            obs_deque.append(formatted_obs)

                            if done: 
                                success = True
                                break
                                
                        if done: 
                            break

                    if success:
                        task_successes += 1
                    
                    # Save the episode video subject to the configured limits.
                    if self.log_video and len(video_frames) > 0:
                        # Enforce the per-task video limit.
                        if saved_video_count < self.max_videos_per_task:
                            # Optionally keep only failed episodes.
                            if not self.save_failures_only or (not success):
                                status_str = "SUCCESS" if success else "FAIL"
                                video_name = f"{task_name}_ep{ep}_{status_str}.mp4"
                                video_path = os.path.join(video_dir_path, video_name)
                                
                                # 写入本地磁盘
                                imageio.mimsave(video_path, video_frames, fps=self.video_fps)
                                saved_video_count += 1
                                
                                # 同步到 WandB 面板
                                if self.log_wandb_video and wandb.run is not None:
                                    wandb.log({f"video/{task_name}": wandb.Video(video_path, fps=self.video_fps, format="mp4")})

            finally:
                # 无论是否发生异常，确保 EGL 上下文被正确释放
                env.close()
                if hasattr(env, 'sim'):
                    del env.sim
            
            success_rate = task_successes / self.eval_episodes
            all_success_rates.append(success_rate)
            log_data[f"eval/success_rate_{task_name}"] = success_rate
            logger.info(f"任务 {task_name} 评估完毕 | 成功率: {success_rate:.2f}")

        avg_success = np.mean(all_success_rates) if all_success_rates else 0.0
        log_data["eval/mean_success_rate"] = avg_success
        log_data['test_mean_score'] = avg_success
        
        return log_data

    def _format_obs(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        提取并格式化环境返回的原始观测字典，
        包含图像通道重排、像素值归一化以及末端位姿转换。
        """
        # 处理全局相机
        agentview = obs['agentview_image']
        agentview = np.moveaxis(agentview, -1, 0).astype(np.float32) / 255.0

        # 处理腕部相机 (Eye-in-hand)
        eye_in_hand = obs['robot0_eye_in_hand_image']
        eye_in_hand = np.moveaxis(eye_in_hand, -1, 0).astype(np.float32) / 255.0

        # 处理本体感知 (Proprioception)
        ee_ori_quat = obs['robot0_eef_quat'].astype(np.float32)
        if ee_ori_quat.shape[-1] == 4:
            ee_ori = T.quat2axisangle(ee_ori_quat).astype(np.float32)
        else:
            ee_ori = ee_ori_quat

        ee_pos = obs['robot0_eef_pos'].astype(np.float32)
        joint_states = obs['robot0_joint_pos'].astype(np.float32)

        data = {
            'agentview_rgb': agentview,
            'eye_in_hand_rgb': eye_in_hand,
            'ee_pos': ee_pos,
            'ee_ori': ee_ori, 
            'gripper_states': obs['robot0_gripper_qpos'].astype(np.float32),
            'joint_states': joint_states
        }
        
        return data