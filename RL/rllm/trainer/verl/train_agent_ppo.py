# Copyright under Agentica Project.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

import os
import socket

import hydra
import ray
from omegaconf import OmegaConf

from rllm.trainer.env_agent_mappings import AGENT_CLASS_MAPPING, ENV_CLASS_MAPPING, WORKFLOW_CLASS_MAPPING
from rllm.trainer.verl.agent_ppo_trainer import AgentPPOTrainer

# Local application imports
from rllm.trainer.verl.agent_workflow_trainer import AgentWorkflowPPOTrainer
from rllm.trainer.verl.ray_runtime_env import get_ppo_ray_runtime_env
from verl.trainer.ppo.reward import load_reward_manager
from verl.utils.device import is_cuda_available


# ============================================================================
# 阅读本文件前，先建立 4 个最基础的概念：
#
# 1. Ray 是什么？
#    Ray 是一个分布式计算框架（Anyscale/Ray 项目，不是强化学习框架）。
#    普通 Python 代码在一个进程里顺序执行；Ray 允许你把一个类/函数标记成
#    “远程对象/远程任务”，交给 Ray 集群里的进程（甚至其他机器）执行。
#    - TaskRunner.remote()：在 Ray 里创建一个 TaskRunner 实例（Ray 叫它 Actor）。
#    - runner.run.remote(...)：把 run() 方法提交给这个远程 Actor 执行，返回 ObjectRef。
#    - ray.get(ref)：等待远程方法执行结束，并拿到返回值/抛出异常。
#    这样主脚本不用自己管理多机多卡进程，只需要把训练任务提交给 Ray。
#
#    【本地多卡也可以用 Ray，不需要云端算力】
#    - ray.init() 不带地址时，默认就是在当前机器启动一个本地 Ray 集群；
#      有 10 张本地 GPU，Ray 就能在本机调度 10 张 GPU。
#    - 如果想让“1 张卡跑 1 个独立任务、并行 10 个任务”，可以用
#      @ray.remote(num_gpus=1) 定义任务/Worker，创建 10 个远程任务，
#      Ray 会把它们分别放到 10 张 GPU 上（前提是每个任务只申请 1 张 GPU）。
#    - 对 Agent-STAR 来说：一个 TaskRunner.remote() 对应“一次训练任务”，
#      不是 10 个任务；它训练时申请多少 GPU 由 config 里的
#      trainer.n_gpus_per_node / trainer.nnodes（最终变成 resource_pool_spec）决定。
#    - 默认配置是“本地 Ray 集群 + 单个 TaskRunner.run”：ray.init() 不传 address，
#      脚本设置 nnodes=1、n_gpus_per_node=8；一次训练任务内部用 8 个 GPU worker
#      协作训练，不是创建多个 TaskRunner 并行跑多个训练任务。
#      想并行跑 10 个单卡训练任务，需要创建 10 个 TaskRunner Actor（或 10 个
#      AgentTrainer/进程），并且每个 config 只申请 1 张 GPU。
#      在同一个 TaskRunner Actor 上连续调用 10 次 run.remote(...) 默认是串行的，
#      不是 10 个并行任务（Ray Actor 的方法默认按顺序执行）。
#
#    【run() 的参数是项目定义的，不是 Ray 规定的】
#    - TaskRunner.run(self, config, workflow_class, ..., env_args) 这个函数签名
#      是 Agent-STAR/rllm 自己定义的；Ray 只负责把参数传到远程 Actor 并执行。
#    - Ray 的通用写法是：@ray.remote 装饰类/函数 -> .remote(...) 提交调用 ->
#      ray.get(...) 等待结果。TaskRunner 这个类本身是项目自定义的
#      （改编自上游 verl 的 main_ppo.TaskRunner），不是 Ray 内置类。
#    - 路径 RL/rllm/trainer/verl/ 是 rllm 自己的“verl 后端集成层”，
#      不是上游开源 verl 包；上游 verl 在 RL/verl/verl/（submodule），
#      代码里通过 from verl... 导入。
#
# 2. FSDP / FSDP2 是什么？
#    FSDP = Fully Sharded Data Parallel（完全分片数据并行），是 PyTorch 的
#    大模型分布式训练方案。单张 GPU 放不下整个模型时，它把模型参数、梯度、
#    优化器状态切分到多张 GPU 上，需要计算时再按需拼起来。
#    FSDP2 是 PyTorch 新一代 FSDP 实现（按参数分片，接口更简洁）。
#    在这里，strategy 只是在选择“模型用哪套并行后端”，不会改变上层训练逻辑。
#
# 3. Role / Worker / ResourcePool 是什么？
#    verl 把一个训练任务拆成不同角色（Role）：
#    - ActorRollout：策略模型（Actor）负责训练，同时负责采样 rollout；
#    - Critic：价值模型；GRPO 不需要 Critic，但配置/代码里仍保留这个角色；
#    - RefPolicy：参考模型，用于 KL 约束；不用 KL 时可以不创建；
#    - RewardModel：奖励模型；Travel 任务通常用环境里的 reward_fn，不建这个角色。
#    围绕这三个概念：
#    - role_worker_mapping：每个“角色”用哪个 Worker 类来实现；
#    - resource_pool_spec：Ray 集群里“有哪些资源池、每个节点有多少 GPU”；
#    - mapping：每个“角色”去哪个资源池申请 GPU。
#
# 4. use_workflow 是什么？
#    False：直接传 agent_class + env_class，走 AgentPPOTrainer.fit_agent()（Travel 默认）。
#    True ：用 workflow_class 把 agent/env 的交互封装成 workflow，
#           走 AgentWorkflowPPOTrainer。
# ============================================================================


@hydra.main(config_path="../config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    # Hydra 负责把 yaml 默认配置和命令行里的 key=value 覆盖合并成 config 对象。
    run_ppo_agent(config)


def run_ppo_agent(config):
    # 如果当前进程还没有连接 Ray，就先初始化 Ray 运行时。
    # runtime_env 里可以放环境变量、工作目录、依赖等，get_ppo_ray_runtime_env()
    # 是项目封装好的运行时环境；config.ray_init 里的是 ray.init 的参数。
    if not ray.is_initialized():
        # Check if Ray is not initialized
        # 读取 config.ray_init 中非 None 的配置项，传给 ray.init()。
        if config is not None and hasattr(config, "ray_init"):
            ray_init_settings = {k: v for k, v in config.ray_init.items() if v is not None}
        else:
            ray_init_settings = {}
        ray.init(runtime_env=get_ppo_ray_runtime_env(), **ray_init_settings)

    # 在 Ray 里创建 TaskRunner 远程实例，并调用它的 run() 方法。
    # 注意：runner 不是当前 Python 进程里的普通对象，而是 Ray 集群里的 Actor 句柄；
    # runner.run.remote(config) 也不是立刻执行完，而是提交一个远程任务，返回 ObjectRef。
    # 下面的 ray.get(...) 才会阻塞等待远程训练结束。
    if is_cuda_available and config.trainer.get("profile_steps") is not None and len(config.trainer.get("profile_steps", [])) > 0:
        # 只有开启 CUDA profiler 时才额外注入 nsight 的 runtime_env。
        nsight_options = OmegaConf.to_container(config.trainer.controller_nsight_options)
        runner = TaskRunner.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))

    # [Optional] get the path of the timeline trace file from the configuration, default to None
    # This file is used for performance analysis
    timeline_json_file = config.ray_init.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


# @ray.remote 把普通 Python 类声明为 Ray 的远程 Actor 类。
# num_cpus=1 表示“调度这个 Actor 自身时占 1 个 CPU 名额”，
# 不是训练用的 GPU 数；训练 GPU 由后面的 resource_pool_spec 管理。
# 注释里提醒不要把主任务调度到 Ray head 节点上（head 节点通常只做调度）。
#
# 注意：TaskRunner 这个类是 Agent-STAR/rllm 自定义的（改编自上游 verl 的
# verl/trainer/main_ppo.py 里的 TaskRunner），不是 Ray 框架自带的类。
# Ray 提供的通用机制只有：@ray.remote、Actor.remote()、method.remote()、ray.get()。
# 至于 run() 接收哪些参数、参数叫 config/agent_class 还是别的名字，完全由
# 这个项目自己定义；Ray 不关心参数语义，只负责把它们传给远程方法。
@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    """Ray remote class for executing distributed PPO training tasks.

    【这是一个“训练任务启动器/装配器”，不是训练算法本身。】

    它的工作流程可以理解成：
    1. 在 Ray 集群里解析 config、加载 tokenizer；
    2. 根据配置选择 worker 类和训练器类（AgentPPOTrainer / AgentWorkflowPPOTrainer）；
    3. 创建 role_worker_mapping、resource_pool_spec、mapping 等分布式资源描述；
    4. 创建 trainer，调用 trainer.init_workers() 真正拉起 GPU worker；
    5. 调用 trainer.fit_agent() 进入训练循环；
    6. 用 finally 保证结束时 shutdown。

    真正的“for epoch / for batch / rollout / advantage / update_actor”循环在
    AgentPPOTrainer.fit_agent() 里，不在这里。

    关于“并行 10 个任务”：
    - 一个 TaskRunner Actor = 一个训练任务；
    - TaskRunner 自身只占 num_cpus=1，真正用多少 GPU 看 config 里
      trainer.n_gpus_per_node * trainer.nnodes；
    - 要在本地 10 张卡上并行 10 个单卡任务，需要创建 10 个 TaskRunner Actor
      （每个 config 设置 n_gpus_per_node=1, nnodes=1），或者用 Ray 的
      @ray.remote(num_gpus=1) 自定义远程任务函数；
    - 不要对同一个 TaskRunner Actor 连续调用 10 次 run.remote 期望并行，
      Ray Actor 默认串行处理方法调用。
    """

    def run(self, config, workflow_class=None, workflow_args=None, agent_class=None, env_class=None, agent_args=None, env_args=None):
        """Execute the main PPO training workflow.

        【这个函数签名和参数都是项目自己定义的，不是 Ray 规定的】
        Ray 只提供“远程调用”语法：
            runner = TaskRunner.remote()          # 创建远程 Actor
            ref = runner.run.remote(config=...)    # 提交远程方法，返回 ObjectRef
            ray.get(ref)                          # 阻塞等待结果
        至于 run() 需要哪些参数，完全由本文件第 120 行左右这个 def run(...) 决定。
        AgentTrainer._train_with_verl() 负责把 RL 相关对象打包传进来。

        【参数说明：这些参数都是 AgentTrainer._train_with_verl() 通过
        runner.run.remote(...) 传进来的，不一定全都有值。】

        Args:
            config: Hydra/OmegaConf 配置对象，包含训练、模型、资源、算法等所有配置。
            workflow_class: 可选。use_workflow=True 时使用的 workflow 类；
                            不传则按 config.rllm.workflow.name 查映射表。
            workflow_args: 可选。传给 workflow_class 的构造参数。
            agent_class: 可选。use_workflow=False 时使用的 Agent 类；
                         Travel 入口会显式传 TravelAgentFormat。
            env_class: 可选。use_workflow=False 时使用的 Environment 类；
                       Travel 入口会显式传 TravelToolEnvironment。
            agent_args: 可选。构造 agent 的参数（tools、parser_name、system_prompt 等）。
            env_args: 可选。构造 env 的参数（tools、reward_fn、max_steps 等）。
        """
        # ------------------------------------------------------------
        # 第 1 步：在 TaskRunner 这个 Ray Actor 进程里解析配置
        # 这里的 print 会打印出 TaskRunner 实际运行在哪个机器、哪个 PID。
        # 如果它和主进程的 hostname/PID 不一样，说明它确实在 Ray 的远程进程里。
        # ------------------------------------------------------------
        # Print the initial configuration. `resolve=True` will evaluate symbolic values.
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")

        # config 里可能有 ${mul:...} 这类“符号表达式”，例如
        # data.gen_batch_size = ${mul:${data.train_batch_size},${rllm.rejection_sample.multiplier}}
        # 这里先注册 mul 解析器，再调用 OmegaConf.resolve() 把所有 ${...} 展开成真实数值。
        OmegaConf.register_new_resolver("mul", lambda x, y: int(x) * int(y))
        OmegaConf.resolve(config)
        pprint(OmegaConf.to_container(config))

        # ------------------------------------------------------------
        # 第 2 步：准备模型路径和 tokenizer
        # actor_rollout_ref.model.path 可能是本地路径，也可能是 HDFS 等远程存储；
        # copy_to_local() 会把模型/权重准备到当前机器可读的本地路径。
        # use_shm=True 时会尝试用共享内存加速加载（可选）。
        # ------------------------------------------------------------
        # Download the checkpoint from HDFS to the local machine.
        # `use_shm` determines whether to use shared memory, which could lead to faster model loading if turned on
        local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))

        # Instantiate the tokenizer and processor.
        # tokenizer 负责把文本/消息编码成 token id，以及把 token id 解码回文本；
        # 后面 AgentPPOTrainer 和 AsyncAgentExecutionEngine 都需要它。
        from verl.utils import hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        # Used for multimodal LLM, could be None
        # processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        # ------------------------------------------------------------
        # 第 3 步：根据模型并行策略选择 Worker 类
        #
        # Worker 是什么？
        #   在 verl 里，一个 Worker 就是运行在 GPU 上的远程进程/对象，
        #   它持有模型（或模型分片），对外暴露 update_actor / compute_log_prob /
        #   generate_sequences 等远程方法。trainer 调这些方法时，Ray 会把调用
        #   分发到各个 GPU worker 上。
        #
        # 这一步只做“选类”（决定用哪套 Worker 实现），
        # 真正创建 Worker 实例是在后面的 trainer.init_workers() 里。
        # ------------------------------------------------------------
        # Define worker classes based on the actor strategy.
        if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
            # FSDP / FSDP2 后端：使用 PyTorch FSDP 做模型分片。
            # actor 和 critic 必须用同一类并行策略（这里要求都是 fsdp/fsdp2）。
            assert config.critic.strategy in {"fsdp", "fsdp2"}

            # RayWorkerGroup：把一组 Ray Worker 组织成一个“远程调用组”。
            # 后面 trainer 调 actor_rollout_wg.update_actor(batch) 时，
            # RayWorkerGroup 会负责把调用分发给组里的所有 GPU worker。
            from verl.single_controller.ray import RayWorkerGroup

            # ActorRolloutRefWorker：同步版 Actor/Rollout/Ref 工人；
            # AsyncActorRolloutRefWorker：异步 rollout 版本，rollout 可以和训练重叠。
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker

            # use_legacy_worker_impl 只是兼容旧版/新版 CriticWorker 实现：
            # auto/enable -> 从 fsdp_workers 导入旧版；
            # disable     -> 从 workers.roles 导入新版。
            use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
            if use_legacy_worker_impl in ["auto", "enable"]:
                # import warnings
                # warnings.warn(f"Legacy worker impl is going to be deprecated, will be removed in the future. \
                #   Please set trainer.use_legacy_worker_impl = false to switch to the new worker implementation.")
                from verl.workers.fsdp_workers import CriticWorker
            elif use_legacy_worker_impl == "disable":
                from verl.workers.roles import CriticWorker

                print("Using new worker implementation")
            else:
                raise ValueError(f"Invalid use_legacy_worker_impl: {use_legacy_worker_impl}")

            # 默认配置 rollout.mode="async"，所以会选 AsyncActorRolloutRefWorker；
            # 如果 mode 不是 async，就用同步版 ActorRolloutRefWorker。
            actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            # Megatron 后端：使用 NVIDIA Megatron-LM 的并行策略。
            # 这条分支不在 Travel 默认路径里，但保留兼容。
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            # NVMegatronRayWorkerGroup 是 Megatron 版本的 Ray worker 组。
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup

        else:
            # 目前只支持 fsdp/fsdp2 和 megatron；其他 strategy 直接报错。
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        # ------------------------------------------------------------
        # 第 4 步：描述“角色、Worker、资源”的关系
        #
        # 这里要分清三个字典/表：
        #   role_worker_mapping：角色 -> 用哪个 Worker 类（用哪套代码/模型实现）
        #   resource_pool_spec ：资源池 -> 每个节点有多少 GPU
        #   mapping            ：角色 -> 去哪个资源池申请 GPU
        #
        # 注意：这里只是“写配置/登记”，还没有真正分配 GPU；
        # 真正创建 worker 并占用 GPU 是在 trainer.init_workers() 里。
        # ------------------------------------------------------------

        # Map roles to their corresponding remote worker classes.
        # Role 是 verl 定义的逻辑角色枚举；ray.remote(类) 把 Worker 类包装成
        # Ray 的远程类（ActorClass）。这样后面才能用 Ray 在远程 GPU 上创建它。
        # WorkerRemote = ray.remote(MyWorker)   # 先得到ActorClass
        # actor = WorkerRemote.remote()         # 再得到远程实例
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls),
            Role.Critic: ray.remote(CriticWorker),
        }

        # Define the resource pool specification.
        # Map roles to the resource pool.
        # 资源池名字叫 global_pool；value 是一个 list：
        # [每节点 GPU 数] * 节点数。例如单机 8 卡 -> [8]；
        # 两机每机 8 卡 -> [8, 8]。Ray/verl 会据此创建 placement group，
        # 把 GPU 作为资源分配给 worker。
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        # 把逻辑角色映射到资源池：
        # ActorRollout 和 Critic 都去 global_pool 申请 GPU。
        # 注意：即使 GRPO 不训练 Critic，role_worker_mapping 里仍有 Critic 的定义；
        # 真正是否创建/更新 Critic 由 Trainer 里的 use_critic 控制。
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        # Add a reference policy worker if KL loss or KL reward is used.
        # RefPolicy 是参考模型（Reference Policy）：
        # - 如果 actor loss 里要加 KL loss（use_kl_loss=True），
        #   或者 reward 里要加 KL penalty（use_kl_in_reward=True），才需要它。
        # Travel 默认两者都是 False，所以不会创建 RefPolicy，
        # 后面 AgentPPOTrainer.use_reference_policy 也会是 False。
        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        # Load the reward manager for training and validation.
        # 这里的 reward_fn / val_reward_fn 是 verl 的 reward manager 接口。
        # 注意不要和 TravelToolEnvironment 里的 reward_fn 混淆：
        # - 环境里的 reward_fn 负责给 Travel 轨迹打 MACRO/SUM 等终局分数；
        # - 这里的 reward manager 是 verl 框架的通用接口，
        #   AgentPPOTrainer 只有在 batch 里没有 token_level_scores 时才用它兜底。
        reward_fn = load_reward_manager(config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {}))
        val_reward_fn = load_reward_manager(config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {}))

        # ResourcePoolManager 把“资源池规格 + 角色到资源池的映射”封装起来，
        # 后面 init_workers() 会用它来真正申请 GPU、创建 worker。
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        # ------------------------------------------------------------
        # 第 5 步：选择训练器：Workflow 路径还是 Agent/Env 路径
        #
        # use_workflow 来自配置 config.rllm.workflow.use_workflow，默认 False。
        #
        # 两种路径的区别：
        #   1) use_workflow=False（Travel 默认）：
        #      直接把 agent_class + env_class 交给 AgentPPOTrainer。
        #      AgentPPOTrainer.fit_agent() 负责 agent 和 env 的交互、
        #      rollout、reward、GRPO advantage、actor 更新。
        #   2) use_workflow=True：
        #      用一个 workflow_class 把 agent/env 的交互流程封装起来，
        #      交给 AgentWorkflowPPOTrainer；常用于需要更复杂流程编排的场景。
        # ------------------------------------------------------------
        # Safely check if workflow is enabled
        use_workflow = (
            hasattr(config, "rllm") 
            and hasattr(config.rllm, "workflow") 
            and config.rllm.workflow.get("use_workflow", False)
        )
        if use_workflow:
            # Workflow 路径：如果上游没有显式传 workflow_class，
            # 就按配置里的 workflow.name 去 WORKFLOW_CLASS_MAPPING 查表。
            if workflow_class is None:
                workflow_class = WORKFLOW_CLASS_MAPPING[config.rllm.workflow.name]

            # workflow_args 是传给 workflow 构造函数的参数；
            # config.rllm.workflow.workflow_args 里的非 None 配置会合并进来。
            workflow_args = workflow_args or {}
            if config.rllm.workflow.get("workflow_args") is not None:
                for key, value in config.rllm.workflow.get("workflow_args").items():
                    if value is not None:
                        if key in workflow_args and isinstance(workflow_args[key], dict):
                            workflow_args[key].update(value)
                        else:
                            workflow_args[key] = value

            # 创建 Workflow 版 PPO Trainer；它会在 fit_agent() 里走 workflow 编排。
            trainer = AgentWorkflowPPOTrainer(
                config=config,
                tokenizer=tokenizer,
                role_worker_mapping=role_worker_mapping,
                resource_pool_manager=resource_pool_manager,
                ray_worker_group_cls=ray_worker_group_cls,
                reward_fn=reward_fn,
                val_reward_fn=val_reward_fn,
                workflow_class=workflow_class,
                workflow_args=workflow_args,
            )

        else:
            # Agent/Env 路径（Travel 默认）：
            # 1) 如果上游没有显式传 agent_class/env_class，则按配置里的 name
            #    到 AGENT_CLASS_MAPPING / ENV_CLASS_MAPPING 查表。
            #    train_travel_agent_format.py 已经显式传了 TravelAgentFormat 和
            #    TravelToolEnvironment，所以这里不会覆盖。
            # 2) 把 config 里的 agent_args/env_args 合并到上游传入的参数字典。
            # Safely access rllm config
            if hasattr(config, "rllm"):
                if env_class is None and hasattr(config.rllm, "env") and hasattr(config.rllm.env, "name"):
                    env_class = ENV_CLASS_MAPPING[config.rllm.env.name]
                if agent_class is None and hasattr(config.rllm, "agent") and hasattr(config.rllm.agent, "name"):
                    agent_class = AGENT_CLASS_MAPPING[config.rllm.agent.name]

                env_args = env_args or {}
                agent_args = agent_args or {}
                if hasattr(config.rllm, "env") and config.rllm.env.get("env_args") is not None:
                    env_args.update(config.rllm.env.get("env_args"))
                if hasattr(config.rllm, "agent") and config.rllm.agent.get("agent_args") is not None:
                    agent_args.update(config.rllm.agent.get("agent_args"))
            else:
                # Fallback if rllm config is not available
                env_args = env_args or {}
                agent_args = agent_args or {}

            # 创建 Agent 版 PPO Trainer（继承自 verl 的 RayPPOTrainer）。
            # 此时只是 Python 对象构造，还没有启动 GPU worker。
            # 它负责真正训练：取 batch、rollout、算 reward、GRPO advantage、
            # 调 actor_rollout_wg.update_actor() 更新参数。
            trainer = AgentPPOTrainer(
                config=config,
                tokenizer=tokenizer,
                role_worker_mapping=role_worker_mapping,
                resource_pool_manager=resource_pool_manager,
                ray_worker_group_cls=ray_worker_group_cls,
                reward_fn=reward_fn,
                val_reward_fn=val_reward_fn,
                env_class=env_class,
                agent_class=agent_class,
                env_args=env_args,
                agent_args=agent_args,
            )

        # ------------------------------------------------------------
        # 第 6 步：真正启动 worker，并进入训练循环
        #
        # init_workers() 内部会：
        #   - 根据 role_worker_mapping 和 resource_pool_manager 向 Ray 申请 GPU；
        #   - 在 GPU 上创建 ActorRollout / Critic 等 worker 进程；
        #   - 建立 RayWorkerGroup（后续 trainer 通过 wg.update_actor 等远程调用）；
        #   - 对 AgentPPOTrainer 还会创建 AsyncAgentExecutionEngine 负责 rollout。
        # ------------------------------------------------------------
        trainer.init_workers()

        try:
            # 真正的训练循环在这里：
            #   for epoch -> for batch -> rollout -> reward -> advantage -> update_actor
            trainer.fit_agent()
        finally:
            # 不管训练成功还是抛异常，都释放 Ray worker/GPU 资源，避免集群泄漏。
            trainer.shutdown()


if __name__ == "__main__":
    main()
