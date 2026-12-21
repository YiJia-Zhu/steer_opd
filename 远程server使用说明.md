# GPU-使用手册

# cross family OPD 论文实验计划

可以用的服务器以及本项目文件位置

Pro5000 ssh HK188 ~/data/running/baselines_v2

A800 ssh HK186 ~/data/running/baselines_v2

本机H200 -- /data/8T/xgr/zyj/steer_opd

使用规则：

1.核心代码都在本机先改，每次传有任务分发记得本机上传两个github，4个远端同步pull。如果要做远端不同环境特殊的适配请单独写脚本，方便可以正常pull，免得解决矛盾。

2.tsinghua3090机器最多4卡，tsinghua4090机器最多2卡，不够的卡有多少空闲就用多少，注意保证显卡利用率尽量不要空闲等待。 HK188 186两台总共最多2卡，同时存在2卡以上空闲优先使用HK188，这两台使用得参考下面**HK GPU-使用手册** 提交作业的方式。 本机H200和tsinghua逻辑一样有空闲就使用，同时尽量提高显存利用率的，尽量不要空闲等待。不要kill任何非本项目的进程，同时定期检查是否正常运行，因为可能被别人kill进程。 （也就是说，空闲卡都足够的情况 2*4090  4\*3090 2\*[Pro5000或A800] 1\*H200 共9卡上限）

3.尽量HK之间传输，tsinghua之间传输，内网速度快，同时tsinghua与HK之间传输速度也比较快。例如传开源模型，数据集。本机传输速度最慢，不得以才从本机传输（本机传输较慢），例如 训练的ckpt。

4.远端硬盘情况可能也比较紧缺，一些ckpt中间step可以删掉，如果拉回本机备份的重要ckpt，远端不会再跑了的ckpt远端也可以删掉。输出或者新增文件不要超出上面说的目录位置。

5.做好多端管理任务分配的规划，分任务可能考虑机器显存等因素，例如，tsinghua可能适合推理，HK以及本机可能训练和推理都可以，任务分配同时兼顾考虑显存以及空闲情况以及目前我们实验进展等。每次跑完一个任务完整输出目录记得拉取回本机，同时记录到本机docs/实验数据.md中每次跑完一个任务记得拉取回本，不必要的较大输出可以不用拉回，例如不重要的ckpt，没用的也可以删掉（仅限本项目输出）。规划不一定严格按照下面计划顺序大体按照就行，优先保证显卡利用率，例如得等训练完再评测，这时候可用先跑其它训练评测或者huginn筛选题目。

## 1.说明

一般使用2卡使用时间设置为24h，除非要求可以使用4卡或者更多

首先优先使用zhenning@1.15.156.186，如果这个机器没有足够空闲卡，再去zhenning@129.211.14.188

两台服务器已经设置免密登陆，私钥在../id_rsa

特别注意：每次要提交远程gpu任务，都要将本地仓库双端更新，push到两个仓库（一个有文档full 仓库，一个runner仓库），然后两台服务器的远端都要pull，远端尽量注意隐私（少一些文档就行）

因此这里我已经pull了

/home/zhenning/data/running/baselines_v1 对应Exploration-Preserving-Loop-runner

/home/zhenning/data/running/baselines_v2 对应steer-opd-runner

远端已有大部分需要的模型在/home/zhenning/data/huggingface_models目录下

## 2. 机器登录

以下命令以用户名 `zhenning` 为例，使用时请替换为自己的账号。

| 服务器              | 地址                            | 个人目录 / 共享目录                      | 单卡提交命令                         |
| ------------------- | ------------------------------- | ---------------------------------------- | ------------------------------------ |
| Diagens-A800-1      | 公网：`1.15.156.186`          |                                          |                                      |
| 内网：`10.8.0.17` | `ssh zhenning@1.15.156.186`   | `~/data` / —                          | `sbatch --gres=gpu:pilot:1 run.sh` |
| Diagens-PRO5000-1   | 公网：`129.211.14.188`        |                                          |                                      |
| 内网：`10.1.0.15` | `ssh zhenning@129.211.14.188` | `~/data` / `/local_nvme/data/shared` | `sbatch --gres=gpu:pilot:1 run.sh` |

- **数据存储**：请将代码、数据集、日志及 Checkpoint 存放在 `/home/zhenning/data/running/` 下。

## 3. 提交 GPU 任务

### 3.1 查看 GPU 使用情况

| 查询内容                            | 查询方式                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------- |
| 各机器 GPU 利用率、空闲及可抢占卡数 | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **GPU 节点** |
| 各机器排队作业、用卡数及已运行时长  | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **作业队列** |
| 当前机器上自己的作业状态            | 终端执行 `squeue -u "$USER"`                                                   |

### 3.2 准备运行脚本

在 `~/data` 下创建项目目录与日志目录，并编写提交脚本 `run.sh`：

```bash
mkdir -p ~/data/my-project/logs
cd ~/data/my-project

cat > run.sh <<'SH'
#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
# 如需激活虚拟环境，在此处添加激活命令（或直接使用环境内 Python 的绝对路径）
python -u train.py
SH
```

### 3.3 申请资源并提交

在项目目录下根据目标机器执行对应命令。以下示例均申请 1 张 GPU（多卡请将 `:1` 改为 `:2`、`:3` 或 `:4`），日志输出至 `logs/<JobID>.out`：

```bash
# Diagens-A800-1、Diagens-PRO5000-1、E-A800-1
sbatch --gres=gpu:pilot:1 -o 'logs/%j.out' run.sh
```

### 3.4 查看状态与取消作业

以下命令将 `123` 替换为实际 Job ID：

| 操作                         | 命令                                                   |
| ---------------------------- | ------------------------------------------------------ |
| 查看本人正在排队或运行的作业 | `squeue -u "$USER"`                                  |
| 查看作业详情及排队原因       | `scontrol show job 123`                              |
| 实时查看作业输出日志         | `tail -f logs/123.out`                               |
| 查看已结束作业的状态与耗时   | `sacct -j 123 --format=JobID,State,ExitCode,Elapsed` |
| 取消/终止作业                | `scancel 123`                                        |

## 4. Slurm 调度规则

### 4.1 GPU 额度、排队与抢占机制

- **保障额度**：按账号分配，5 台服务器合并计算（可在 [ModalityDance](https://modalitydance.cloud/gpu-dashboard/)「用户额度」查看）。单次作业最多申请 4 张 GPU。若剩余保障额度不足以覆盖新提交作业的用卡数（如仅剩 1 张额度，但提交了 2 卡作业），该作业整体按“超额作业”处理。
- **超额与抢占**：保障额度用满后，仍可在有空闲资源的机器上提交超额作业。当其他用户的**额度内作业**需要该机器资源且空闲卡不足时，系统会自动终止（抢占）整份超额作业以释放资源。
- **排队与调度**：各服务器独立排队。作业启动需同时满足 GPU、CPU 与内存需求，不严格按提交先后顺序（FIFO）启动。
- **中断恢复**：被抢占的作业**不会**自动重新排队。长周期任务请定期保存 Checkpoint，被抢占后手动恢复并重新提交。

### 4.2 运行时限、CPU 与内存配比

默认作业运行时间上限为 **7 天**（可通过 `--time=02:00:00` 按需缩短）。未显式指定 CPU 和内存时，系统按所申请的 GPU 数成比例分配，单卡默认配比如下：

| 服务器            | 默认 CPU / 单卡 | 默认内存 / 单卡 |
| ----------------- | --------------- | --------------- |
| Diagens-A800-1    | 15 核           | 192 GiB         |
| Diagens-PRO5000-1 | 32 核           | 160 GiB         |

可通过 `--cpus-per-task` 和 `--mem` 自定义资源申请量（例如 `--cpus-per-task=4 --mem=16G`，其中 `--mem` 为该作业的系统总内存）。

## 5. 常见问题排

# HK GPU-使用手册

## 1.说明

一般使用2卡使用时间设置为24h，除非要求可以使用4卡或者更多

首先优先使用zhenning@1.15.156.186，如果这个机器没有足够空闲卡需要给我汇报

已经设置免密登陆，私钥在../id_rsa

每次要提交远程gpu任务，都要将本地仓库双端更新，push到两个仓库（一个有文档full 仓库，一个runner仓库），然后远端pull，远端尽量注意隐私（少一些文档就行）

因此这里我已经拉去了一点

/home/zhenning/data/running/baselines_v1 对应Exploration-Preserving-Loop-runner

/home/zhenning/data/running/baselines_v2 对应steer-opd-runner

远端已有大部分需要的模型在/home/zhenning/data/huggingface_models目录下

## 2. 机器登录

以下命令以用户名 `zhenning` 为例，使用时请替换为自己的账号。

| 服务器              | 地址                            | 个人目录 / 共享目录                      | 单卡提交命令                         |
| ------------------- | ------------------------------- | ---------------------------------------- | ------------------------------------ |
| Diagens-A800-1      | 公网：`1.15.156.186`          |                                          |                                      |
| 内网：`10.8.0.17` | `ssh zhenning@1.15.156.186`   | `~/data` / —                          | `sbatch --gres=gpu:pilot:1 run.sh` |
| Diagens-PRO5000-1   | 公网：`129.211.14.188`        |                                          |                                      |
| 内网：`10.1.0.15` | `ssh zhenning@129.211.14.188` | `~/data` / `/local_nvme/data/shared` | `sbatch --gres=gpu:pilot:1 run.sh` |

- **数据存储**：请将代码、数据集、日志及 Checkpoint 存放在 `/home/zhenning/data/running/` 下。

## 3. 提交 GPU 任务

### 3.1 查看 GPU 使用情况

| 查询内容                            | 查询方式                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------- |
| 各机器 GPU 利用率、空闲及可抢占卡数 | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **GPU 节点** |
| 各机器排队作业、用卡数及已运行时长  | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **作业队列** |
| 当前机器上自己的作业状态            | 终端执行 `squeue -u "$USER"`                                                   |

### 3.2 准备运行脚本

在 `~/data` 下创建项目目录与日志目录，并编写提交脚本 `run.sh`：

```bash
mkdir -p ~/data/my-project/logs
cd ~/data/my-project

cat > run.sh <<'SH'
#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
# 如需激活虚拟环境，在此处添加激活命令（或直接使用环境内 Python 的绝对路径）
python -u train.py
SH
```

### 3.3 申请资源并提交

在项目目录下根据目标机器执行对应命令。以下示例均申请 1 张 GPU（多卡请将 `:1` 改为 `:2`、`:3` 或 `:4`），日志输出至 `logs/<JobID>.out`：

```bash
# Diagens-A800-1、Diagens-PRO5000-1、E-A800-1
sbatch --gres=gpu:pilot:1 -o 'logs/%j.out' run.sh

```

### 3.4 查看状态与取消作业

以下命令将 `123` 替换为实际 Job ID：

| 操作                         | 命令                                                   |
| ---------------------------- | ------------------------------------------------------ |
| 查看本人正在排队或运行的作业 | `squeue -u "$USER"`                                  |
| 查看作业详情及排队原因       | `scontrol show job 123`                              |
| 实时查看作业输出日志         | `tail -f logs/123.out`                               |
| 查看已结束作业的状态与耗时   | `sacct -j 123 --format=JobID,State,ExitCode,Elapsed` |
| 取消/终止作业                | `scancel 123`                                        |

## 4. Slurm 调度规则

### 4.1 GPU 额度、排队与抢占机制

- **保障额度**：按账号分配，5 台服务器合并计算（可在 [ModalityDance](https://modalitydance.cloud/gpu-dashboard/)「用户额度」查看）。单次作业最多申请 4 张 GPU。若剩余保障额度不足以覆盖新提交作业的用卡数（如仅剩 1 张额度，但提交了 2 卡作业），该作业整体按“超额作业”处理。
- **超额与抢占**：保障额度用满后，仍可在有空闲资源的机器上提交超额作业。当其他用户的**额度内作业**需要该机器资源且空闲卡不足时，系统会自动终止（抢占）整份超额作业以释放资源。
- **排队与调度**：各服务器独立排队。作业启动需同时满足 GPU、CPU 与内存需求，不严格按提交先后顺序（FIFO）启动。
- **中断恢复**：被抢占的作业**不会**自动重新排队。长周期任务请定期保存 Checkpoint，被抢占后手动恢复并重新提交。

### 4.2 运行时限、CPU 与内存配比

默认作业运行时间上限为 **7 天**（可通过 `--time=02:00:00` 按需缩短）。未显式指定 CPU 和内存时，系统按所申请的 GPU 数成比例分配，单卡默认配比如下：

| 服务器            | 默认 CPU / 单卡 | 默认内存 / 单卡 |
| ----------------- | --------------- | --------------- |
| Diagens-A800-1    | 15 核           | 192 GiB         |
| Diagens-PRO5000-1 | 32 核           | 160 GiB         |

可通过 `--cpus-per-task` 和 `--mem` 自定义资源申请量（例如 `--cpus-per-task=4 --mem=16G`，其中 `--mem` 为该作业的系统总内存）。

## 5. 常见问题排

# GPU-使用手册

## 1.说明

一般使用2卡使用时间设置为24h，除非要求可以使用4卡或者更多

首先优先使用zhenning@1.15.156.186，如果这个机器没有足够空闲卡，再去zhenning@129.211.14.188

两台服务器已经设置免密登陆，私钥在../id_rsa

特别注意：每次要提交远程gpu任务，都要将本地仓库双端更新，push到两个仓库（一个有文档full 仓库，一个runner仓库），然后两台服务器的远端都要pull，远端尽量注意隐私（少一些文档就行）

因此这里我已经pull了

/home/zhenning/data/running/baselines_v1 对应Exploration-Preserving-Loop-runner

/home/zhenning/data/running/baselines_v2 对应steer-opd-runner

远端已有大部分需要的模型在/home/zhenning/data/huggingface_models目录下

## 2. 机器登录

以下命令以用户名 `zhenning` 为例，使用时请替换为自己的账号。

| 服务器              | 地址                            | 个人目录 / 共享目录                      | 单卡提交命令                         |
| ------------------- | ------------------------------- | ---------------------------------------- | ------------------------------------ |
| Diagens-A800-1      | 公网：`1.15.156.186`          |                                          |                                      |
| 内网：`10.8.0.17` | `ssh zhenning@1.15.156.186`   | `~/data` / —                          | `sbatch --gres=gpu:pilot:1 run.sh` |
| Diagens-PRO5000-1   | 公网：`129.211.14.188`        |                                          |                                      |
| 内网：`10.1.0.15` | `ssh zhenning@129.211.14.188` | `~/data` / `/local_nvme/data/shared` | `sbatch --gres=gpu:pilot:1 run.sh` |

- **数据存储**：请将代码、数据集、日志及 Checkpoint 存放在 `/home/zhenning/data/running/` 下。

## 3. 提交 GPU 任务

### 3.1 查看 GPU 使用情况

| 查询内容                            | 查询方式                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------- |
| 各机器 GPU 利用率、空闲及可抢占卡数 | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **GPU 节点** |
| 各机器排队作业、用卡数及已运行时长  | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **作业队列** |
| 当前机器上自己的作业状态            | 终端执行 `squeue -u "$USER"`                                                   |

### 3.2 准备运行脚本

在 `~/data` 下创建项目目录与日志目录，并编写提交脚本 `run.sh`：

```bash
mkdir -p ~/data/my-project/logs
cd ~/data/my-project

cat > run.sh <<'SH'
#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
# 如需激活虚拟环境，在此处添加激活命令（或直接使用环境内 Python 的绝对路径）
python -u train.py
SH
```

### 3.3 申请资源并提交

在项目目录下根据目标机器执行对应命令。以下示例均申请 1 张 GPU（多卡请将 `:1` 改为 `:2`、`:3` 或 `:4`），日志输出至 `logs/<JobID>.out`：

```bash
# Diagens-A800-1、Diagens-PRO5000-1、E-A800-1
sbatch --gres=gpu:pilot:1 -o 'logs/%j.out' run.sh
```

### 3.4 查看状态与取消作业

以下命令将 `123` 替换为实际 Job ID：

| 操作                         | 命令                                                   |
| ---------------------------- | ------------------------------------------------------ |
| 查看本人正在排队或运行的作业 | `squeue -u "$USER"`                                  |
| 查看作业详情及排队原因       | `scontrol show job 123`                              |
| 实时查看作业输出日志         | `tail -f logs/123.out`                               |
| 查看已结束作业的状态与耗时   | `sacct -j 123 --format=JobID,State,ExitCode,Elapsed` |
| 取消/终止作业                | `scancel 123`                                        |

## 4. Slurm 调度规则

### 4.1 GPU 额度、排队与抢占机制

- **保障额度**：按账号分配，5 台服务器合并计算（可在 [ModalityDance](https://modalitydance.cloud/gpu-dashboard/)「用户额度」查看）。单次作业最多申请 4 张 GPU。若剩余保障额度不足以覆盖新提交作业的用卡数（如仅剩 1 张额度，但提交了 2 卡作业），该作业整体按“超额作业”处理。
- **超额与抢占**：保障额度用满后，仍可在有空闲资源的机器上提交超额作业。当其他用户的**额度内作业**需要该机器资源且空闲卡不足时，系统会自动终止（抢占）整份超额作业以释放资源。
- **排队与调度**：各服务器独立排队。作业启动需同时满足 GPU、CPU 与内存需求，不严格按提交先后顺序（FIFO）启动。
- **中断恢复**：被抢占的作业**不会**自动重新排队。长周期任务请定期保存 Checkpoint，被抢占后手动恢复并重新提交。

### 4.2 运行时限、CPU 与内存配比

默认作业运行时间上限为 **7 天**（可通过 `--time=02:00:00` 按需缩短）。未显式指定 CPU 和内存时，系统按所申请的 GPU 数成比例分配，单卡默认配比如下：

| 服务器            | 默认 CPU / 单卡 | 默认内存 / 单卡 |
| ----------------- | --------------- | --------------- |
| Diagens-A800-1    | 15 核           | 192 GiB         |
| Diagens-PRO5000-1 | 32 核           | 160 GiB         |

可通过 `--cpus-per-task` 和 `--mem` 自定义资源申请量（例如 `--cpus-per-task=4 --mem=16G`，其中 `--mem` 为该作业的系统总内存）。

## 5. 常见问题排

# GPU-使用手册

## 1.说明

一般使用2卡使用时间设置为24h，除非要求可以使用4卡或者更多

首先优先使用zhenning@1.15.156.186，如果这个机器没有足够空闲卡需要给我汇报

已经设置免密登陆，私钥在../id_rsa

每次要提交远程gpu任务，都要将本地仓库双端更新，push到两个仓库（一个有文档full 仓库，一个runner仓库），然后远端pull，远端尽量注意隐私（少一些文档就行）

因此这里我已经拉去了一点

/home/zhenning/data/running/baselines_v1 对应Exploration-Preserving-Loop-runner

/home/zhenning/data/running/baselines_v2 对应steer-opd-runner

远端已有大部分需要的模型在/home/zhenning/data/huggingface_models目录下

## 2. 机器登录

以下命令以用户名 `zhenning` 为例，使用时请替换为自己的账号。

| 服务器              | 地址                            | 个人目录 / 共享目录                      | 单卡提交命令                         |
| ------------------- | ------------------------------- | ---------------------------------------- | ------------------------------------ |
| Diagens-A800-1      | 公网：`1.15.156.186`          |                                          |                                      |
| 内网：`10.8.0.17` | `ssh zhenning@1.15.156.186`   | `~/data` / —                          | `sbatch --gres=gpu:pilot:1 run.sh` |
| Diagens-PRO5000-1   | 公网：`129.211.14.188`        |                                          |                                      |
| 内网：`10.1.0.15` | `ssh zhenning@129.211.14.188` | `~/data` / `/local_nvme/data/shared` | `sbatch --gres=gpu:pilot:1 run.sh` |

- **数据存储**：请将代码、数据集、日志及 Checkpoint 存放在 `/home/zhenning/data/running/` 下。

## 3. 提交 GPU 任务

### 3.1 查看 GPU 使用情况

| 查询内容                            | 查询方式                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------- |
| 各机器 GPU 利用率、空闲及可抢占卡数 | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **GPU 节点** |
| 各机器排队作业、用卡数及已运行时长  | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **作业队列** |
| 当前机器上自己的作业状态            | 终端执行 `squeue -u "$USER"`                                                   |

### 3.2 准备运行脚本

在 `~/data` 下创建项目目录与日志目录，并编写提交脚本 `run.sh`：

```bash
mkdir -p ~/data/my-project/logs
cd ~/data/my-project

cat > run.sh <<'SH'
#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
# 如需激活虚拟环境，在此处添加激活命令（或直接使用环境内 Python 的绝对路径）
python -u train.py
SH
```

### 3.3 申请资源并提交

在项目目录下根据目标机器执行对应命令。以下示例均申请 1 张 GPU（多卡请将 `:1` 改为 `:2`、`:3` 或 `:4`），日志输出至 `logs/<JobID>.out`：

```bash
# Diagens-A800-1、Diagens-PRO5000-1、E-A800-1
sbatch --gres=gpu:pilot:1 -o 'logs/%j.out' run.sh

```

### 3.4 查看状态与取消作业

以下命令将 `123` 替换为实际 Job ID：

| 操作                         | 命令                                                   |
| ---------------------------- | ------------------------------------------------------ |
| 查看本人正在排队或运行的作业 | `squeue -u "$USER"`                                  |
| 查看作业详情及排队原因       | `scontrol show job 123`                              |
| 实时查看作业输出日志         | `tail -f logs/123.out`                               |
| 查看已结束作业的状态与耗时   | `sacct -j 123 --format=JobID,State,ExitCode,Elapsed` |
| 取消/终止作业                | `scancel 123`                                        |

## 4. Slurm 调度规则

### 4.1 GPU 额度、排队与抢占机制

- **保障额度**：按账号分配，5 台服务器合并计算（可在 [ModalityDance](https://modalitydance.cloud/gpu-dashboard/)「用户额度」查看）。单次作业最多申请 4 张 GPU。若剩余保障额度不足以覆盖新提交作业的用卡数（如仅剩 1 张额度，但提交了 2 卡作业），该作业整体按“超额作业”处理。
- **超额与抢占**：保障额度用满后，仍可在有空闲资源的机器上提交超额作业。当其他用户的**额度内作业**需要该机器资源且空闲卡不足时，系统会自动终止（抢占）整份超额作业以释放资源。
- **排队与调度**：各服务器独立排队。作业启动需同时满足 GPU、CPU 与内存需求，不严格按提交先后顺序（FIFO）启动。
- **中断恢复**：被抢占的作业**不会**自动重新排队。长周期任务请定期保存 Checkpoint，被抢占后手动恢复并重新提交。

### 4.2 运行时限、CPU 与内存配比

默认作业运行时间上限为 **7 天**（可通过 `--time=02:00:00` 按需缩短）。未显式指定 CPU 和内存时，系统按所申请的 GPU 数成比例分配，单卡默认配比如下：

| 服务器            | 默认 CPU / 单卡 | 默认内存 / 单卡 |
| ----------------- | --------------- | --------------- |
| Diagens-A800-1    | 15 核           | 192 GiB         |
| Diagens-PRO5000-1 | 32 核           | 160 GiB         |

可通过 `--cpus-per-task` 和 `--mem` 自定义资源申请量（例如 `--cpus-per-task=4 --mem=16G`，其中 `--mem` 为该作业的系统总内存）。

## 5. 常见问题排

# GPU-使用手册

## 1.说明

一般使用2卡使用时间设置为24h，除非要求可以使用4卡或者更多

首先优先使用zhenning@1.15.156.186，如果这个机器没有足够空闲卡需要给我汇报

已经设置免密登陆，私钥在../id_rsa

每次要提交远程gpu任务，都要将本地仓库双端更新，push到两个仓库（一个有文档full 仓库，一个runner仓库），然后远端pull，远端尽量注意隐私（少一些文档就行）

因此这里我已经拉去了一点

/home/zhenning/data/running/baselines_v1 对应Exploration-Preserving-Loop-runner

/home/zhenning/data/running/baselines_v2 对应steer-opd-runner

远端已有大部分需要的模型在/home/zhenning/data/huggingface_models目录下

## 2. 机器登录

以下命令以用户名 `zhenning` 为例，使用时请替换为自己的账号。

| 服务器              | 地址                            | 个人目录 / 共享目录                      | 单卡提交命令                         |
| ------------------- | ------------------------------- | ---------------------------------------- | ------------------------------------ |
| Diagens-A800-1      | 公网：`1.15.156.186`          |                                          |                                      |
| 内网：`10.8.0.17` | `ssh zhenning@1.15.156.186`   | `~/data` / —                          | `sbatch --gres=gpu:pilot:1 run.sh` |
| Diagens-PRO5000-1   | 公网：`129.211.14.188`        |                                          |                                      |
| 内网：`10.1.0.15` | `ssh zhenning@129.211.14.188` | `~/data` / `/local_nvme/data/shared` | `sbatch --gres=gpu:pilot:1 run.sh` |

- **数据存储**：请将代码、数据集、日志及 Checkpoint 存放在 `/home/zhenning/data/running/` 下。

## 3. 提交 GPU 任务

### 3.1 查看 GPU 使用情况

| 查询内容                            | 查询方式                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------- |
| 各机器 GPU 利用率、空闲及可抢占卡数 | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **GPU 节点** |
| 各机器排队作业、用卡数及已运行时长  | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **作业队列** |
| 当前机器上自己的作业状态            | 终端执行 `squeue -u "$USER"`                                                   |

### 3.2 准备运行脚本

在 `~/data` 下创建项目目录与日志目录，并编写提交脚本 `run.sh`：

```bash
mkdir -p ~/data/my-project/logs
cd ~/data/my-project

cat > run.sh <<'SH'
#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
# 如需激活虚拟环境，在此处添加激活命令（或直接使用环境内 Python 的绝对路径）
python -u train.py
SH
```

### 3.3 申请资源并提交

在项目目录下根据目标机器执行对应命令。以下示例均申请 1 张 GPU（多卡请将 `:1` 改为 `:2`、`:3` 或 `:4`），日志输出至 `logs/<JobID>.out`：

```bash
# Diagens-A800-1、Diagens-PRO5000-1、E-A800-1
sbatch --gres=gpu:pilot:1 -o 'logs/%j.out' run.sh

```

### 3.4 查看状态与取消作业

以下命令将 `123` 替换为实际 Job ID：

| 操作                         | 命令                                                   |
| ---------------------------- | ------------------------------------------------------ |
| 查看本人正在排队或运行的作业 | `squeue -u "$USER"`                                  |
| 查看作业详情及排队原因       | `scontrol show job 123`                              |
| 实时查看作业输出日志         | `tail -f logs/123.out`                               |
| 查看已结束作业的状态与耗时   | `sacct -j 123 --format=JobID,State,ExitCode,Elapsed` |
| 取消/终止作业                | `scancel 123`                                        |

## 4. Slurm 调度规则

### 4.1 GPU 额度、排队与抢占机制

- **保障额度**：按账号分配，5 台服务器合并计算（可在 [ModalityDance](https://modalitydance.cloud/gpu-dashboard/)「用户额度」查看）。单次作业最多申请 4 张 GPU。若剩余保障额度不足以覆盖新提交作业的用卡数（如仅剩 1 张额度，但提交了 2 卡作业），该作业整体按“超额作业”处理。
- **超额与抢占**：保障额度用满后，仍可在有空闲资源的机器上提交超额作业。当其他用户的**额度内作业**需要该机器资源且空闲卡不足时，系统会自动终止（抢占）整份超额作业以释放资源。
- **排队与调度**：各服务器独立排队。作业启动需同时满足 GPU、CPU 与内存需求，不严格按提交先后顺序（FIFO）启动。
- **中断恢复**：被抢占的作业**不会**自动重新排队。长周期任务请定期保存 Checkpoint，被抢占后手动恢复并重新提交。

### 4.2 运行时限、CPU 与内存配比

默认作业运行时间上限为 **7 天**（可通过 `--time=02:00:00` 按需缩短）。未显式指定 CPU 和内存时，系统按所申请的 GPU 数成比例分配，单卡默认配比如下：

| 服务器            | 默认 CPU / 单卡 | 默认内存 / 单卡 |
| ----------------- | --------------- | --------------- |
| Diagens-A800-1    | 15 核           | 192 GiB         |
| Diagens-PRO5000-1 | 32 核           | 160 GiB         |

可通过 `--cpus-per-task` 和 `--mem` 自定义资源申请量（例如 `--cpus-per-task=4 --mem=16G`，其中 `--mem` 为该作业的系统总内存）。

## 5. 常见问题排

# GPU-使用手册

## 1.说明

一般使用2卡使用时间设置为24h，除非要求可以使用4卡或者更多

首先优先使用zhenning@1.15.156.186，如果这个机器没有足够空闲卡，再去zhenning@129.211.14.188

两台服务器已经设置免密登陆，私钥在../id_rsa

特别注意：每次要提交远程gpu任务，都要将本地仓库双端更新，push到两个仓库（一个有文档full 仓库，一个runner仓库），然后两台服务器的远端都要pull，远端尽量注意隐私（少一些文档就行）

因此这里我已经pull了

/home/zhenning/data/running/baselines_v1 对应Exploration-Preserving-Loop-runner

/home/zhenning/data/running/baselines_v2 对应steer-opd-runner

远端已有大部分需要的模型在/home/zhenning/data/huggingface_models目录下

## 2. 机器登录

以下命令以用户名 `zhenning` 为例，使用时请替换为自己的账号。

| 服务器              | 地址                            | 个人目录 / 共享目录                      | 单卡提交命令                         |
| ------------------- | ------------------------------- | ---------------------------------------- | ------------------------------------ |
| Diagens-A800-1      | 公网：`1.15.156.186`          |                                          |                                      |
| 内网：`10.8.0.17` | `ssh zhenning@1.15.156.186`   | `~/data` / —                          | `sbatch --gres=gpu:pilot:1 run.sh` |
| Diagens-PRO5000-1   | 公网：`129.211.14.188`        |                                          |                                      |
| 内网：`10.1.0.15` | `ssh zhenning@129.211.14.188` | `~/data` / `/local_nvme/data/shared` | `sbatch --gres=gpu:pilot:1 run.sh` |

- **数据存储**：请将代码、数据集、日志及 Checkpoint 存放在 `/home/zhenning/data/running/` 下。

## 3. 提交 GPU 任务

### 3.1 查看 GPU 使用情况

| 查询内容                            | 查询方式                                                                         |
| ----------------------------------- | -------------------------------------------------------------------------------- |
| 各机器 GPU 利用率、空闲及可抢占卡数 | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **GPU 节点** |
| 各机器排队作业、用卡数及已运行时长  | [ModalityDance](https://modalitydance.cloud/gpu-dashboard/) → **作业队列** |
| 当前机器上自己的作业状态            | 终端执行 `squeue -u "$USER"`                                                   |

### 3.2 准备运行脚本

在 `~/data` 下创建项目目录与日志目录，并编写提交脚本 `run.sh`：

```bash
mkdir -p ~/data/my-project/logs
cd ~/data/my-project

cat > run.sh <<'SH'
#!/bin/bash
set -eu
cd "$SLURM_SUBMIT_DIR"
# 如需激活虚拟环境，在此处添加激活命令（或直接使用环境内 Python 的绝对路径）
python -u train.py
SH
```

### 3.3 申请资源并提交

在项目目录下根据目标机器执行对应命令。以下示例均申请 1 张 GPU（多卡请将 `:1` 改为 `:2`、`:3` 或 `:4`），日志输出至 `logs/<JobID>.out`：

```bash
# Diagens-A800-1、Diagens-PRO5000-1、E-A800-1
sbatch --gres=gpu:pilot:1 -o 'logs/%j.out' run.sh
```

### 3.4 查看状态与取消作业

以下命令将 `123` 替换为实际 Job ID：

| 操作                         | 命令                                                   |
| ---------------------------- | ------------------------------------------------------ |
| 查看本人正在排队或运行的作业 | `squeue -u "$USER"`                                  |
| 查看作业详情及排队原因       | `scontrol show job 123`                              |
| 实时查看作业输出日志         | `tail -f logs/123.out`                               |
| 查看已结束作业的状态与耗时   | `sacct -j 123 --format=JobID,State,ExitCode,Elapsed` |
| 取消/终止作业                | `scancel 123`                                        |

## 4. Slurm 调度规则

### 4.1 GPU 额度、排队与抢占机制

- **保障额度**：按账号分配，5 台服务器合并计算（可在 [ModalityDance](https://modalitydance.cloud/gpu-dashboard/)「用户额度」查看）。单次作业最多申请 4 张 GPU。若剩余保障额度不足以覆盖新提交作业的用卡数（如仅剩 1 张额度，但提交了 2 卡作业），该作业整体按“超额作业”处理。
- **超额与抢占**：保障额度用满后，仍可在有空闲资源的机器上提交超额作业。当其他用户的**额度内作业**需要该机器资源且空闲卡不足时，系统会自动终止（抢占）整份超额作业以释放资源。
- **排队与调度**：各服务器独立排队。作业启动需同时满足 GPU、CPU 与内存需求，不严格按提交先后顺序（FIFO）启动。
- **中断恢复**：被抢占的作业**不会**自动重新排队。长周期任务请定期保存 Checkpoint，被抢占后手动恢复并重新提交。

### 4.2 运行时限、CPU 与内存配比

默认作业运行时间上限为 **7 天**（可通过 `--time=02:00:00` 按需缩短）。未显式指定 CPU 和内存时，系统按所申请的 GPU 数成比例分配，单卡默认配比如下：

| 服务器            | 默认 CPU / 单卡 | 默认内存 / 单卡 |
| ----------------- | --------------- | --------------- |
| Diagens-A800-1    | 15 核           | 192 GiB         |
| Diagens-PRO5000-1 | 32 核           | 160 GiB         |

可通过 `--cpus-per-task` 和 `--mem` 自定义资源申请量（例如 `--cpus-per-task=4 --mem=16G`，其中 `--mem` 为该作业的系统总内存）。

## 5. 常见问题排查

| 现象                            | 排查与解决方法                                                                                                                         |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| SSH 提示 `Permission denied`  | 核对用户名、端口及目标地址；首次使用请联系管理员确认权限。                                                                             |
| 找不到 `sbatch` 命令          | 重新登录服务器加载环境变量；若仍无效请联系管理员检查节点配置。                                                                         |
| 有空闲 GPU 但作业仍在排队       | 执行 `scontrol show job <JobID>` 查看原因，通常为 CPU 或内存不足。可调小 `--cpus-per-task` / `--mem`，或换至资源充裕的机器提交。 |
| 作业无日志文件生成              | 先用 `squeue -u "$USER"` 确认作业是否已开始运行（`R` 状态），再确认 `logs/` 目录是否已创建。                                     |
| 作业被抢占、超时或 OOM          | 被抢占请从 Checkpoint 重新提交；超时或内存不足（OOM）请调整 `--time` 或 `--mem` 参数。                                             |
| `~/data` 无法写入             | 执行 `df -h ~/data` 查看磁盘剩余空间，执行 `du -sh ~/data/.` 查看个人目录占用，清理无用文件。                                      |
| SSH 能连上，vscode/cursor连不上 | 自行GPT处理，大概是服务器端的下载问题                                                                                                  |
