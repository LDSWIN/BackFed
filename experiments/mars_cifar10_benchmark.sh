#!/usr/bin/env bash
# MARS vs. other server-side defenses on CIFAR-10 + ResNet18
#
# Defenses (only malicious-ratio-unknown & data-free methods):
#   Baseline           : unweighted_fedavg
#   Anomaly Detection  : mars, flame, deepsight, rflbat, alignins
#   Robust Aggregation : coordinate_median, geometric_median, foolsgold, norm_clipping, weakdp
#
# Attacks (8 methods):
#   Data Poisoning  : badnets, iba, distributed, a3fl
#   Model Poisoning : chameleon, anticipate, neurotoxin, 3dfed
#
# Scenarios: IID (uniform) -> Non-IID (dirichlet alpha=0.9 & alpha=0.5)

cd /home/ljh/python_prj/BackFed
source .venv/bin/activate
mkdir -p /mnt/data/ljh/backfed_data

# ==============================================================================
# 1. IID 场景 (partitioner=uniform)
# ==============================================================================

# 1.1 IID + 数据投毒攻击 (BadNets / IBA / Distributed / A3FL)
# python main.py -m -cn cifar10 \
#     aggregator=unweighted_fedavg,mars,flame,deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
#     dataset=CIFAR10 \
#     model=ResNet18 \
#     datapath=/mnt/data/ljh/backfed_data \
#     partitioner=uniform \
#     atk_config=cifar10_multishot \
#     atk_config.data_poison_method=badnets,iba,distributed,a3fl \
#     atk_config.model_poison_method=base \
#     atk_config.fraction_adversaries=0.2 \
#     atk_config.selection_scheme=multi-adversary \
#     atk_config.num_adversaries_per_round=2 \
#     num_rounds=200 \
#     cuda_visible_devices=\"0\" \
#     num_gpus=0.2 \
#     num_cpus=1 \
#     save_logging=csv \
#     dir_tag=cifar10_resnet18_iid_data_poison

python main.py -m -cn cifar10 \
    aggregator=deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=uniform \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets,iba,distributed,a3fl \
    atk_config.model_poison_method=base \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.2 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_iid_data_poison

# 1.2 IID + 模型投毒攻击 (Chameleon / Anticipate / Neurotoxin / 3DFed)
# python main.py -m -cn cifar10 \
#     aggregator=unweighted_fedavg,mars,flame,deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
#     dataset=CIFAR10 \
#     model=ResNet18 \
#     datapath=/mnt/data/ljh/backfed_data \
#     partitioner=uniform \
#     atk_config=cifar10_multishot \
#     atk_config.data_poison_method=badnets \
#     atk_config.model_poison_method=chameleon,anticipate,neurotoxin,3dfed \
#     atk_config.fraction_adversaries=0.2 \
#     atk_config.selection_scheme=multi-adversary \
#     atk_config.num_adversaries_per_round=2 \
#     num_rounds=200 \
#     cuda_visible_devices=\"0\" \
#     num_gpus=0.2 \
#     num_cpus=1 \
#     save_logging=csv \
#     dir_tag=cifar10_resnet18_iid_model_poison

# ==============================================================================
# 2. Non-IID 场景 (partitioner=dirichlet, alpha=0.9，对齐 MARS 官方与预训练权重)
# ==============================================================================

# 2.1 Non-IID (alpha=0.9) + 数据投毒攻击 (BadNets / IBA / Distributed / A3FL)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=dirichlet \
    alpha=0.9 \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets,iba,distributed,a3fl \
    atk_config.model_poison_method=base \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.2 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.9_data_poison

# 2.2 Non-IID (alpha=0.9) + 模型投毒攻击 (Chameleon / Anticipate / Neurotoxin / 3DFed)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=dirichlet \
    alpha=0.9 \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets \
    atk_config.model_poison_method=chameleon,anticipate,neurotoxin,3dfed \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.2 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.9_model_poison

# ==============================================================================
# 3. 强异构 Non-IID 场景 (partitioner=dirichlet, alpha=0.5)
# ==============================================================================

# 3.1 Non-IID (alpha=0.5) + 数据投毒攻击 (BadNets / IBA / Distributed / A3FL)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=dirichlet \
    alpha=0.5 \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets,iba,distributed,a3fl \
    atk_config.model_poison_method=base \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.2 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.5_data_poison

# 3.2 Non-IID (alpha=0.5) + 模型投毒攻击 (Chameleon / Anticipate / Neurotoxin / 3DFed)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,deepsight,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=dirichlet \
    alpha=0.5 \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets \
    atk_config.model_poison_method=chameleon,anticipate,neurotoxin,3dfed \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.2 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.5_model_poison
