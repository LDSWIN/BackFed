#!/usr/bin/env bash
# Resume & complete all remaining CIFAR-10 + ResNet18 benchmark experiments.
# All results are saved directly under outputs/<dir_tag>/<aggregator>_<model_poison>_<data_poison>/
# without timestamp nesting (configured in config/base.yaml).
#
# Already completed (skipped here):
#   - cifar10_resnet18_iid_data_poison  : 44/44 complete
#   - cifar10_resnet18_iid_model_poison : 15/44 complete (unweighted_fedavg/mars/flame x4, deepsight x3)
#
# Remaining executed below:
#   1. IID model_poison remaining 29 runs (7 defenses x 4 attacks + deepsight x 3dfed)
#   2. Non-IID (alpha=0.9) data_poison (44 runs) & model_poison (44 runs)
#   3. Non-IID (alpha=0.5) data_poison (44 runs) & model_poison (44 runs)

cd /home/ljh/python_prj/BackFed
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /mnt/data/ljh/backfed_data

# ==============================================================================
# 1. 补跑 IID 模型投毒剩余 29 个实验 (写入 outputs/cifar10_resnet18_iid_model_poison)
# ==============================================================================

# 1.1 补跑其余 7 种防御 × 4 种模型投毒攻击 (28 个)
python main.py -m -cn cifar10 \
    aggregator=rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=uniform \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets \
    atk_config.model_poison_method=chameleon,anticipate,neurotoxin,3dfed \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    test_batch_size=512 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.5 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_iid_model_poison

# 1.2 补跑 deepsight + 3dfed (1 个)
python main.py -cn cifar10 \
    aggregator=deepsight \
    dataset=CIFAR10 \
    model=ResNet18 \
    datapath=/mnt/data/ljh/backfed_data \
    partitioner=uniform \
    atk_config=cifar10_multishot \
    atk_config.data_poison_method=badnets \
    atk_config.model_poison_method=3dfed \
    atk_config.fraction_adversaries=0.2 \
    atk_config.selection_scheme=multi-adversary \
    atk_config.num_adversaries_per_round=2 \
    num_rounds=200 \
    test_batch_size=512 \
    aggregator_config.deepsight.deepsight_batch_size=512 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.5 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_iid_model_poison

# 补跑完 IID 模型投毒后自动刷新折线图
python plotting/plot_defenses.py --input outputs/cifar10_resnet18_iid_model_poison --no-detection

# ==============================================================================
# 2. Non-IID 场景 (partitioner=dirichlet, alpha=0.9)
# ==============================================================================

# 2.1 Non-IID (alpha=0.9) + 数据投毒攻击 (BadNets / IBA / Distributed / A3FL)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp,deepsight \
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
    test_batch_size=512 \
    aggregator_config.deepsight.deepsight_batch_size=512 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.5 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.9_data_poison

python plotting/plot_defenses.py --input outputs/cifar10_resnet18_noniid_a0.9_data_poison --no-detection

# 2.2 Non-IID (alpha=0.9) + 模型投毒攻击 (Chameleon / Anticipate / Neurotoxin / 3DFed)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp,deepsight \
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
    test_batch_size=512 \
    aggregator_config.deepsight.deepsight_batch_size=512 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.5 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.9_model_poison

python plotting/plot_defenses.py --input outputs/cifar10_resnet18_noniid_a0.9_model_poison --no-detection

# ==============================================================================
# 3. 强异构 Non-IID 场景 (partitioner=dirichlet, alpha=0.5)
# ==============================================================================

# 3.1 Non-IID (alpha=0.5) + 数据投毒攻击 (BadNets / IBA / Distributed / A3FL)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp,deepsight \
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
    test_batch_size=512 \
    aggregator_config.deepsight.deepsight_batch_size=512 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.5 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.5_data_poison

python plotting/plot_defenses.py --input outputs/cifar10_resnet18_noniid_a0.5_data_poison --no-detection

# 3.2 Non-IID (alpha=0.5) + 模型投毒攻击 (Chameleon / Anticipate / Neurotoxin / 3DFed)
python main.py -m -cn cifar10 \
    aggregator=unweighted_fedavg,mars,flame,rflbat,alignins,coordinate_median,geometric_median,foolsgold,norm_clipping,weakdp,deepsight \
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
    test_batch_size=512 \
    aggregator_config.deepsight.deepsight_batch_size=512 \
    cuda_visible_devices=\"0\" \
    num_gpus=0.5 \
    num_cpus=1 \
    save_logging=csv \
    dir_tag=cifar10_resnet18_noniid_a0.5_model_poison

python plotting/plot_defenses.py --input outputs/cifar10_resnet18_noniid_a0.5_model_poison --no-detection
