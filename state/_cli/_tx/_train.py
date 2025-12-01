import argparse as ap

from omegaconf import DictConfig, OmegaConf


def add_arguments_train(parser: ap.ArgumentParser):
    # Allow remaining args to be passed through to Hydra
    parser.add_argument("hydra_overrides", nargs="*", help="Hydra configuration overrides (e.g., data.batch_size=32)")
    # Add custom help handler
    parser.add_argument("--help", "-h", action="store_true", help="Show configuration help with all parameters")
    parser.add_argument("--pert-embedding-col", type=str, default=None,   
                       help="Column name in adata.obs containing perturbation embeddings")
    


def expand_pertzeroshot_config(toml_config_path: str, output_dir: str, cfg: dict = None) -> str:  
    """  
    扩展 [pertzeroshot] 配置到所有细胞系  
    返回临时 TOML 文件路径  
    """  
    import toml  
    import tempfile  
    import anndata as ad  
    from pathlib import Path  
      
    with open(toml_config_path, 'r') as f:  
        config = toml.load(f)  
      
    # 检查是否有 pertzeroshot 配置  
    if 'pertzeroshot' not in config:  
        return toml_config_path  # 无需修改  
      
    pertzeroshot = config.pop('pertzeroshot')  
    test_perts = pertzeroshot.get('test', [])  
    val_perts = pertzeroshot.get('val', [])  
      
    if not test_perts and not val_perts:  
        return toml_config_path  
      
    # 从配置中读取 cell_type_key,如果没有则使用默认值  
    cell_type_col = cfg.get('data', {}).get('kwargs', {}).get('cell_type_key', 'cell_type') if cfg else 'cell_type'  
      
    # 扫描数据集获取所有细胞系  
    all_cell_types = set()  
    for dataset_name, dataset_path in config['datasets'].items():  
        if not Path(dataset_path).exists():  
            print(f"⚠️ 数据集路径不存在: {dataset_path}")  
            continue  
              
        # 扫描目录中的所有 h5ad 文件  
        if Path(dataset_path).is_dir():  
            h5ad_files = list(Path(dataset_path).glob('*.h5ad'))  
        else:  
            h5ad_files = [Path(dataset_path)]  
          
        for h5ad_file in h5ad_files:  
            try:  
                adata = ad.read_h5ad(h5ad_file)  
                if cell_type_col in adata.obs.columns:  
                    cell_types = adata.obs[cell_type_col].unique()  
                    all_cell_types.update(cell_types)  
                    print(f"从 {h5ad_file.name} 的 '{cell_type_col}' 列找到 {len(cell_types)} 个细胞系")  
            except Exception as e:  
                print(f"⚠️ 读取文件失败 {h5ad_file}: {e}")  
                continue  
      
    if not all_cell_types:  
        print("⚠️ 未找到任何细胞系,pertzeroshot 配置未生效")  
        return toml_config_path  
      
    # 为每个细胞系生成 fewshot 配置  
    if 'fewshot' not in config:  
        config['fewshot'] = {}  
      
    for dataset_name in config['datasets'].keys():  
        for cell_type in all_cell_types:  
            key = f"{dataset_name}.{cell_type}"  
            if key not in config['fewshot']:  
                config['fewshot'][key] = {}  
              
            if test_perts:  
                config['fewshot'][key]['test'] = test_perts  
            if val_perts:  
                config['fewshot'][key]['val'] = val_perts  
      
    # 保存到临时文件  
    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.toml', dir=output_dir, delete=False)  
    toml.dump(config, temp_file)  
    temp_file.close()  
      
    print(f"✓ 已扩展 [pertzeroshot] 配置到 {len(all_cell_types)} 个细胞系")  
    if test_perts:  
        print(f"  测试扰动: {test_perts}")  
    if val_perts:  
        print(f"  验证扰动: {val_perts}")  
      
    return temp_file.name  
  
  
def load_and_replace_perturbation_embeddings(data_module, cfg, pert_embedding_col=None):    
    """加载扰动embedding(支持预计算路径、特征标准化和自动检测)"""    
    import torch    
    import toml    
    import os    
    from sklearn.preprocessing import StandardScaler    
    import numpy as np    
        
    try:    
        # ===== 方案 1: 检查是否提供了预计算的 pert_onehot_map 路径 =====    
        precomputed_map_path = cfg.get("precomputed_pert_map_path", None)    
            
        if precomputed_map_path and os.path.exists(precomputed_map_path):    
            print(f"✓ 从预计算文件加载扰动embedding: {precomputed_map_path}")    
            pert_embedding_map = torch.load(precomputed_map_path, weights_only=False)    
                
            # 检查是否需要标准化    
            if cfg.get("normalize_pert_features", False):    
                print("⚠️ 预计算文件应该已经标准化,跳过标准化步骤")    
                
            # 替换 data_module 的 pert_onehot_map    
            data_module.pert_onehot_map = pert_embedding_map    
            pert_dim = next(iter(pert_embedding_map.values())).shape[0]    
            print(f"✓ 成功使用预计算扰动embedding替换one-hot编码")    
            print(f"  - 维度: {pert_dim}")    
            print(f"  - 扰动数量: {len(pert_embedding_map)}")    
            return data_module  # ✅ 返回 data_module  
            
        # ===== 方案 2: 从 AnnData 文件动态加载 =====    
        print("正在从 AnnData 文件动态加载扰动embedding...")    
        toml_config_path = cfg["data"]["kwargs"]["toml_config_path"]    
        print(f"正在读取TOML配置文件: {toml_config_path}")    
            
        toml_config = toml.load(toml_config_path)    
            
        # 获取数据集名称和路径    
        dataset_name = list(toml_config.get("datasets", {}).keys())[0]    
        if "datasets" in toml_config and dataset_name in toml_config["datasets"]:    
            dataset_dir = toml_config["datasets"][dataset_name]    
        else:    
            print("❌ 在TOML配置中未找到数据集路径")    
            return data_module  # ✅ 返回 data_module  
            
        # 扫描所有 h5ad 文件    
        if os.path.isfile(dataset_dir):    
            h5ad_files = [dataset_dir]    
        else:    
            h5ad_files = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) if f.endswith('.h5ad')]    
            
        if not h5ad_files:    
            print(f"❌ 在 {dataset_dir} 中未找到 h5ad 文件")    
            return data_module  # ✅ 返回 data_module  
            
        print(f"找到 {len(h5ad_files)} 个 h5ad 文件")    
            
        # 读取第一个文件获取扰动列名    
        import anndata as ad    
        adata = ad.read_h5ad(h5ad_files[0])    
        pert_col = cfg["data"]["kwargs"].get("pert_col", "gene")    
            
        # 尝试从不同位置读取 embedding    
        embedding_keys = ['perturbation_embedding', 'pert_embedding', 'drug_embedding', 'drug_features', 'viral_embedding']    
        pert_embedding = None    
        embedding_source = None    
            
        # 优先使用用户指定的列名    
        if pert_embedding_col:    
            if pert_embedding_col in adata.obs.columns:    
                print(f"✓ 从 adata.obs['{pert_embedding_col}'] 读取扰动embedding")    
                pert_embedding = np.array([eval(x) if isinstance(x, str) else x for x in adata.obs[pert_embedding_col]])    
                embedding_source = f"obs.{pert_embedding_col}"    
            elif pert_embedding_col in adata.obsm.keys():    
                print(f"✓ 从 adata.obsm['{pert_embedding_col}'] 读取扰动embedding")    
                pert_embedding = adata.obsm[pert_embedding_col]    
                embedding_source = f"obsm.{pert_embedding_col}"    
            else:    
                print(f"⚠️ 列 '{pert_embedding_col}' 不在 adata.obs 或 adata.obsm 中")    
            
        # 如果用户未指定或指定的列不存在,自动检测    
        if pert_embedding is None:    
            print("⚠️ 尝试从 obsm 自动检测扰动embedding...")    
            for key in embedding_keys:    
                if key in adata.obsm.keys():    
                    print(f"✓ 从 adata.obsm['{key}'] 读取扰动embedding")    
                    pert_embedding = adata.obsm[key]    
                    embedding_source = f"obsm.{key}"    
                    break    
            
        if pert_embedding is None:    
            print("⚠️ 未找到扰动embedding，使用原one-hot编码")    
            return data_module  # ✅ 返回 data_module  
            
        print(f"找到扰动embedding (键名: {embedding_source}), 形状: {pert_embedding.shape}")    
            
        # 按扰动名称分组并计算平均值    
        pert_names = adata.obs[pert_col].values    
        unique_perts = np.unique(pert_names)    
            
        print(f"正在为 {len(unique_perts)} 个唯一扰动计算平均embedding...")    
            
        # 收集所有扰动的特征    
        pert_features_list = []    
        pert_name_list = []    
            
        for pert in unique_perts:    
            mask = pert_names == pert    
            avg_embedding = pert_embedding[mask].mean(axis=0)    
            pert_features_list.append(avg_embedding)    
            pert_name_list.append(pert)    
            
        # 转换为 numpy 数组    
        all_features = np.array(pert_features_list)    
            
        # ===== 特征标准化 =====    
        if cfg.get("normalize_pert_features", True):  # 默认启用标准化    
            print("正在对扰动特征进行标准化...")    
            print(f"标准化前统计: 均值={all_features.mean():.6f}, 标准差={all_features.std():.6f}, 最大值={all_features.max():.6f}")    
                
            scaler = StandardScaler()    
            all_features = scaler.fit_transform(all_features)    
                
            print(f"标准化后统计: 均值={all_features.mean():.6f}, 标准差={all_features.std():.6f}, 最大值={all_features.max():.6f}")    
            
        # 构建 pert_embedding_map    
        pert_embedding_map = {}    
        for i, pert_name in enumerate(pert_name_list):    
            pert_embedding_map[pert_name] = torch.tensor(all_features[i], dtype=torch.float32)    
            
        # 替换 data_module 的 pert_onehot_map    
        data_module.pert_onehot_map = pert_embedding_map    
        pert_dim = all_features.shape[1]    
            
        print(f"✓ 成功使用扰动embedding替换one-hot编码")    
        print(f"  - 维度: {pert_dim}")    
        print(f"  - 扰动数量: {len(pert_embedding_map)}")    
          
        return data_module  # ✅ 返回 data_module  
            
    except Exception as e:    
        print(f"❌ 加载扰动embedding时出错: {e}")    
        import traceback    
        traceback.print_exc()    
        print("⚠️ 将使用原one-hot编码")    
        return data_module  # ✅ 即使异常也返回 data_module


def run_tx_train(cfg: DictConfig):
    import json
    import logging
    import os
    import pickle
    import shutil
    from os.path import exists, join
    from pathlib import Path

    import lightning.pytorch as pl
    import torch
    from cell_load.data_modules import PerturbationDataModule
    from cell_load.utils.modules import get_datamodule
    from lightning.pytorch.loggers import WandbLogger
    from lightning.pytorch.plugins.precision import MixedPrecision

    from ...tx.callbacks import (
        BatchSpeedMonitorCallback,
        CumulativeFLOPSCallback,
        GradNormCallback,
        ModelFLOPSUtilizationCallback,
    )
    from ...tx.utils import get_checkpoint_callbacks, get_lightning_module, get_loggers

        # 添加调试信息
    print("=== 配置信息调试 ===")
    print(f"配置类型: {type(cfg)}")
    print(f"配置键: {list(cfg.keys())}")
    
    # 检查是否包含use_viral_embedding
    if 'use_viral_embedding' in cfg:
        print(f"use_viral_embedding: {cfg['use_viral_embedding']}")
    else:
        print("use_viral_embedding: 未找到，将使用默认值False")
    
    # 打印数据相关配置
    if 'data' in cfg:
        print(f"数据配置: {cfg['data']}")
    
    print("===================")

    logger = logging.getLogger(__name__)
    torch.set_float32_matmul_precision("medium")

    cfg_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    cfg = OmegaConf.to_container(cfg, resolve=True)

    # Setup output directory
    run_output_dir = join(cfg["output_dir"], cfg["name"])
    if os.path.exists(run_output_dir) and cfg["overwrite"]:
        print(f"Output dir {run_output_dir} already exists, overwriting")
        shutil.rmtree(run_output_dir)
    os.makedirs(run_output_dir, exist_ok=True)





    # Set up wandb directory if needed
    if cfg["use_wandb"]:
        os.makedirs(cfg["wandb"]["local_wandb_dir"], exist_ok=True)

    with open(join(run_output_dir, "config.yaml"), "w") as f:
        f.write(cfg_yaml)

    # Set random seeds
    pl.seed_everything(cfg["training"]["train_seed"])

    # if the provided pert_col is drugname_drugconc, hard code the value of control pert
    # this is because it's surprisingly hard to specify a list of tuples in the config as a string
    if cfg["data"]["kwargs"]["pert_col"] == "drugname_drugconc":
        cfg["data"]["kwargs"]["control_pert"] = "[('DMSO', 0.0, 'uM')]"

    # Initialize data module. this is backwards compatible with previous configs
    try:
        sentence_len = cfg["model"]["cell_set_len"]
    except KeyError:
        if cfg["model"]["name"].lower() in ["cpa", "scvi"] or cfg["model"]["name"].lower().startswith("scgpt"):
            if "cell_sentence_len" in cfg["model"]["kwargs"] and cfg["model"]["kwargs"]["cell_sentence_len"] > 1:
                sentence_len = cfg["model"]["kwargs"]["cell_sentence_len"]
                cfg["training"]["batch_size"] = 1
            else:
                sentence_len = 1
        else:
            try:
                sentence_len = cfg["model"]["kwargs"]["transformer_backbone_kwargs"]["n_positions"]
            except:
                sentence_len = cfg["model"]["kwargs"]["transformer_backbone_kwargs"]["max_position_embeddings"]

    if cfg["model"]["name"].lower().startswith("scgpt"):  # scGPT uses log-normalized expression
        cfg["data"]["kwargs"]["transform"] = "log-normalize"
        cfg["data"]["kwargs"]["hvg_names_uns_key"] = (
            "hvg_names" if cfg["data"]["kwargs"]["train_task"] != "replogle" else None
        )  # TODO: better to not hardcode this

        cfg["data"]["kwargs"]["dataset_cls"] = "scGPTPerturbationDataset"

        model_dir = Path(cfg["model"]["kwargs"]["pretrained_path"])

        vocab_file = model_dir / "vocab.json"

        vocab = json.load(open(vocab_file, "r"))
        cfg["model"]["kwargs"]["pad_token_id"] = vocab["<pad>"]
        for s in cfg["model"]["kwargs"]["special_tokens"]:
            if s not in vocab:
                vocab[s] = len(vocab)

        cfg["data"]["kwargs"]["vocab"] = vocab
        cfg["data"]["kwargs"]["perturbation_type"] = cfg["model"]["kwargs"]["perturbation_type"]
        cfg["model"]["kwargs"]["ntoken"] = len(vocab)
        cfg["model"]["kwargs"]["d_model"] = cfg["model"]["kwargs"]["embsize"]

        logger.info("Added vocab and hvg_names_uns_key to data kwargs for scGPT")

    elif cfg["model"]["name"].lower() == "cpa" and cfg["model"]["kwargs"]["recon_loss"] == "gauss":
        cfg["data"]["kwargs"]["transform"] = "log-normalize"
    elif cfg["model"]["name"].lower() == "scvi":
        cfg["data"]["kwargs"]["transform"] = None

    data_module: PerturbationDataModule = get_datamodule(
        cfg["data"]["name"],
        cfg["data"]["kwargs"],
        batch_size=cfg["training"]["batch_size"],
        cell_sentence_len=sentence_len,
    )










    with open(join(run_output_dir, "data_module.torch"), "wb") as f:
        # TODO-Abhi: only save necessary data
        data_module.save_state(f)
    
        # ===== 添加 pertzeroshot 预处理 =====  
    toml_config_path = cfg["data"]["kwargs"]["toml_config_path"]  
    expanded_toml_path = expand_pertzeroshot_config(toml_config_path, run_output_dir, cfg)  
    cfg["data"]["kwargs"]["toml_config_path"] = expanded_toml_path  
    # =========================================  
    
    # ===== 添加扰动 embedding 加载 =====  
    if cfg.get("use_perturbation_embedding", False):  
        pert_embedding_col = cfg.get("pert_embedding_col", None)  
        data_module = load_and_replace_perturbation_embeddings(data_module, cfg, pert_embedding_col)  
    else:  
        print("ℹ️ 使用标准one-hot编码表示扰动")
    # =========================================  

    data_module.setup(stage="fit")

    dl = data_module.train_dataloader()
    print("num_workers:", dl.num_workers)
    print("batch size:", dl.batch_size)

    var_dims = data_module.get_var_dims()  # {"gene_dim": …, "hvg_dim": …}
    if cfg["data"]["kwargs"]["output_space"] == "gene":
        gene_dim = var_dims.get("hvg_dim", 2000)  # fallback if key missing
    else:
        gene_dim = var_dims.get("gene_dim", 2000)  # fallback if key missing
    latent_dim = var_dims["output_dim"]  # same as model.output_dim
    hidden_dims = cfg["model"]["kwargs"].get("decoder_hidden_dims", [1024, 1024, 512])

    decoder_cfg = dict(
        latent_dim=latent_dim,
        gene_dim=gene_dim,
        hidden_dims=hidden_dims,
        dropout=cfg["model"]["kwargs"].get("decoder_dropout", 0.1),
        residual_decoder=cfg["model"]["kwargs"].get("residual_decoder", False),
    )

    # tuck it into the kwargs that will reach the LightningModule
    cfg["model"]["kwargs"]["decoder_cfg"] = decoder_cfg

    # Save the onehot maps as pickle files instead of storing in config
    cell_type_onehot_map_path = join(run_output_dir, "cell_type_onehot_map.pkl")
    pert_onehot_map_path = join(run_output_dir, "pert_onehot_map.pt")
    batch_onehot_map_path = join(run_output_dir, "batch_onehot_map.pkl")
    var_dims_path = join(run_output_dir, "var_dims.pkl")

    with open(cell_type_onehot_map_path, "wb") as f:
        pickle.dump(data_module.cell_type_onehot_map, f)
    torch.save(data_module.pert_onehot_map, pert_onehot_map_path)
    with open(batch_onehot_map_path, "wb") as f:
        pickle.dump(data_module.batch_onehot_map, f)
    with open(var_dims_path, "wb") as f:
        pickle.dump(var_dims, f)

    if cfg["model"]["name"].lower() in ["cpa", "scvi"] or cfg["model"]["name"].lower().startswith("scgpt"):
        cfg["model"]["kwargs"]["n_cell_types"] = len(data_module.celltype_onehot_map)
        cfg["model"]["kwargs"]["n_perts"] = len(data_module.pert_onehot_map)
        cfg["model"]["kwargs"]["n_batches"] = len(data_module.batch_onehot_map)

    # Create model
    model = get_lightning_module(
        cfg["model"]["name"],
        cfg["data"]["kwargs"],
        cfg["model"]["kwargs"],
        cfg["training"],
        data_module.get_var_dims(),
    )

    print(
        f"Model created. Estimated params size: {sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**3:.2f} GB"
    )
    loggers = get_loggers(
        output_dir=cfg["output_dir"],
        name=cfg["name"],
        wandb_project=cfg["wandb"]["project"],
        wandb_entity=cfg["wandb"]["entity"],
        local_wandb_dir=cfg["wandb"]["local_wandb_dir"],
        use_wandb=cfg["use_wandb"],
        cfg=cfg,
    )

    # If using wandb, store the run path in a text file for eval
    # that matches the old train_lightning.py logic
    for lg in loggers:
        if isinstance(lg, WandbLogger):
            wandb_info_path = os.path.join(run_output_dir, "wandb_path.txt")
            with open(wandb_info_path, "w") as f:
                f.write(lg.experiment.path)
            break

    # Set up callbacks
    ckpt_callbacks = get_checkpoint_callbacks(
        cfg["output_dir"],
        cfg["name"],
        cfg["training"]["val_freq"],
        cfg["training"].get("ckpt_every_n_steps", 4000),
    )
    # Add BatchSpeedMonitorCallback to log batches per second to wandb
    batch_speed_monitor = BatchSpeedMonitorCallback()

    callbacks = ckpt_callbacks + [batch_speed_monitor]

    # Track gradient norm only for state transition model
    if cfg["model"]["name"] == "state":
        callbacks.append(GradNormCallback())

    # Add ModelFLOPSUtilizationCallback to track and log MFU. currently only works for state transition model
    if cfg["training"]["use_mfu"] and cfg["model"]["name"] == "state":
        mfu_available_flops = cfg["training"]["mfu_kwargs"]["available_flops"]
        mfu_use_backward = cfg["training"]["mfu_kwargs"]["use_backward"]
        mfu_logging_interval = cfg["training"]["mfu_kwargs"]["logging_interval"]
        mfu_window_size = cfg["training"]["mfu_kwargs"]["window_size"]
        mfu_cb = ModelFLOPSUtilizationCallback(
            available_flops=mfu_available_flops,
            use_backward=mfu_use_backward,
            logging_interval=mfu_logging_interval,
            cell_set_len=cfg["model"]["kwargs"]["cell_set_len"],
            window_size=mfu_window_size,
        )

        callbacks.append(mfu_cb)

        # Add CumulativeFLOPSCallback to track cumulative FLOPs
        cumulative_flops_use_backward = cfg["training"]["cumulative_flops_use_backward"]
        cumulative_flops_cb = CumulativeFLOPSCallback(use_backward=cumulative_flops_use_backward)
        callbacks.append(cumulative_flops_cb)

    logger.info("Loggers and callbacks set up.")

    # 修改 MixedPrecision 插件的使用条件  
    if cfg["model"]["name"].lower().startswith("scgpt") or cfg["model"]["name"].lower() == "state":  
        plugins = [  
            MixedPrecision(  
                precision="bf16-mixed",  
                device="cuda",  
            )  
        ]  
    else:  
        plugins = []

    if torch.cuda.is_available():
        accelerator = "gpu"
    else:
        accelerator = "cpu"

    # Decide on trainer params
    trainer_kwargs = dict(
        accelerator=accelerator,
        devices=cfg["training"].get("devices", 1),
        strategy=cfg["training"].get("strategy", "auto"),
        max_steps=cfg["training"]["max_steps"],  # for normal models
        check_val_every_n_epoch=None,
        val_check_interval=cfg["training"]["val_freq"],
        logger=loggers,
        plugins=plugins,
        callbacks=callbacks,
        gradient_clip_val=cfg["training"]["gradient_clip_val"] if cfg["model"]["name"].lower() != "cpa" else None,
        use_distributed_sampler=False,  # Prevent Lightning from wrapping PerturbationBatchSampler with DistributedSampler
    )

    # Align logging cadence with rolling MFU window (and W&B logging)
    if "log_every_n_steps" in cfg["training"]:
        trainer_kwargs["log_every_n_steps"] = cfg["training"]["log_every_n_steps"]


    # Build trainer
    print(f"Building trainer with kwargs: {trainer_kwargs}")
    trainer = pl.Trainer(**trainer_kwargs)
    print("Trainer built successfully")

    # Load checkpoint if exists
    checkpoint_path = join(ckpt_callbacks[0].dirpath, "last.ckpt")
    if not exists(checkpoint_path):
        checkpoint_path = None
    else:
        logging.info(f"!! Resuming training from {checkpoint_path} !!")

    print(f"Model device: {next(model.parameters()).device}")
    print(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"CUDA memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

    logger.info("Starting trainer fit.")

    # if a checkpoint does not exist, start with the provided checkpoint
    # this is mainly used for pretrain -> finetune workflows
    manual_init = cfg["model"]["kwargs"].get("init_from", None)
    if checkpoint_path is None and manual_init is not None:
        print(f"Loading manual checkpoint from {manual_init}")
        checkpoint_path = manual_init
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model_state = model.state_dict()
        checkpoint_state = checkpoint["state_dict"]

        # Check if output_space differs between current config and checkpoint
        checkpoint_output_space = checkpoint.get("hyper_parameters", {}).get("output_space", "gene")
        current_output_space = cfg["data"]["kwargs"]["output_space"]

        if checkpoint_output_space != current_output_space:
            print(
                f"Output space mismatch: checkpoint has '{checkpoint_output_space}', current config has '{current_output_space}'"
            )
            print("Creating new decoder for the specified output space...")

            if cfg["model"]["kwargs"].get("gene_decoder_bool", True) == False:
                model._decoder_externally_configured = False
            else:
                # Override the decoder_cfg to match the new output_space
                if current_output_space == "gene":
                    new_gene_dim = var_dims.get("hvg_dim", 2000)
                else:  # output_space == "all"
                    new_gene_dim = var_dims.get("gene_dim", 2000)

                new_decoder_cfg = dict(
                    latent_dim=var_dims["output_dim"],
                    gene_dim=new_gene_dim,
                    hidden_dims=cfg["model"]["kwargs"].get("decoder_hidden_dims", [1024, 1024, 512]),
                    dropout=cfg["model"]["kwargs"].get("decoder_dropout", 0.1),
                    residual_decoder=cfg["model"]["kwargs"].get("residual_decoder", False),
                )

                # Update the model's decoder_cfg and rebuild decoder
                model.decoder_cfg = new_decoder_cfg
                model._build_decoder()
                model._decoder_externally_configured = True  # Mark that decoder was configured externally
                print(f"Created new decoder for output_space='{current_output_space}' with gene_dim={new_gene_dim}")

        pert_encoder_weight_key = "pert_encoder.0.weight"
        if pert_encoder_weight_key in checkpoint_state:
            checkpoint_pert_dim = checkpoint_state[pert_encoder_weight_key].shape[1]
            if checkpoint_pert_dim != model.pert_dim:
                print(
                    f"pert_encoder input dimension mismatch: model.pert_dim = {model.pert_dim} but checkpoint expects {checkpoint_pert_dim}. Overriding model's pert_dim and rebuilding pert_encoder."
                )
                # Rebuild the pert_encoder with the new pert input dimension
                from ...tx.models.utils import build_mlp

                model.pert_encoder = build_mlp(
                    in_dim=model.pert_dim,
                    out_dim=model.hidden_dim,
                    hidden_dim=model.hidden_dim,
                    n_layers=model.n_encoder_layers,
                    dropout=model.dropout,
                    activation=model.activation_class,
                )
            else:
                print("WARNING: pert_encoder will not be rebuilt since input dimension matches")

        # # Filter out mismatched size parameters
        # filtered_state = {}
        # for name, param in checkpoint_state.items():
        #     if name in model_state:
        #         if param.shape == model_state[name].shape:
        #             filtered_state[name] = param
        #         else:
        #             print(
        #                 f"Skipping parameter {name} due to shape mismatch: checkpoint={param.shape}, model={model_state[name].shape}"
        #             )
        #     else:
        #         print(f"Skipping parameter {name} as it doesn't exist in the current model")



        # Filter out mismatched size parameters  
        filtered_state = {}  
        for name, param in checkpoint_state.items():  
            # 先尝试直接匹配  
            if name in model_state:  
                if param.shape == model_state[name].shape:  
                    filtered_state[name] = param  
                else:  
                    print(f"Skipping parameter {name} due to shape mismatch: checkpoint={param.shape}, model={model_state[name].shape}")  
            # 如果是 transformer_backbone 参数且模型使用了 LoRA,尝试映射后匹配  
            elif name.startswith('transformer_backbone.') and hasattr(model, 'transformer_backbone') and hasattr(model.transformer_backbone, 'base_model'):  
                sub_key = name[len('transformer_backbone.'):]  
                
                # 尝试映射到 LoRA 包装后的路径  
                if 'layers.' in sub_key:  
                    if 'q_proj.weight' in sub_key or 'v_proj.weight' in sub_key:  
                        # LoRA 目标层需要映射到 base_layer  
                        mapped_name = f'transformer_backbone.base_model.model.{sub_key.replace(".weight", ".base_layer.weight")}'  
                    else:  
                        # 其他层直接添加 base_model.model 前缀  
                        mapped_name = f'transformer_backbone.base_model.model.{sub_key}'  
                elif 'embed_tokens' in sub_key or 'norm' in sub_key:  
                    mapped_name = f'transformer_backbone.base_model.model.{sub_key}'  
                else:  
                    mapped_name = None  
                
                # 检查映射后的名称是否存在且形状匹配  
                if mapped_name and mapped_name in model_state:  
                    if param.shape == model_state[mapped_name].shape:  
                        # 使用映射后的名称存储  
                        filtered_state[mapped_name] = param  
                        print(f"✓ 映射并过滤: {name} -> {mapped_name}")  
                    else:  
                        print(f"Skipping parameter {name}: shape mismatch after mapping to {mapped_name}")  
                else:  
                    print(f"Skipping parameter {name}: no valid mapping found")  
            else:  
                print(f"Skipping parameter {name} as it doesn't exist in the current model")


        
        # ============ 参数映射代码结束 ============  
        
        # 然后执行原有的加载逻辑(修改这一行以捕获返回值)  
        missing_keys, unexpected_keys = model.load_state_dict(filtered_state, strict=False)  
        
        # 添加详细的验证信息  
        print("\n=== 检查点加载验证 ===")  
        print(f"成功加载的参数: {len(filtered_state)}")  
        print(f"缺失的参数: {len(missing_keys)}")  
        print(f"意外的参数: {len(unexpected_keys)}")  
        
        # 检查 transformer 权重是否被加载  
        transformer_loaded = [k for k in filtered_state.keys() if 'transformer_backbone' in k and 'weight' in k]  
        print(f"加载的 transformer 权重数量: {len(transformer_loaded)}")  
        
        # 检查关键组件是否在缺失列表中  
        critical_components = ['basal_encoder', 'project_out', 'gene_decoder']  
        for comp in critical_components:  
            missing_comp = [k for k in missing_keys if comp in k]  
            if missing_comp:  
                print(f"⚠️ 警告: {comp} 有 {len(missing_comp)} 个参数未加载")  
            else:  
                loaded_comp = [k for k in filtered_state.keys() if comp in k]  
                if loaded_comp:  
                    print(f"✓ {comp}: 成功加载 {len(loaded_comp)} 个参数")  
        
        # 验证权重统计  
        print("\n=== 权重统计验证 ===")  
        if hasattr(model.transformer_backbone, 'base_model'):  
            # LoRA 包装的模型  
            try:  
                # 检查 q_proj 的 base_layer 权重(这是 LoRA 目标层)  
                weight = model.transformer_backbone.base_model.model.layers[0].self_attn.q_proj.base_layer.weight  
                print(f"第一层 q_proj.base_layer 权重统计:")  
                print(f"  均值: {weight.mean().item():.6f}")  
                print(f"  标准差: {weight.std().item():.6f}")  
                print(f"  范围: [{weight.min().item():.6f}, {weight.max().item():.6f}]")
                
                # 如果是随机初始化,均值应该接近0,标准差接近初始化方差  
                if abs(weight.mean().item()) < 0.01 and weight.std().item() < 0.1:  
                    print("⚠️ 警告: 权重统计接近随机初始化,可能未正确加载预训练权重")  
                else:  
                    print("✓ 权重统计正常,预训练权重已加载")  
            except Exception as e:  
                print(f"无法检查权重统计: {e}")  
        else:  
            # 非 LoRA 模型  
            try:  
                weight = model.transformer_backbone.layers[0].self_attn.k_proj.weight  
                print(f"第一层 k_proj 权重统计:")  
                print(f"  均值: {weight.mean().item():.6f}")  
                print(f"  标准差: {weight.std().item():.6f}")  
            except Exception as e:  
                print(f"无法检查权重统计: {e}")  
        
        print("=" * 50)



        # Load the filtered state dict 
        #model.load_state_dict(filtered_state, strict=False)


        # 验证 transformer 权重是否被加载  
        print("Checking transformer weights after checkpoint loading...")  
        for name, param in model.transformer_backbone.named_parameters():  
            if 'layers.0.self_attn.q_proj.weight' in name:  
                print(f"q_proj weight mean: {param.data.mean().item()}")  
                break

        print("About to call trainer.fit() with manual checkpoint...")

        # Train - for clarity we pass None
        trainer.fit(
            model,
            datamodule=data_module,
            ckpt_path=None,
        )
        print("trainer.fit() completed with manual checkpoint")
    else:
        print(f"About to call trainer.fit() with checkpoint_path={checkpoint_path}")
        # Train
        trainer.fit(
            model,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )
        print("trainer.fit() completed")

    print("Training completed, saving final checkpoint...")

    # at this point if checkpoint_path does not exist, manually create one
    checkpoint_path = join(ckpt_callbacks[0].dirpath, "final.ckpt")
    if not exists(checkpoint_path):
        trainer.save_checkpoint(checkpoint_path)