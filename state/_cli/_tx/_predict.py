import argparse as ap
import wandb

def add_arguments_predict(parser: ap.ArgumentParser):
    """
    CLI for evaluation using cell-eval metrics.
    """

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to the output_dir containing the config.yaml file that was saved during training.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="last.ckpt",
        help="Checkpoint filename. Default is 'last.ckpt'. Relative to the output directory.",
    )

    parser.add_argument(
        "--test-time-finetune",
        type=int,
        default=0,
        help="If >0, run test-time fine-tuning for the specified number of epochs on only control cells.",
    )

    parser.add_argument(
        "--profile",
        type=str,
        default="full",
        choices=["full", "minimal", "de", "anndata"],
        help="run all metrics, minimal, only de metrics, or only output adatas",
    )

    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="If set, only run prediction without evaluation metrics.",
    )

    parser.add_argument(
        "--shared-only",
        action="store_true",
        help=("If set, restrict predictions/evaluation to perturbations shared between train and test (train ∩ test)."),
    )

    parser.add_argument(
        "--eval-train-data",
        action="store_true",
        help="If set, evaluate the model on the training data rather than on the test data.",
    )

    parser.add_argument(  
        "--use-perturbation-embedding",  
        action="store_true",  
        default=False,  # 改为 False,避免默认启用  
        help="If set, use perturbation embeddings from h5ad file instead of one-hot encodings.",  
    )
    parser.add_argument(  
        "--pert-embedding-col",  
        type=str,  
        default=None,  
        help="Column name in adata.obs containing perturbation embeddings (optional)"  
    )
    parser.add_argument(  
        "--precomputed-pert-map-path",  
        type=str,  
        default=None,  
        help="Path to precomputed perturbation embedding map (.pt file)",  
    )

def load_and_replace_perturbation_embeddings(data_module, cfg, pert_embedding_col=None):    
    """加载扰动embedding(支持预计算路径、特征标准化和自动检测)"""    
    import torch    
    import os    
    import numpy as np    
        
    try:    
        # ===== 方案 1: 检查是否提供了预计算的 pert_onehot_map 路径 =====    
        precomputed_map_path = cfg.get("precomputed_pert_map_path", None)    
            
        if precomputed_map_path and os.path.exists(precomputed_map_path):    
            print(f"✓ 从预计算文件加载扰动embedding: {precomputed_map_path}")    
            pert_embedding_map = torch.load(precomputed_map_path, weights_only=False)    
                
            # 替换 data_module 的 pert_onehot_map    
            data_module.pert_onehot_map = pert_embedding_map    
            pert_dim = next(iter(pert_embedding_map.values())).shape[0]    
                
            print(f"✓ 成功使用预计算扰动embedding替换one-hot编码")    
            print(f"  - 维度: {pert_dim}")    
            print(f"  - 扰动数量: {len(pert_embedding_map)}")    
            return data_module    
            
        # ===== 方案 2: 从命令行指定的 obs 列读取 =====    
        if pert_embedding_col and pert_embedding_col in data_module.adata.obs.columns:    
            print(f"✓ 从 adata.obs['{pert_embedding_col}'] 读取扰动embedding")    
            pert_embeddings = data_module.adata.obs[pert_embedding_col].values    
            pert_names = data_module.adata.obs[data_module.pert_col].values    
                
            # 按扰动名称分组并计算平均值    
            unique_perts = np.unique(pert_names)    
            pert_embedding_map = {}    
            for pert in unique_perts:    
                mask = pert_names == pert    
                if isinstance(pert_embeddings[0], np.ndarray):    
                    pert_embedding_map[pert] = torch.tensor(pert_embeddings[mask].mean(axis=0), dtype=torch.float32)    
                else:    
                    # 处理字符串格式的embedding    
                    print(f"⚠️ 扰动 '{pert}' 的embedding格式不支持，跳过")    
                    continue    
                
            data_module.pert_onehot_map = pert_embedding_map    
            pert_dim = next(iter(pert_embedding_map.values())).shape[0]    
            print(f"✓ 成功使用扰动embedding替换one-hot编码")    
            print(f"  - 维度: {pert_dim}")    
            print(f"  - 扰动数量: {len(pert_embedding_map)}")    
            return data_module    
            
        # ===== 方案 3: 从 obsm 自动检测 =====    
        embedding_keys = ['perturbation_embedding', 'pert_embedding', 'drug_embedding', 'drug_features', 'viral_embedding']    
        for key in embedding_keys:    
            if key in data_module.adata.obsm:    
                print(f"✓ 从 adata.obsm['{key}'] 读取扰动embedding")    
                pert_embeddings = data_module.adata.obsm[key]    
                pert_names = data_module.adata.obs[data_module.pert_col].values    
                    
                # 按扰动名称分组并计算平均值    
                unique_perts = np.unique(pert_names)    
                pert_embedding_map = {}    
                for pert in unique_perts:    
                    mask = pert_names == pert    
                    pert_embedding_map[pert] = torch.tensor(pert_embeddings[mask].mean(axis=0), dtype=torch.float32)    
                    
                data_module.pert_onehot_map = pert_embedding_map    
                pert_dim = pert_embeddings.shape[1]    
                print(f"✓ 成功使用扰动embedding替换one-hot编码")    
                print(f"  - 维度: {pert_dim}")    
                print(f"  - 扰动数量: {len(pert_embedding_map)}")    
                return data_module    
            
        print("⚠️ 未找到扰动embedding，使用原one-hot编码")    
        return data_module    
            
    except Exception as e:    
        print(f"❌ 加载扰动embedding时出错: {e}")    
        import traceback    
        traceback.print_exc()    
        print("⚠️ 将使用原one-hot编码")    
        return data_module


def run_tx_predict(args: ap.ArgumentParser):  
    import logging  
    import os  
    import sys  
  
    import anndata  
    import lightning.pytorch as pl  
    import numpy as np  
    import pandas as pd  
    import torch  
    import yaml  
  
    # Cell-eval for metrics computation  
    from cell_eval import MetricsEvaluator  
    from cell_eval.utils import split_anndata_on_celltype  
    from cell_load.data_modules import PerturbationDataModule  
    from tqdm import tqdm  
  
    logging.basicConfig(level=logging.INFO)  
    logger = logging.getLogger(__name__)  
  
    torch.multiprocessing.set_sharing_strategy("file_system")  
  
    def run_test_time_finetune(model, dataloader, ft_epochs, control_pert, device):  
        """  
        Perform test-time fine-tuning on only control cells.  
        """  
        model.train()  
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)  
  
        logger.info(f"Starting test-time fine-tuning for {ft_epochs} epoch(s) on control cells only.")  
        for epoch in range(ft_epochs):  
            epoch_losses = []  
            pbar = tqdm(dataloader, desc=f"Finetune epoch {epoch + 1}/{ft_epochs}", leave=True)  
            for batch in pbar:  
                # Check if this batch contains control cells  
                first_pert = (  
                    batch["pert_name"][0] if isinstance(batch["pert_name"], list) else batch["pert_name"][0].item()  
                )  
                if first_pert != control_pert:  
                    continue  
  
                # Move batch data to device  
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}  
  
                optimizer.zero_grad()  
                loss = model.training_step(batch, batch_idx=0, padded=False)  
                if loss is None:  
                    continue  
                loss.backward()  
                optimizer.step()  
                epoch_losses.append(loss.item())  
                pbar.set_postfix(loss=f"{loss.item():.4f}")  
  
            mean_loss = np.mean(epoch_losses) if epoch_losses else float("nan")  
            logger.info(f"Finetune epoch {epoch + 1}/{ft_epochs}, mean loss: {mean_loss}")  
        model.eval()  
  
    def load_config(cfg_path: str) -> dict:  
        """Load config from the YAML file that was dumped during training."""  
        if not os.path.exists(cfg_path):  
            raise FileNotFoundError(f"Could not find config file: {cfg_path}")  
        with open(cfg_path, "r") as f:  
            cfg = yaml.safe_load(f)  
        return cfg  
      

  
    # 1. Load the config  
    config_path = os.path.join(args.output_dir, "config.yaml")  
    cfg = load_config(config_path)  
    logger.info(f"Loaded config from {config_path}")  

    # 1.1 初始化wandb
    wandb_logger = None  
    if cfg.get("use_wandb", False):  
        try:  
            from lightning.pytorch.loggers import WandbLogger  
            
            # 确保 tags 是列表  
            tags = cfg["wandb"].get("tags", [])  
            if isinstance(tags, str):  
                tags = [tags]  
            tags = tags + ["prediction"]  
            
            wandb_logger = WandbLogger(  
                project=cfg["wandb"]["project"],  
                entity=cfg["wandb"]["entity"],  
                name=f"{cfg['name']}_predict",  
                tags=tags  
            )  
            logger.info("WandB logger initialized for prediction")  
        except Exception as e:  
            logger.warning(f"Failed to initialize WandB logger: {e}")
  
    # 2. Find run output directory & load data module  
    run_output_dir = os.path.join(cfg["output_dir"], cfg["name"])  
    data_module_path = os.path.join(run_output_dir, "data_module.torch")  
    if not os.path.exists(data_module_path):  
        raise FileNotFoundError(f"Could not find data module at {data_module_path}?")  
      
    # 1. 加载数据模块(不要立即 setup)  
    data_module = PerturbationDataModule.load_state(data_module_path)  
    logger.info("Loaded data module from %s", data_module_path)  
    
    # 2. 替换病毒 embedding(在 setup 之前)  

    if cfg.get("use_perturbation_embedding", False):  
        pert_embedding_col = cfg.get("pert_embedding_col", None)  
        data_module = load_and_replace_perturbation_embeddings(data_module, cfg, pert_embedding_col)  
    else:  
        print("ℹ️ 使用标准one-hot编码表示扰动")
    
    # 3. 现在才 setup,这样 DataLoader 会使用新的 embedding  
    data_module.setup(stage="test")  
    
    # 4. 获取 var_dims  
    var_dims = data_module.get_var_dims()  
    #logger.info(f"var_dims: {var_dims}")
  
    # Seed everything  
    pl.seed_everything(cfg["training"]["train_seed"])  
  
    # 3. Load the trained model  
    checkpoint_dir = os.path.join(run_output_dir, "checkpoints")  
    checkpoint_path = os.path.join(checkpoint_dir, args.checkpoint)  
    if not os.path.exists(checkpoint_path):  
        raise FileNotFoundError(  
            f"Could not find checkpoint at {checkpoint_path}.\nSpecify a correct checkpoint filename with --checkpoint."  
        )  
    logger.info("Loading model from %s", checkpoint_path)  
  
    # Determine model class and load  
    model_class_name = cfg["model"]["name"]  
    model_kwargs = cfg["model"]["kwargs"]  
  
    # Import the correct model class  
    if model_class_name.lower() == "embedsum":  
        from ...tx.models.embed_sum import EmbedSumPerturbationModel  
        ModelClass = EmbedSumPerturbationModel  
    elif model_class_name.lower() == "old_neuralot":  
        from ...tx.models.old_neural_ot import OldNeuralOTPerturbationModel  
        ModelClass = OldNeuralOTPerturbationModel  
    elif model_class_name.lower() in ["neuralot", "pertsets", "state"]:  
        from ...tx.models.state_transition import StateTransitionPerturbationModel  
        ModelClass = StateTransitionPerturbationModel  
    elif model_class_name.lower() in ["globalsimplesum", "perturb_mean"]:  
        from ...tx.models.perturb_mean import PerturbMeanPerturbationModel  
        ModelClass = PerturbMeanPerturbationModel  
    elif model_class_name.lower() in ["celltypemean", "context_mean"]:  
        from ...tx.models.context_mean import ContextMeanPerturbationModel  
        ModelClass = ContextMeanPerturbationModel  
    elif model_class_name.lower() == "decoder_only":  
        from ...tx.models.decoder_only import DecoderOnlyPerturbationModel  
        ModelClass = DecoderOnlyPerturbationModel  
    else:  
        raise ValueError(f"Unknown model class: {model_class_name}")  
  
    model_init_kwargs = {  
        "input_dim": var_dims["input_dim"],  
        "hidden_dim": model_kwargs["hidden_dim"],  
        "gene_dim": var_dims["gene_dim"],  
        "hvg_dim": var_dims["hvg_dim"],  
        "output_dim": var_dims["output_dim"],  
        "pert_dim": var_dims["pert_dim"],  
        "embed_key": cfg["data"]["kwargs"]["embed_key"],           # 添加这一行  
        "output_space": cfg["data"]["kwargs"]["output_space"],     # 添加这一行  
        "basal_mapping_strategy": cfg["data"]["kwargs"]["basal_mapping_strategy"],  # 添加这一行  
        **model_kwargs,  
    }
    #model = ModelClass.load_from_checkpoint(checkpoint_path, **model_init_kwargs)  
    #model.eval()  
    #logger.info("Model loaded successfully.")


    # 在模型加载部分，替换类似以下的错误逻辑：

    # ❌ 错误示例（可能导致问题）：
    # model.transformer_backbone = base_model  # 这会覆盖PeftModel！

    # ✅ 正确修复：确保PeftModel持久化

    def load_model_with_lora_from_checkpoint(ModelClass, checkpoint_path, model_init_kwargs, logger):
        """
        从checkpoint加载模型并应用LoRA权重 - 修复版
        修复了PeftModel包装丢失的问题
        """
        from peft import LoraConfig, get_peft_model, PeftModel
        import torch
        
        # 1. 创建基础模型
        logger.info("Creating base model...")
        model = ModelClass(**model_init_kwargs)
        
        # 2. 加载checkpoint
        logger.info(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 3. 分离基础权重和LoRA权重
        base_state_dict = {}
        lora_state_dict = {}
        
        for key, value in checkpoint['state_dict'].items():
            if 'lora_' in key:
                lora_state_dict[key] = value
            else:
                base_state_dict[key] = value
        
        logger.info(f"Separated {len(base_state_dict)} base parameters and {len(lora_state_dict)} LoRA parameters")
        
        # 4. 加载基础权重
        missing, unexpected = model.load_state_dict(base_state_dict, strict=False)
        logger.info(f"Loaded base weights: {len(missing)} missing, {len(unexpected)} unexpected")
        
        # 5. 应用LoRA结构并加载LoRA权重
        lora_config = model_init_kwargs.get('lora', {})
        if lora_config.get('enable', False):
            logger.info("Applying LoRA structure...")
            
            # 创建PEFT配置
            peft_config = LoraConfig(
                r=lora_config['r'],
                lora_alpha=lora_config['alpha'],
                target_modules=lora_config.get('target', 'auto'),
                lora_dropout=lora_config['dropout'],
                bias=lora_config.get('bias', 'none'),
                task_type=lora_config.get('task_type', 'FEATURE_EXTRACTION'),
                modules_to_save=None,
            )
            
            # 关键：包装transformer_backbone
            model.transformer_backbone = get_peft_model(
                model.transformer_backbone, 
                peft_config
            )
            
            logger.info("✓ LoRA structure applied to transformer_backbone")
            
            # 6. 加载LoRA权重
            if lora_state_dict:
                adapted_lora_dict = {}
                for key, value in lora_state_dict.items():
                    new_key = key.replace('transformer_backbone.', 'base_model.model.')
                    adapted_lora_dict[new_key] = value
                
                load_result = model.transformer_backbone.load_state_dict(adapted_lora_dict, strict=False)
                logger.info(f"✓ Loaded {len(adapted_lora_dict)} LoRA parameters")
            
            # 7. 验证PeftModel包装
            if isinstance(model.transformer_backbone, PeftModel):
                logger.info("✓ CONFIRMED: transformer_backbone is properly wrapped with PeftModel")
            else:
                logger.error("✗ CRITICAL: transformer_backbone is not a PeftModel!")
                raise RuntimeError("LoRA model wrapping failed")
        
        # ✅ 8. 强制冻结基础模型参数（修复关键）
        logger.info("Freezing base model parameters...")
        for name, param in model.named_parameters():
            if 'lora_' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True  # 确保LoRA参数可训练
        
        # ✅ 9. 验证冻结状态
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        lora_params = sum(p.numel() for name, p in model.named_parameters() if 'lora_' in name and p.requires_grad)
        
        logger.info("\n=== 最终参数冻结验证 ===")
        logger.info(f"总参数: {total_params:,}")
        logger.info(f"可训练参数: {trainable_params:,} ({100*trainable_params/total_params:.4f}%)")
        logger.info(f"LoRA参数: {lora_params:,} ({100*lora_params/total_params:.4f}%)")
        logger.info(f"LoRA占比: {lora_params/total_params*100:.2f}%")
        
        if trainable_params > total_params * 0.1:  # 如果超过10%可训练
            logger.error("❌ 参数冻结失败，可训练参数比例过高！")
            # 列出所有可训练参数用于调试
            for name, param in model.named_parameters():
                if param.requires_grad:
                    logger.warning(f"可训练参数: {name}")
        else:
            logger.info("✅ 基础模型参数冻结成功")
        
        # 10. 设置为评估模式
        device = model_init_kwargs.get('device', 'cuda')
        model = model.to(device)
        model.eval()
        if hasattr(model.transformer_backbone, 'eval'):
            model.transformer_backbone.eval()
        
        logger.info("Model loaded successfully and ready for evaluation")
        return model
    
    # 使用自定义加载函数  
    model = load_model_with_lora_from_checkpoint(  
        ModelClass=ModelClass,  
        checkpoint_path=checkpoint_path,  
        model_init_kwargs=model_init_kwargs,  
        logger=logger  
    )  
    logger.info("Model loaded successfully.")


    # 最终验证
    final_lora_params = [name for name, param in model.named_parameters() if 'lora' in name.lower()]
    if final_lora_params:
        logger.info(f"✓ LoRA successfully enabled: {len(final_lora_params)} parameters")
    else:
        logger.warning("⚠ No LoRA parameters found - LoRA may not be enabled")

    logger.info("Model loaded successfully.")

    # 检查模型配置
    logger.info(f"Model LoRA config: {model_init_kwargs.get('lora', {})}")

    # 检查transformer骨干是否包含LoRA
    if hasattr(model, 'transformer_backbone'):
        transformer_type = type(model.transformer_backbone).__name__
        logger.info(f"Transformer backbone type: {transformer_type}")
        
        # 检查是否包含base_model（PeftModel的特征）
        if hasattr(model.transformer_backbone, 'base_model'):
            logger.info("✓ Transformer backbone is wrapped with PeftModel (LoRA enabled)")
        else:
            logger.warning("⚠ Transformer backbone is not wrapped with PeftModel")

    # 检查参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    if total_params > 0:
        logger.info(f"LoRA ratio: {trainable_params/total_params*100:.2f}%")
        
    # === 添加详细的参数分析 ===
    def analyze_parameters(model, logger):
        """安全分析模型参数，修复PEFT模型结构访问问题"""
        total_params = 0
        trainable_params = 0
        lora_params = 0
        
        logger.info("=== 详细参数分析 ===")
        
        # 遍历所有子模块
        for name, module in model.named_modules():
            # 跳过顶层模块，只分析关键组件
            if name == '' or name.startswith('transformer_backbone.'):
                continue
                
            # 只分析顶层组件
            if name in ['loss_fn', 'pert_encoder', 'basal_encoder', 
                    'transformer_backbone', 'project_out']:
                
                module_total = 0
                module_trainable = 0
                
                # 检查是否为PEFT包装模型
                if hasattr(module, 'base_model'):
                    # 安全获取基础模型
                    try:
                        if hasattr(module.base_model, 'model'):
                            # PEFT 0.7+ 版本结构
                            base_model = module.base_model.model
                        else:
                            # PEFT 0.6- 版本结构
                            base_model = module.base_model
                    except AttributeError:
                        logger.warning(f"⚠ 无法访问 {name}.base_model 结构")
                        base_model = module
                    
                    # 计算基础模型参数
                    for param in base_model.parameters():
                        module_total += param.numel()
                        if param.requires_grad:
                            module_trainable += param.numel()
                    
                    # 计算LoRA参数（差值部分）
                    for param in module.parameters():
                        if param.requires_grad:
                            # 排除基础模型已计算的参数
                            if param not in set(base_model.parameters()):
                                lora_params += param.numel()
                                module_trainable += param.numel()
                else:
                    # 普通模块直接计算
                    for param in module.parameters():
                        module_total += param.numel()
                        if param.requires_grad:
                            module_trainable += param.numel()
                
                total_params += module_total
                trainable_params += module_trainable
                
                # 输出模块统计
                if module_total > 0:
                    ratio = module_trainable / module_total * 100
                    logger.info(f"{name}:")
                    logger.info(f"  - 总参数: {module_total:,}")
                    logger.info(f"  - 可训练参数: {module_trainable:,}")
                    logger.info(f"  - 可训练比例: {ratio:.2f}%")
        
        # 计算全局统计
        lora_ratio = lora_params / total_params * 100 if total_params > 0 else 0
        
        logger.info("\n=== 全局参数统计 ===")
        logger.info(f"总参数: {total_params:,}")
        logger.info(f"可训练参数: {trainable_params:,}")
        logger.info(f"LoRA参数: {lora_params:,}")
        logger.info(f"LoRA占比: {lora_ratio:.2f}%")
        
        return total_params, trainable_params

    # 运行参数分析
    total_params, trainable_params = analyze_parameters(model, logger)
    
    # 检查基础模型参数是否被正确冻结
    def check_frozen_parameters(model, logger):
        """检查基础模型参数是否被正确冻结"""
        logger.info("=== 冻结参数检查 ===")
        
        base_model_trainable = 0
        lora_trainable = 0
        other_trainable = 0
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                if 'lora' in name.lower():
                    lora_trainable += param.numel()
                elif 'base_model.model' in name:
                    base_model_trainable += param.numel()
                    logger.warning(f"基础模型参数可训练: {name}")
                else:
                    other_trainable += param.numel()
        
        total_trainable = base_model_trainable + lora_trainable + other_trainable
        
        logger.info(f"基础模型可训练参数: {base_model_trainable:,} (应该为0)")
        logger.info(f"LoRA可训练参数: {lora_trainable:,}")
        logger.info(f"其他可训练参数: {other_trainable:,}")
        logger.info(f"总可训练参数: {total_trainable:,}")
        
        if base_model_trainable > 0:
            logger.error("❌ 基础模型参数未被正确冻结！")
            return False
        else:
            logger.info("✓ 基础模型参数正确冻结")
            return True
    
    # 运行冻结检查
    frozen_ok = check_frozen_parameters(model, logger)
    
    # 验证PeftModel
    def verify_peft_model(model, logger):
        """验证PeftModel是否正确应用"""
        try:
            from peft import PeftModel
            
            if hasattr(model, 'transformer_backbone'):
                backbone = model.transformer_backbone
                if isinstance(backbone, PeftModel):
                    logger.info("✓ 确认使用PeftModel")
                    # 获取可训练参数
                    trainable_params, all_params = backbone.get_nb_trainable_parameters()
                    logger.info(f"PeftModel训练参数: {trainable_params:,} / {all_params:,}")
                    
                    # 检查配置
                    if hasattr(backbone, 'peft_config'):
                        for key, config in backbone.peft_config.items():
                            logger.info(f"Peft配置[{key}]: {config}")
                    return True
                else:
                    logger.warning("⚠ transformer_backbone 不是 PeftModel 实例")
                    return False
            return False
        except Exception as e:
            logger.warning(f"PeftModel验证失败: {e}")
            return False
    
    # 运行Peft验证
    peft_verified = verify_peft_model(model, logger)
    
    # 最终状态总结
    logger.info("=== LoRA状态总结 ===")
    if frozen_ok and peft_verified and trainable_params < total_params * 0.1:  # 小于10%可训练
        logger.info("✓ LoRA配置正确 - 低秩适配器正常工作")
    else:
        logger.warning("⚠ LoRA可能未正确配置")
        if not frozen_ok:
            logger.warning("  - 基础模型参数未被冻结")
        if not peft_verified:
            logger.warning("  - 未检测到PeftModel")
        if trainable_params >= total_params * 0.1:
            logger.warning(f"  - 可训练参数比例过高: {trainable_params/total_params*100:.2f}%")


  
    # 4. Test-time fine-tuning if requested  
    data_module.batch_size = 1  
    if args.test_time_finetune > 0:  
        control_pert = data_module.get_control_pert()  
        if args.eval_train_data:  
            test_loader = data_module.train_dataloader(test=True)  
        else:  
            test_loader = data_module.test_dataloader()  
  
        run_test_time_finetune(  
            model, test_loader, args.test_time_finetune, control_pert, device=next(model.parameters()).device  
        )  
        logger.info("Test-time fine-tuning complete.")  
  
    # 5. Run inference on test set  
    data_module.setup(stage="test")  
    if args.eval_train_data:  
        test_loader = data_module.train_dataloader(test=True)  
    else:  
        test_loader = data_module.test_dataloader()  
  
    if test_loader is None:  
        logger.warning("No test dataloader found. Exiting.")  
        sys.exit(0)  
  
    num_cells = test_loader.batch_sampler.tot_num  
    output_dim = var_dims["output_dim"]  
    gene_dim = var_dims["gene_dim"]  
    hvg_dim = var_dims["hvg_dim"]  
  
    logger.info("Generating predictions on test set using manual loop...")  
    device = next(model.parameters()).device  
  
    final_preds = np.empty((num_cells, output_dim), dtype=np.float32)  
    final_reals = np.empty((num_cells, output_dim), dtype=np.float32)  
  
    store_raw_expression = (  
        data_module.embed_key is not None  
        and data_module.embed_key != "X_hvg"  
        and cfg["data"]["kwargs"]["output_space"] == "gene"  
    ) or (data_module.embed_key is not None and cfg["data"]["kwargs"]["output_space"] == "all")  
  
    final_X_hvg = None  
    final_pert_cell_counts_preds = None  
    if store_raw_expression:  
        # Preallocate matrices of shape (num_cells, gene_dim) for decoded predictions.  
        if cfg["data"]["kwargs"]["output_space"] == "gene":  
            final_X_hvg = np.empty((num_cells, hvg_dim), dtype=np.float32)  
            final_pert_cell_counts_preds = np.empty((num_cells, hvg_dim), dtype=np.float32)  
        if cfg["data"]["kwargs"]["output_space"] == "all":  
            final_X_hvg = np.empty((num_cells, gene_dim), dtype=np.float32)  
            final_pert_cell_counts_preds = np.empty((num_cells, gene_dim), dtype=np.float32)  
  
    current_idx = 0  
  
    # Initialize aggregation variables directly  
    all_pert_names = []  
    all_celltypes = []  
    all_gem_groups = []  
    all_pert_barcodes = []  
    all_ctrl_barcodes = []  

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Predicting", unit="batch")):
            # Move each tensor in the batch to the model's device
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            # Get predictions
            batch_preds = model.predict_step(batch, batch_idx, padded=False)

            # Extract metadata and data directly from batch_preds
            # Handle pert_name
            if isinstance(batch_preds["pert_name"], list):
                all_pert_names.extend(batch_preds["pert_name"])
            else:
                all_pert_names.append(batch_preds["pert_name"])

            if "pert_cell_barcode" in batch_preds:
                if isinstance(batch_preds["pert_cell_barcode"], list):
                    all_pert_barcodes.extend(batch_preds["pert_cell_barcode"])
                    all_ctrl_barcodes.extend(batch_preds["ctrl_cell_barcode"])
                else:
                    all_pert_barcodes.append(batch_preds["pert_cell_barcode"])
                    all_ctrl_barcodes.append(batch_preds["ctrl_cell_barcode"])

            # Handle celltype_name
            if isinstance(batch_preds["celltype_name"], list):
                all_celltypes.extend(batch_preds["celltype_name"])
            else:
                all_celltypes.append(batch_preds["celltype_name"])

            # Handle gem_group
            if isinstance(batch_preds["batch"], list):
                all_gem_groups.extend([str(x) for x in batch_preds["batch"]])
            elif isinstance(batch_preds["batch"], torch.Tensor):
                all_gem_groups.extend([str(x) for x in batch_preds["batch"].cpu().numpy()])
            else:
                all_gem_groups.append(str(batch_preds["batch"]))

            batch_pred_np = batch_preds["preds"].cpu().numpy().astype(np.float32)
            batch_real_np = batch_preds["pert_cell_emb"].cpu().numpy().astype(np.float32)
            batch_size = batch_pred_np.shape[0]
            final_preds[current_idx : current_idx + batch_size, :] = batch_pred_np
            final_reals[current_idx : current_idx + batch_size, :] = batch_real_np
            current_idx += batch_size

            # Handle X_hvg for HVG space ground truth
            if final_X_hvg is not None:
                batch_real_gene_np = batch_preds["pert_cell_counts"].cpu().numpy().astype(np.float32)
                final_X_hvg[current_idx - batch_size : current_idx, :] = batch_real_gene_np

            # Handle decoded gene predictions if available
            if final_pert_cell_counts_preds is not None:
                batch_gene_pred_np = batch_preds["pert_cell_counts_preds"].cpu().numpy().astype(np.float32)
                final_pert_cell_counts_preds[current_idx - batch_size : current_idx, :] = batch_gene_pred_np

    logger.info("Creating anndatas from predictions from manual loop...")

    # Build pandas DataFrame for obs and var
    df_dict = {
        data_module.pert_col: all_pert_names,
        data_module.cell_type_key: all_celltypes,
        data_module.batch_col: all_gem_groups,
    }

    if len(all_pert_barcodes) > 0:
        df_dict["pert_cell_barcode"] = all_pert_barcodes
        df_dict["ctrl_cell_barcode"] = all_ctrl_barcodes

    obs = pd.DataFrame(df_dict)

    gene_names = var_dims["gene_names"]
    var = pd.DataFrame({"gene_names": gene_names})

    if final_X_hvg is not None:
        if len(gene_names) != final_pert_cell_counts_preds.shape[1]:
            gene_names = np.load(
                "/large_storage/ctc/userspace/aadduri/datasets/tahoe_19k_to_2k_names.npy", allow_pickle=True
            )
            var = pd.DataFrame({"gene_names": gene_names})

        # Create adata for predictions - using the decoded gene expression values
        adata_pred = anndata.AnnData(X=final_pert_cell_counts_preds, obs=obs, var=var)
        # Create adata for real - using the true gene expression values
        adata_real = anndata.AnnData(X=final_X_hvg, obs=obs, var=var)

        # add the embedding predictions
        adata_pred.obsm[data_module.embed_key] = final_preds
        adata_real.obsm[data_module.embed_key] = final_reals
        logger.info(f"Added predicted embeddings to adata.obsm['{data_module.embed_key}']")
    else:
        # Create adata for predictions - model was trained on gene expression space already
        adata_pred = anndata.AnnData(X=final_preds, obs=obs)
        # Create adata for real - using the true gene expression values
        adata_real = anndata.AnnData(X=final_reals, obs=obs)

    # Optionally filter to perturbations seen in at least one training context
    if args.shared_only:
        try:
            shared_perts = data_module.get_shared_perturbations()
            if len(shared_perts) == 0:
                logger.warning("No shared perturbations between train and test; skipping filtering.")
            else:
                logger.info(
                    "Filtering to %d shared perturbations present in train ∩ test.",
                    len(shared_perts),
                )
                mask = adata_pred.obs[data_module.pert_col].isin(shared_perts)
                before_n = adata_pred.n_obs
                adata_pred = adata_pred[mask].copy()
                adata_real = adata_real[mask].copy()
                logger.info(
                    "Filtered cells: %d -> %d (kept only seen perturbations)",
                    before_n,
                    adata_pred.n_obs,
                )
        except Exception as e:
            logger.warning(
                "Failed to filter by shared perturbations (%s). Proceeding without filter.",
                str(e),
            )

    # Save the AnnData objects
    results_dir = os.path.join(args.output_dir, "eval_" + os.path.basename(args.checkpoint))
    os.makedirs(results_dir, exist_ok=True)
    adata_pred_path = os.path.join(results_dir, "adata_pred.h5ad")
    adata_real_path = os.path.join(results_dir, "adata_real.h5ad")

    adata_pred.write_h5ad(adata_pred_path)
    adata_real.write_h5ad(adata_real_path)

    logger.info(f"Saved adata_pred to {adata_pred_path}")
    logger.info(f"Saved adata_real to {adata_real_path}")

    if not args.predict_only:
        # 6. Compute metrics using cell-eval
        logger.info("Computing metrics using cell-eval...")

        control_pert = data_module.get_control_pert()

        ct_split_real = split_anndata_on_celltype(adata=adata_real, celltype_col=data_module.cell_type_key)
        ct_split_pred = split_anndata_on_celltype(adata=adata_pred, celltype_col=data_module.cell_type_key)

        assert len(ct_split_real) == len(ct_split_pred), (
            f"Number of celltypes in real and pred anndata must match: {len(ct_split_real)} != {len(ct_split_pred)}"
        )

        pdex_kwargs = dict(exp_post_agg=True, is_log1p=True)
        for ct in ct_split_real.keys():
            real_ct = ct_split_real[ct]
            pred_ct = ct_split_pred[ct]

            evaluator = MetricsEvaluator(
                adata_pred=pred_ct,
                adata_real=real_ct,
                control_pert=control_pert,
                pert_col=data_module.pert_col,
                outdir=results_dir,
                prefix=ct,
                pdex_kwargs=pdex_kwargs,
                batch_size=2048,
            )

            evaluator.compute(
                profile=args.profile,
                metric_configs={
                    "discrimination_score": {
                        "embed_key": data_module.embed_key,
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {},
                    "pearson_edistance": {
                        "embed_key": data_module.embed_key,
                        "n_jobs": -1,  # set to all available cores
                    }
                    if data_module.embed_key and data_module.embed_key != "X_hvg"
                    else {
                        "n_jobs": -1,
                    },
                }
                if data_module.embed_key and data_module.embed_key != "X_hvg"
                else {},
                skip_metrics=["pearson_edistance", "clustering_agreement"],
            )
            
            # 在 evaluator.compute() 之后添加  
            if wandb_logger is not None:  
                # 读取生成的 CSV 文件  
                results_csv = os.path.join(results_dir, f"{ct}_results.csv")  
                if os.path.exists(results_csv):  
                    df = pd.read_csv(results_csv)  
                    # 上传为表格  
                    wandb_logger.experiment.log({  
                        f"{ct}_prediction_metrics": wandb.Table(dataframe=df)  
                    })  
                    
                    # 记录单个指标  
                    for _, row in df.iterrows():  
                        pert_name = row['perturbation']  
                        wandb_logger.experiment.log({  
                            f"{ct}/{pert_name}/pearson_delta": row.get('pearson_delta', 0),  
                            f"{ct}/{pert_name}/mse": row.get('mse', 0),  
                            f"{ct}/{pert_name}/mae": row.get('mae', 0),  
                        })  
                
                # 读取聚合指标  
                agg_results_csv = os.path.join(results_dir, f"{ct}_agg_results.csv")  
                if os.path.exists(agg_results_csv):  
                    agg_df = pd.read_csv(agg_results_csv)  
                    wandb_logger.experiment.log({  
                        f"{ct}_aggregate_metrics": wandb.Table(dataframe=agg_df)  
                    })  
            
        if wandb_logger is not None:  
            wandb_logger.experiment.finish()  
            logger.info("WandB logging completed")
