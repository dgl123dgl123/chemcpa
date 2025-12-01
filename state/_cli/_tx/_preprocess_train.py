
import argparse as ap
import anndata as ad  
import scanpy as sc  
import pandas as pd

def add_arguments_preprocess_train(parser: ap.ArgumentParser):  
    """Add arguments for the preprocess_train subcommand."""  
    parser.add_argument(  
        "--adata",  
        type=str,  
        required=True,  
        help="Path to input AnnData file (.h5ad)",  
    )  
    parser.add_argument(  
        "--output",  
        type=str,  
        required=True,  
        help="Path to output preprocessed AnnData file (.h5ad)",  
    )  
    parser.add_argument(  
        "--num_hvgs",  
        type=int,  
        required=True,  
        help="Number of highly variable genes to select",  
    )  
    # 在 --num_hvgs 参数后添加:  
    parser.add_argument(    
        "--sequence_col",  # 使用下划线而非连字符  
        type=str,    
        default=None,    
        help="Column name in obs containing perturbation sequences (optional)",    
    )    
    parser.add_argument(    
        "--dnabert_model_path",  # 使用下划线  
        type=str,    
        default=None,    
        help="Path to DNABERT-2 model for embedding generation (optional)",    
    )    
    parser.add_argument(    
        "--pooling",    
        type=str,    
        default="cls",    
        choices=["cls", "mean"],    
        help="Pooling strategy for DNABERT-2 embeddings (default: cls)",    
    )

def run_tx_preprocess_train(    
    adata_path: str,     
    output_path: str,     
    num_hvgs: int,  
    sequence_col: str = None,    
    dnabert_model_path: str = None,    
    pooling: str = "cls"    
):
    """  
    Preprocess training data by normalizing, log-transforming, and selecting highly variable genes.  
    Optionally generate viral embeddings from sequences in obs.  
  
    Args:  
        adata_path: Path to input AnnData file  
        output_path: Path to save preprocessed AnnData file  
        num_hvgs: Number of highly variable genes to select  
        sequence_col: Column name in obs containing viral sequences (optional)  
        dnabert_model_path: Path to DNABERT-2 model (optional)  
        pooling: Pooling strategy for embeddings ('cls' or 'mean')  
    """  
    import logging  
  
    import anndata as ad  
    import scanpy as sc  
  
    logger = logging.getLogger(__name__)  
  
    logger.info(f"Loading AnnData from {adata_path}")  
    adata = ad.read_h5ad(adata_path)  
  
    # ===== 原有的预处理步骤 =====  
    logger.info("Normalizing total counts per cell")  
    sc.pp.normalize_total(adata)  
  
    logger.info("Applying log1p transformation")  
    sc.pp.log1p(adata)  
  
    logger.info(f"Finding top {num_hvgs} highly variable genes")  
    sc.pp.highly_variable_genes(adata, n_top_genes=num_hvgs)  
  
    logger.info("Storing highly variable genes in .obsm['X_hvg']")  
    adata.obsm["X_hvg"] = adata[:, adata.var.highly_variable].X.toarray()  
  
    # ===== 新增:病毒embedding生成 =====  
    if sequence_col is not None and dnabert_model_path is not None:  
        logger.info(f"Generating viral embeddings from column '{sequence_col}'")  
          
        # 检查序列列是否存在  
        if sequence_col not in adata.obs.columns:  
            logger.warning(f"Column '{sequence_col}' not found in obs, skipping viral embedding generation")  
        else:  
            import torch  
            import numpy as np  
            from transformers import AutoTokenizer, AutoModel  
              
            # 加载DNABERT-2模型  
            logger.info(f"Loading DNABERT-2 model from {dnabert_model_path}")  
            # 在第105行左右  
            tokenizer = AutoTokenizer.from_pretrained(  
                dnabert_model_path,   
                trust_remote_code=True,  
                local_files_only=True  # 添加这个参数  
            )  
            
            # 在第106行左右  
            model = AutoModel.from_pretrained(  
                dnabert_model_path,   
                trust_remote_code=True,  
                local_files_only=True  # 添加这个参数  
            )
            model.eval()  
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
            model = model.to(device)  
            logger.info(f"Using device: {device}")  
              
            # 获取唯一序列  
            unique_sequences = adata.obs[sequence_col].dropna().unique()  
            logger.info(f"Found {len(unique_sequences)} unique viral sequences")  
              
            # 为每个唯一序列生成embedding  
            sequence_to_embedding = {}  
            for seq in unique_sequences:  
                if seq == '' or pd.isna(seq):  
                    continue  
                  
                with torch.no_grad():  
                    inputs = tokenizer(seq, return_tensors='pt', truncation=True, max_length=512)  
                    inputs = {k: v.to(device) for k, v in inputs.items()}  
                    outputs = model(**inputs)  
                      
                    if pooling == 'cls':  
                        embedding = outputs[0][0][0].cpu()  
                    else:  # mean pooling  
                        embedding = torch.mean(outputs[0][0], dim=0).cpu()  
                  
                sequence_to_embedding[seq] = embedding  
              
            logger.info(f"Generated embeddings for {len(sequence_to_embedding)} sequences")  
              
            # 为每个细胞分配embedding  
            viral_embeddings = []  
            for idx, row in adata.obs.iterrows():  
                seq = row[sequence_col]  
                if pd.notna(seq) and seq in sequence_to_embedding:  
                    viral_embeddings.append(sequence_to_embedding[seq].numpy())  
                else:  
                    # 对于没有序列的细胞,使用零向量  
                    emb_dim = next(iter(sequence_to_embedding.values())).shape[0]  
                    viral_embeddings.append(np.zeros(emb_dim))  
              
            # 存储到obsm  
            adata.obsm['perturbation_embedding'] = np.array(viral_embeddings)  
            logger.info(f"Stored perturbation embeddings in .obsm['perturbation_embedding'], shape: {adata.obsm['perturbation_embedding'].shape}")  
      
    elif sequence_col is not None or dnabert_model_path is not None:  
        logger.warning("Both --sequence-col and --dnabert-model-path must be provided for viral embedding generation")  
  
    # ===== 保存结果 =====  
    logger.info(f"Saving preprocessed data to {output_path}")  
    adata.write_h5ad(output_path)  
  
    logger.info(f"Preprocessing complete. Selected {adata.var.highly_variable.sum()} highly variable genes.")  
    if 'perturbation_embedding' in adata.obsm:  
        logger.info(f"Generated perturbation embeddings with dimension {adata.obsm['perturbation_embedding'].shape[1]}")