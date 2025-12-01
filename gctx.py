import anndata as ad
import pandas as pd
import h5py
import numpy as np
import gc
import logging
import os
import time
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

# ---------- 配置日志 ----------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join("/home/dongguolin/statev1/gctx/", "processing.log"))
    ]
)
logger = logging.getLogger(__name__)

# ---------- 参数配置 ----------
GCTX_TRT_CP = "/home/dongguolin/statev1/gctx/level3_beta_trt_cp_n1805898x12328.gctx"
GCTX_CTL = "/home/dongguolin/statev1/gctx/level3_beta_ctl_n188708x12328.gctx"
INST_INFO = "/home/dongguolin/statev1/L2000/filter/ctl-cp.txt"
GENE_INFO = "/home/dongguolin/statev1/gctx/geneinfo_beta.txt"
OUTPUT_DIR = "/home/dongguolin/statev1/gctx/chunk_smiles_merged/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 性能参数
CHUNK_SIZE = 200000
MAX_SAMPLES_PER_FILE = 200000

# RDKit特征维度（合并后）
PHYS_DIM = 55
FP_DIM = 881
FEATURE_DIM = PHYS_DIM + FP_DIM  # = 936维

# ---------- SMILES特征提取函数 ----------
def get_55_descriptors():
    """完全兼容的55维理化性质"""
    return [
        # 分子组成 (10)
        lambda m: Descriptors.MolWt(m),
        lambda m: Descriptors.ExactMolWt(m),
        lambda m: m.GetNumHeavyAtoms(),
        lambda m: m.GetNumAtoms(),
        lambda m: Lipinski.NumHeteroatoms(m),
        lambda m: Descriptors.NumValenceElectrons(m),
        lambda m: Descriptors.NumRadicalElectrons(m),
        lambda m: Lipinski.NumAromaticRings(m),
        lambda m: m.GetNumHeavyAtoms() / max(1, m.GetNumAtoms()),
        lambda m: Lipinski.NumHeteroatoms(m) / max(1, m.GetNumHeavyAtoms()),
        
        # 电荷性质 (6)
        lambda m: Descriptors.FpDensityMorgan1(m),
        lambda m: Descriptors.FpDensityMorgan2(m),
        lambda m: Descriptors.FpDensityMorgan3(m),
        lambda m: Descriptors.MolLogP(m),
        lambda m: Descriptors.MolMR(m),
        lambda m: Descriptors.MolLogP(m) / max(1, Descriptors.MolWt(m)),
        
        # 氢键 (4)
        lambda m: Lipinski.NumHDonors(m),
        lambda m: Lipinski.NumHAcceptors(m),
        lambda m: Lipinski.NHOHCount(m),
        lambda m: Lipinski.NOCount(m),
        
        # 环系统 (8)
        lambda m: Lipinski.RingCount(m),
        lambda m: Lipinski.NumAromaticRings(m),
        lambda m: Lipinski.NumSaturatedRings(m),
        lambda m: Lipinski.NumAliphaticRings(m),
        lambda m: Lipinski.NumAromaticCarbocycles(m),
        lambda m: Lipinski.NumHeterocycles(m),
        lambda m: Lipinski.NumAromaticCarbocycles(m),
        lambda m: Lipinski.NumAromaticHeterocycles(m),
        
        # 拓扑性质 (9)
        lambda m: Descriptors.TPSA(m),
        lambda m: Lipinski.FractionCSP3(m),
        lambda m: Descriptors.BalabanJ(m),
        lambda m: Descriptors.HallKierAlpha(m),
        lambda m: Descriptors.Ipc(m),
        lambda m: Descriptors.BertzCT(m),
        lambda m: Descriptors.Kappa1(m),
        lambda m: Descriptors.Kappa2(m),
        lambda m: Descriptors.Kappa3(m),
        
        # 脂水分配 (3)
        lambda m: Descriptors.MolLogP(m),
        lambda m: Descriptors.MolMR(m),
        lambda m: Descriptors.MolLogP(m) / max(1, Descriptors.MolWt(m)),
        
        # 表面积与体积 (5)
        lambda m: Descriptors.LabuteASA(m),
        lambda m: Descriptors.MaxAbsPartialCharge(m),
        lambda m: Descriptors.MaxPartialCharge(m),
        lambda m: Descriptors.MinPartialCharge(m),
        lambda m: Descriptors.HeavyAtomMolWt(m),
        
        # 其他 (10)
        lambda m: Lipinski.NumRotatableBonds(m),
        lambda m: rdMolDescriptors.CalcNumAmideBonds(m),
        lambda m: rdMolDescriptors.CalcNumSpiroAtoms(m),
        lambda m: rdMolDescriptors.CalcNumBridgeheadAtoms(m),
        lambda m: len(Chem.GetSymmSSSR(m)),
        lambda m: Lipinski.NumHeterocycles(m),
        lambda m: Lipinski.NumAliphaticCarbocycles(m),
        lambda m: Lipinski.NumAliphaticHeterocycles(m),
        lambda m: Lipinski.NumSaturatedCarbocycles(m),
        lambda m: Lipinski.NumSaturatedHeterocycles(m),
    ]

@lru_cache(maxsize=100000)
def compute_smiles_features(smiles):
    """计算SMILES特征（带缓存）"""
    if pd.isna(smiles) or smiles.strip() == "":
        return None
    
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # 55维理化性质
        phys_props = np.zeros(PHYS_DIM, dtype=np.float32)
        descriptor_functions = get_55_descriptors()
        
        for i, desc_func in enumerate(descriptor_functions):
            try:
                phys_props[i] = desc_func(mol)
            except Exception:
                phys_props[i] = np.nan
        
        # 881维指纹
        # 1. Morgan指纹 (400维)
        morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=400)
        morgan_fp = morgan_gen.GetFingerprint(mol)
        
        # 2. MACCS指纹 (166维)
        maccs_fp = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
        
        # 3. 原子对指纹 (200维)
        ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=200)
        atompair_fp = ap_gen.GetFingerprint(mol)
        
        # 4. 拓扑扭转指纹 (115维)
        tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=115)
        tt_fp = tt_gen.GetFingerprint(mol)
        
        # 转换为numpy数组并拼接
        fp_arrays = []
        
        morgan_arr = np.zeros(400, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(morgan_fp, morgan_arr)
        fp_arrays.append(morgan_arr)
        
        maccs_arr = np.zeros(167, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(maccs_fp, maccs_arr)
        fp_arrays.append(maccs_arr[1:])  # 去掉第0位
        
        atompair_arr = np.zeros(200, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(atompair_fp, atompair_arr)
        fp_arrays.append(atompair_arr)
        
        tt_arr = np.zeros(115, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(tt_fp, tt_arr)
        fp_arrays.append(tt_arr)
        
        fp_array = np.concatenate(fp_arrays)
        
        # 合并理化性质和指纹
        combined_features = np.concatenate([phys_props, fp_array.astype(np.float32)])
        
        return combined_features
        
    except Exception as e:
        logger.warning(f"SMILES处理失败: {smiles[:50]}... - {e}")
        return None

def add_smiles_features_to_obs(obs_chunk):
    """为obs_chunk添加SMILES特征（合并版），处理对照组"""
    n_samples = len(obs_chunk)
    
    # 预分配合并后的特征数组
    features_matrix = np.zeros((n_samples, FEATURE_DIM), dtype=np.float32)
    valid_mask = np.ones(n_samples, dtype=bool)
    
    # 计算特征
    for i, (idx, row) in enumerate(obs_chunk.iterrows()):
        pert_type = row['pert_type']
        smiles = row['smiles']
        
        # 对照组：使用零向量
        if pert_type == 'ctl_vehicle':
            features_matrix[i] = np.zeros(FEATURE_DIM, dtype=np.float32)
            valid_mask[i] = True
            continue
            
        # 药物组：计算SMILES特征
        if pd.isna(smiles) or smiles.strip() == "":
            valid_mask[i] = False
            continue
            
        features = compute_smiles_features(smiles)
        if features is not None:
            features_matrix[i] = features
        else:
            valid_mask[i] = False
    
    # 过滤无效样本（只过滤药物组中无效的）
    if not valid_mask.all():
        n_invalid = n_samples - valid_mask.sum()
        logger.warning(f"  过滤 {n_invalid} 个无效SMILES样本")
        obs_chunk = obs_chunk[valid_mask].copy()
        features_matrix = features_matrix[valid_mask]
    
    return obs_chunk, features_matrix

# ---------- 主处理逻辑 ----------
def main():
    start_time = time.time()
    
    try:
        logger.info("=" * 80)
        logger.info(f"开始处理：双GCTX文件 + SMILES筛选 + 合并特征({FEATURE_DIM}维)")
        logger.info("=" * 80)
        
        # 1. 加载基因信息
        logger.info("【步骤1/7】加载基因信息...")
        var = load_gene_info(GENE_INFO)
        logger.info(f"✓ 基因总数: {len(var)}")
        
        # 2. 读取GCTX结构
        logger.info("【步骤2/7】读取GCTX文件结构...")
        sample_mappings = load_gctx_structures()
        logger.info(f"✓ 总样本数: {len(sample_mappings['all_samples']):,}")
        
        # 3. 筛选样本（SMILES非空 + 单位过滤）
        logger.info("【步骤3/7】筛选样本（SMILES存在 + 剂量单位uM）...")
        obs_final, sample_stats = filter_samples(INST_INFO, sample_mappings['all_samples'])
        log_sample_stats(sample_stats)
        
        # 4. 统一categories
        logger.info("【步骤4/7】统一分类列categories...")
        obs_final = unify_categories(obs_final)
        logger.info(f"✓ 最终样本数: {len(obs_final):,}")
        
        # 5. 分离样本组
        logger.info("【步骤5/7】分离样本组...")
        ctl_samples, drug_samples = split_sample_groups(obs_final)
        logger.info(f"✓ 对照组: {len(ctl_samples):,}, 药物组: {len(drug_samples):,}")
        
        # 6. 分块处理并保存h5ad
        logger.info(f"【步骤6/7】开始分块处理并保存h5ad（合并{FEATURE_DIM}维特征）...")
        with h5py.File(GCTX_TRT_CP, 'r') as f_trt, h5py.File(GCTX_CTL, 'r') as f_ctl:
            data_trt = f_trt['0']['DATA']['0']['matrix']
            data_ctl = f_ctl['0']['DATA']['0']['matrix']
            
            all_files = process_samples_in_chunks_with_features(
                obs_final, ctl_samples, drug_samples, var, sample_mappings,
                data_trt, data_ctl
            )
        
        # 7. 生成元数据
        logger.info("【步骤7/7】生成元数据...")
        generate_metadata(all_files, obs_final)
        
        # 8. 完成报告
        report_completion(start_time, all_files, obs_final)
        
    except Exception as e:
        logger.error(f"处理失败: {str(e)}", exc_info=True)
        raise

# ---------- 功能函数定义 ----------
def load_gene_info(gene_file):
    """加载基因信息"""
    geneinfo = pd.read_csv(gene_file, sep='\t')
    var = geneinfo[['gene_id', 'gene_symbol']].copy()
    var['gene_id'] = var['gene_id'].astype(str)
    var = var.set_index('gene_id')
    var['gene_name'] = var.index.astype(str)
    return var

def load_gctx_structures():
    """加载两个GCTX文件结构"""
    with h5py.File(GCTX_TRT_CP, 'r') as f:
        samples1 = np.char.decode(f['0']['META']['COL']['id'][:], 'utf-8').tolist()
        genes1 = np.char.decode(f['0']['META']['ROW']['id'][:], 'utf-8').tolist()
    
    with h5py.File(GCTX_CTL, 'r') as f:
        samples2 = np.char.decode(f['0']['META']['COL']['id'][:], 'utf-8').tolist()
        genes2 = np.char.decode(f['0']['META']['ROW']['id'][:], 'utf-8').tolist()
    
    if genes1 != genes2:
        raise ValueError("两个GCTX文件的基因列表不一致！")
    
    idx_map1 = {sid: i for i, sid in enumerate(samples1)}
    idx_map2 = {sid: i for i, sid in enumerate(samples2)}
    file_map = {**{sid: 1 for sid in samples1}, **{sid: 2 for sid in samples2}}
    
    return {
        'all_samples': samples1 + samples2,
        'sample_idx_map1': idx_map1,
        'sample_idx_map2': idx_map2,
        'sample_file_map': file_map,
        'n_genes': len(genes1)
    }

def filter_samples(inst_file, gctx_samples):
    """筛选样本（SMILES存在 + 剂量单位uM）"""
    obs_full = pd.read_csv(inst_file, sep='\t', index_col='sample_id', low_memory=False)
    obs_full = obs_full[~obs_full.index.duplicated(keep='first')]
    
    # 只保留GCTX中存在的样本
    obs_target = obs_full[obs_full.index.isin(gctx_samples)].copy()
    
    # 保留ctl_vehicle和trt_cp
    obs_target = obs_target[obs_target['pert_type'].isin(['ctl_vehicle', 'trt_cp'])].copy()
    obs_target = obs_target.reindex(gctx_samples)
    obs_target = obs_target.dropna(subset=['pert_type'])
    
    # 分组处理
    ctl_samples = obs_target[obs_target['pert_type'] == 'ctl_vehicle'].copy()
    trt_all = obs_target[obs_target['pert_type'] == 'trt_cp'].copy()
    
    stats = {
        'initial': len(obs_target),
        'ctl': len(ctl_samples),
        'trt_before': len(trt_all)
    }
    
    # 药物组筛选：SMILES非空 + 单位uM
    if len(trt_all) > 0:
        # 单位筛选（统一为uM）
        valid_units = ['um', 'μm', 'uM']
        trt_filtered = trt_all[
            trt_all['pert_dose_unit'].notna() & 
            trt_all['pert_dose_unit'].isin(valid_units)
        ].copy()
        stats['trt_after_unit'] = len(trt_filtered)
        
        # SMILES非空筛选
        trt_final = trt_filtered[
            trt_filtered['smiles'].notna() &  # ← 修正了变量名
            (trt_filtered['smiles'].str.strip() != '')
        ].copy()
        stats['trt_final'] = len(trt_final)
        
        # 统一单位显示为uM
        trt_final.loc[:, 'pert_dose_unit'] = 'uM'
    else:
        trt_final = pd.DataFrame()
        stats['trt_after_unit'] = 0
        stats['trt_final'] = 0
    
    # 合并对照组和药物组
    obs_final = pd.concat([ctl_samples, trt_final])
    
    # 为对照组添加空的SMILES和CID列（如果缺失）
    if 'smiles' not in obs_final.columns:
        obs_final['smiles'] = np.nan
    if 'cid' not in obs_final.columns:
        obs_final['cid'] = np.nan
    
    # 确保对照组的SMILES和CID为空
    obs_final.loc[obs_final['pert_type'] == 'ctl_vehicle', 'smiles'] = np.nan
    obs_final.loc[obs_final['pert_type'] == 'ctl_vehicle', 'cid'] = np.nan
    
    return obs_final, stats

def log_sample_stats(stats):
    """记录样本统计"""
    logger.info(f"✓ 初始匹配: {stats['initial']:,}")
    logger.info(f"✓ 对照组(ctl_vehicle): {stats['ctl']:,}")
    logger.info(f"✓ 药物组(trt_cp):")
    logger.info(f"  - 初始: {stats['trt_before']:,}")
    logger.info(f"  - 单位过滤后: {stats['trt_after_unit']:,}")
    logger.info(f"  - SMILES非空筛选后: {stats['trt_final']:,}")

def unify_categories(obs):
    """统一分类列categories"""
    # 统一剂量单位为uM
    obs['drugname_drugconc'] = obs.apply(
        lambda row: "DMSO|0|uM" if row['pert_type'] == 'ctl_vehicle' 
        else f"{row.get('cmap_name', 'Unknown')}|{row.get('pert_dose', 0)}|uM", 
        axis=1
    )
    
    # 设置pert_type为分类类型
    if 'pert_type' in obs.columns:
        all_categories = sorted(obs['pert_type'].dropna().unique().tolist())
        obs['pert_type'] = pd.Categorical(obs['pert_type'], categories=all_categories)
    
    # 确保SMILES为字符串类型
    if 'smiles' in obs.columns:
        obs['smiles'] = obs['smiles'].astype(str)
    
    return obs

def split_sample_groups(obs):
    """分离样本组"""
    ctl_samples = obs[obs['pert_type'] == 'ctl_vehicle'].index.tolist()
    drug_samples = obs[obs['pert_type'] == 'trt_cp'].index.tolist()
    return ctl_samples, drug_samples

def process_samples_in_chunks_with_features(obs, ctl_samples, drug_samples, var, mappings, data_trt, data_ctl):
    """分块处理并添加SMILES特征（合并版）"""
    all_files = {}
    
    for group_name, group_samples in [('ctl_vehicle', ctl_samples), ('trt_cp', drug_samples)]:
        if not group_samples:
            logger.warning(f"跳过空组: {group_name}")
            continue
        
        logger.info(f"\n{'='*70}")
        logger.info(f"处理 {group_name.upper()} ({len(group_samples):,} 样本)")
        logger.info(f"{'='*70}")
        
        n_chunks = (len(group_samples) - 1) // MAX_SAMPLES_PER_FILE + 1
        file_list = []
        
        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * MAX_SAMPLES_PER_FILE
            end_idx = min((chunk_idx + 1) * MAX_SAMPLES_PER_FILE, len(group_samples))
            file_samples = group_samples[start_idx:end_idx]
            
            logger.info(f"\n【Chunk {chunk_idx+1}/{n_chunks}】样本 {start_idx}-{end_idx}")
            
            # 读取表达数据
            X_chunk = read_data_chunk_fast(
                file_samples, mappings, data_trt, data_ctl
            )
            
            # 获取obs chunk
            obs_chunk = obs.loc[file_samples].copy()
            
            # 为所有样本计算特征（对照组用零向量，药物组计算SMILES）
            logger.info(f"  计算特征({FEATURE_DIM}维)...")
            obs_chunk, features_matrix = add_smiles_features_to_obs(obs_chunk)
            
            # 如果过滤了样本，需要同步调整X_chunk
            if len(obs_chunk) != X_chunk.shape[0]:
                X_chunk = X_chunk[:len(obs_chunk)]  # 调整大小
            
            # 统一categories
            obs_chunk = unify_chunk_categories(obs_chunk, obs)
            
            # 创建AnnData
            adata = ad.AnnData(X=X_chunk, obs=obs_chunk, var=var, dtype=np.float32)
            
            # 添加特征到obsm
            adata.obsm['drug_features'] = features_matrix
            
            # 添加特征类型标记
            adata.obs['has_smiles_features'] = adata.obs['pert_type'] == 'trt_cp'
            
            logger.info(f"  ✓ AnnData创建成功: {adata.shape}")
            logger.info(f"  ✓ 特征维度: {FEATURE_DIM}")
            logger.info(f"  ✓ 对照组样本: {len(obs_chunk[obs_chunk['pert_type'] == 'ctl_vehicle'])}")
            logger.info(f"  ✓ 药物组样本: {len(obs_chunk[obs_chunk['pert_type'] == 'trt_cp'])}")
            
            # 保存
            filename = f"{group_name}_chunk_{chunk_idx+1:03d}_{start_idx}_{end_idx}.h5ad"
            filepath = os.path.join(OUTPUT_DIR, filename)
            save_adata(adata, filepath)
            
            file_list.append(filepath)
            
            # 清理内存
            del X_chunk, obs_chunk, adata, features_matrix
            gc.collect()
        
        all_files[group_name] = file_list
    
    return all_files

def read_data_chunk_fast(sample_ids, mappings, data_trt, data_ctl):
    """高性能读取数据块"""
    n_genes = mappings['n_genes']
    X = np.zeros((len(sample_ids), n_genes), dtype=np.float32)
    
    log_interval = 10000
    
    for i, sid in enumerate(sample_ids):
        file_id = mappings['sample_file_map'][sid]
        if file_id == 1:
            idx = mappings['sample_idx_map1'][sid]
            X[i, :] = data_trt[idx, :]
        else:
            idx = mappings['sample_idx_map2'][sid]
            X[i, :] = data_ctl[idx, :]
        
        if i % log_interval == 0 and i > 0:
            logger.info(f"  读取进度: {i}/{len(sample_ids)}")
    
    logger.info(f"  读取完成: {len(sample_ids)}/{len(sample_ids)}")
    return X

def unify_chunk_categories(obs_chunk, global_obs):
    """统一chunk的categories"""
    if 'pert_type' in obs_chunk.columns:
        all_cats = sorted(global_obs['pert_type'].dropna().unique().tolist())
        obs_chunk['pert_type'] = pd.Categorical(obs_chunk['pert_type'], categories=all_cats)
    
    for col in obs_chunk.columns:
        if col not in ['pert_type', 'smiles', 'cid'] and obs_chunk[col].dtype == 'object':
            obs_chunk[col] = obs_chunk[col].astype(str)
    
    return obs_chunk

def save_adata(adata, filepath):
    """保存h5ad文件"""
    save_time = time.time()
    try:
        adata.write_h5ad(filepath, compression='gzip')
        logger.info(f"  ✓ 保存成功: {time.time() - save_time:.2f}s, 大小: {os.path.getsize(filepath)/(1024**3):.2f} GB")
    except Exception as e:
        logger.warning(f"  ✗ gzip失败: {e}")
        adata.write_h5ad(filepath, compression=None)
        logger.info(f"  ✓ 无压缩保存: {os.path.getsize(filepath)/(1024**3):.2f} GB")

def generate_metadata(all_files, obs):
    """生成元数据"""
    logger.info("\n生成元数据文件...")
    
    for group_name, file_list in all_files.items():
        list_path = os.path.join(OUTPUT_DIR, f"{group_name}_file_list.txt")
        with open(list_path, 'w') as f:
            f.write('\n'.join(file_list) + '\n')
        logger.info(f"  {group_name}_file_list.txt: {len(file_list)} 个文件")
    
    # 样本-文件映射
    sample_map = {}
    for group_name, group_samples in [('ctl_vehicle', obs[obs['pert_type'] == 'ctl_vehicle'].index.tolist()),
                                      ('trt_cp', obs[obs['pert_type'] == 'trt_cp'].index.tolist())]:
        n_chunks = (len(group_samples) - 1) // MAX_SAMPLES_PER_FILE + 1
        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * MAX_SAMPLES_PER_FILE
            end_idx = min((chunk_idx + 1) * MAX_SAMPLES_PER_FILE, len(group_samples))
            filename = f"{group_name}_chunk_{chunk_idx+1:03d}_{start_idx}_{end_idx}.h5ad"
            for sid in group_samples[start_idx:end_idx]:
                sample_map[sid] = filename
    
    pd.DataFrame.from_dict(sample_map, orient='index', columns=['filename']).to_csv(
        os.path.join(OUTPUT_DIR, "sample_mapping.csv")
    )
    logger.info("  sample_mapping.csv: 样本-文件映射")
    
    # 样本类型统计
    obs['pert_type'].value_counts().to_csv(
        os.path.join(OUTPUT_DIR, "sample_type_stats.csv"), header=['count']
    )
    logger.info("  sample_type_stats.csv: 样本类型统计")

def report_completion(start_time, all_files, obs):
    """完成报告"""
    total_time = time.time() - start_time
    
    logger.info("\n" + "="*60)
    logger.info("✓✓✓ 处理成功完成！✓✓✓")
    logger.info("="*60)
    logger.info(f"总耗时: {total_time/3600:.1f} 小时 ({total_time:.0f} 秒)")
    
    total_samples = 0
    for group_name, file_list in all_files.items():
        n_samples = len(obs[obs['pert_type'] == group_name])
        total_samples += n_samples
        logger.info(f"{group_name:12s}: {n_samples:,} 样本, {len(file_list):,} 个文件")
    
    logger.info(f"{'='*60}")
    logger.info(f"总计: {total_samples:,} 样本")
    logger.info(f"输出目录: {OUTPUT_DIR}")
    
    logger.info("\n" + "="*60)
    logger.info(f"SMILES特征已合并到.obsm['drug_features'] ({FEATURE_DIM}维)")
    logger.info("对照组使用零向量，药物组使用真实SMILES特征")
    logger.info("="*60)

# ---------- 程序入口 ----------
if __name__ == '__main__':
    main()