from .cnn import TimeSeriesCNNRegression
from .bilstm import AdvancedBiLSTMRegression
from .transformer import TimeSeriesTransformer
from .transformer_GeLU import TimeSeriesTransformer as TimeSeriesTransformerGeLU
from .transformer_aligned import AlignedTimeSeriesTransformer
from .transformer_stance import StanceExtractTransformer

def get_model(model_name: str, **kwargs):
    """
    モデル名とハイパーパラメータからモデルインスタンスを生成するファクトリ関数
    """
    model_name = model_name.lower()
    if model_name == 'cnn':
        return TimeSeriesCNNRegression(**kwargs)
    elif model_name == 'bilstm':
        return AdvancedBiLSTMRegression(**kwargs)
    elif model_name == 'transformer':
        return TimeSeriesTransformer(**kwargs)
    elif model_name == 'transformer_gelu':
        return TimeSeriesTransformerGeLU(**kwargs)
    elif model_name == 'hybrid_grf':
        from .hybrid_grf import HybridGRFModel
        return HybridGRFModel(**kwargs)
    elif model_name == 'hybrid_edge':
        from .hybrid_edge_conv import HybridEdgeConvModel
        return HybridEdgeConvModel(**kwargs)
    elif model_name == 'hybrid_gat':
        from .hybrid_gat_conv import HybridGATConvModel
        return HybridGATConvModel(**kwargs)
    elif model_name == 'hybrid_gcn_res':
        from .hybrid_gcn_residual import HybridGCNResidualModel
        return HybridGCNResidualModel(**kwargs)
    elif model_name == 'hybrid_gcn_edge_parallel':
        from .hybrid_gcn_edge_parallel import HybridGCNEdgeParallelModel
        return HybridGCNEdgeParallelModel(**kwargs)
    elif model_name == 'transformer_aligned':
        return AlignedTimeSeriesTransformer(**kwargs)
    elif model_name == 'hybrid_grf_aligned':
        from .hybrid_grf_aligned import HybridGRFAlignedModel
        return HybridGRFAlignedModel(**kwargs)
    elif model_name == 'hybrid_edge_aligned':
        from .hybrid_edge_aligned import HybridEdgeConvAlignedModel
        return HybridEdgeConvAlignedModel(**kwargs)
    elif model_name == 'hybrid_edge_c':
        from .hybrid_edge_c import HybridEdgeConvModelC
        return HybridEdgeConvModelC(**kwargs)
    elif model_name == 'hybrid_edge_d':
        from .hybrid_edge_d import HybridEdgeConvModelD
        return HybridEdgeConvModelD(**kwargs)
    elif model_name == 'hybrid_grf_no_coords':
        from .hybrid_grf_no_coords import HybridGRFNoCoordsModel
        return HybridGRFNoCoordsModel(**kwargs)
    elif model_name == 'hybrid_edge_no_coords':
        from .hybrid_edge_no_coords import HybridEdgeNoCoordsModel
        return HybridEdgeNoCoordsModel(**kwargs)
    elif model_name == 'transformer_stance':
        return StanceExtractTransformer(**kwargs)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Supported models are: cnn, bilstm, transformer, transformer_gelu, transformer_aligned, hybrid_grf, hybrid_edge, hybrid_gat, hybrid_gcn_res, hybrid_gcn_edge_parallel, hybrid_grf_aligned, hybrid_edge_aligned, hybrid_edge_c, hybrid_edge_d, hybrid_grf_no_coords, hybrid_edge_no_coords, transformer_stance.")
