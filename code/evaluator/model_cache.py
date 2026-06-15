"""
ModelCache — Global Large Model Lazy Singleton Cache
=====================================================

Core principles:
  1. On-demand loading: only load when actually called
  2. Singleton reuse: same model loaded only once per process
  3. No pre-loading: do not touch any large model when constructing system

Applicable models:
  - gte-qwen2 (SentenceTransformer, 1.5B)
  - FisherCompressor (Qwen3-0.6B FP32)
  - LLMLingua-2 (xlm-roberta-large)

Experimental design note:
  In the Synergy Matrix, "Cosine+LLMLingua2" vs "Riemannian+Fisher" cannot be directly
  attributed to retriever or compressor alone. The Synergy Matrix is meant to observe
  combination effects, not head-to-head comparisons of single modules. To strictly compare
  compressors, fix the same retriever (e.g., Riemannian) and swap compressors; to compare
  retrievers, fix the same compressor.
"""

import os
from typing import Optional


class ModelCache:
    """Global model cache, lazy loading + singleton reuse"""

    _st_model = None          # SentenceTransformer (gte-qwen2)
    _fisher_compressor_v2 = {}    # path -> FisherCompressorV2 (supports multiple models: Qwen3, Llama)
    _fisher_compressor_v3 = {}    # path -> FisherCompressorV3 (sentence-level + structural protection)
    _llmlingua_compressor = None  # PromptCompressor (LLMLingua-2)
    _selective_context_compressor = {}  # path -> SelectiveContextCompressor

    @classmethod
    def _resolve_model_path(cls, model_path: str) -> str:
        """Resolve relative path to absolute path based on project root"""
        if os.path.isabs(model_path):
            return model_path
        # Go up two levels from model_cache.py to project root
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(project_root, model_path)

    @classmethod
    def get_sentence_transformer(cls, model_path: str, device: Optional[str] = None):
        """Get shared SentenceTransformer instance (gte-qwen2)"""
        from sentence_transformers import SentenceTransformer
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model_path = cls._resolve_model_path(model_path)
        # Reload model if path or device changed
        if (cls._st_model is None or
            getattr(cls, '_st_model_path', None) != model_path or
            getattr(cls, '_st_model_device', None) != device):
            cls._st_model = SentenceTransformer(
                model_path, device=device, local_files_only=True
            )
            cls._st_model_path = model_path
            cls._st_model_device = device
        return cls._st_model

    @classmethod
    def get_fisher_compressor_v2(cls, model_path: str):
        """Get shared FisherCompressorV2 instance (supports multiple models: Qwen3, Llama, etc.)"""
        model_path = cls._resolve_model_path(model_path)
        if model_path not in cls._fisher_compressor_v2:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from src.distillation_service.fd_distiller_api_v2 import FisherCompressorV2

            tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True
            )
            # Llama series lacks pad_token, fix needed
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            if torch.cuda.is_available():
                model = model.to("cuda")
            for param in model.parameters():
                param.requires_grad = False
            model.eval()
            cls._fisher_compressor_v2[model_path] = FisherCompressorV2(model, tokenizer)
        return cls._fisher_compressor_v2[model_path]

    @classmethod
    def get_selective_context_compressor(cls, model_path: str):
        """Get shared SelectiveContextCompressor instance (supports Qwen3 / Llama, etc.)"""
        model_path = cls._resolve_model_path(model_path)
        if model_path not in cls._selective_context_compressor:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from evaluator.selective_context import SelectiveContextCompressor

            tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            if torch.cuda.is_available():
                model = model.to("cuda")
            for param in model.parameters():
                param.requires_grad = False
            model.eval()
            cls._selective_context_compressor[model_path] = SelectiveContextCompressor(
                model, tokenizer, device="cuda" if torch.cuda.is_available() else "cpu"
            )
        return cls._selective_context_compressor[model_path]

    @classmethod
    def get_fisher_compressor_v3(cls, model_path: str, protection_config: dict = None):
        """Get shared FisherCompressorV3 instance (sentence-level + structural protection)"""
        model_path = cls._resolve_model_path(model_path)
        cache_key = model_path + "|" + str(protection_config)
        if cache_key not in cls._fisher_compressor_v3:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from src.distillation_service.fd_distiller_api_v3 import FisherCompressorV3

            tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            if torch.cuda.is_available():
                model = model.to("cuda")
            for param in model.parameters():
                param.requires_grad = False
            model.eval()
            cls._fisher_compressor_v3[cache_key] = FisherCompressorV3(model, tokenizer, protection_config=protection_config)
        return cls._fisher_compressor_v3[cache_key]

    @classmethod
    def get_llmlingua_compressor(cls, model_path: str):
        """Get shared LLMLingua-2 PromptCompressor instance"""
        if cls._llmlingua_compressor is None:
            from llmlingua import PromptCompressor
            import os
            # Ensure absolute path
            if not os.path.isabs(model_path):
                # If relative path is passed, resolve based on project root
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                model_path = os.path.join(project_root, model_path)
            cls._llmlingua_compressor = PromptCompressor(
                model_name=model_path, use_llmlingua2=True
            )
        return cls._llmlingua_compressor

    @classmethod
    def clear_fisher_v3(cls, model_path: str = None):
        """Release Fisher V3 compressor for specified path (or all V3)

        Explicitly move model to CPU before deletion to avoid segfault caused by GPU memory fragmentation.
        Supports prefix matching (compatible with cache_key containing protection_config).
        """
        import gc
        if model_path is not None:
            model_path = cls._resolve_model_path(model_path)
        
        try:
            import torch
            if model_path is None:
                # Release all V3: move out of GPU one by one
                for compressor in cls._fisher_compressor_v3.values():
                    if hasattr(compressor, 'model') and compressor.model is not None:
                        compressor.model.cpu()
                cls._fisher_compressor_v3.clear()
            else:
                # Match by prefix: delete exact match or variants with "|" suffix
                keys_to_del = [k for k in list(cls._fisher_compressor_v3.keys())
                               if k == model_path or k.startswith(model_path + "|")]
                for key in keys_to_del:
                    compressor = cls._fisher_compressor_v3[key]
                    if hasattr(compressor, 'model') and compressor.model is not None:
                        compressor.model.cpu()
                    del cls._fisher_compressor_v3[key]
            
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    @classmethod
    def clear(cls):
        """Completely release all caches (call after all experiments finish)"""
        cls._st_model = None
        cls._fisher_compressor_v2.clear()
        cls._fisher_compressor_v3.clear()
        cls._selective_context_compressor.clear()
        cls._llmlingua_compressor = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
