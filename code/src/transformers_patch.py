"""
Transformers Compatibility Patch
=================================

Allow gte-Qwen2-1.5B (legacy custom modeling) to run under transformers 5.5.4
without breaking Qwen3-0.6B loading.

Must be imported before any transformers model loading.
"""


def apply_patches():
    """Apply all compatibility patches"""
    
    # Patch 1: DynamicCache.from_legacy_cache (required by gte-Qwen2 custom modeling)
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, 'from_legacy_cache'):
        @staticmethod
        def _from_legacy_cache(past_key_values):
            if past_key_values is None:
                return DynamicCache()
            cache = DynamicCache()
            for i, (k, v) in enumerate(past_key_values):
                cache.update(k, v, i)
            return cache
        DynamicCache.from_legacy_cache = _from_legacy_cache
    
    # Patch 2: DynamicCache.get_usable_length (old API: get_usable_length(seq_length, layer_idx))
    if not hasattr(DynamicCache, 'get_usable_length'):
        def _get_usable_length(self, seq_length, layer_idx=0):
            if hasattr(self, 'get_seq_length'):
                return self.get_seq_length(layer_idx)
            return 0
        DynamicCache.get_usable_length = _get_usable_length
    
    # Patch 2b: DynamicCache.to_legacy_cache
    if not hasattr(DynamicCache, 'to_legacy_cache'):
        def _to_legacy_cache(self):
            legacy_cache = []
            for layer in self.layers:
                legacy_cache.append((layer.keys, layer.values))
            return tuple(legacy_cache)
        DynamicCache.to_legacy_cache = _to_legacy_cache
    
    # Patch 3: Qwen2Config.rope_theta (this field exists in gte-Qwen2 config.json but the class lacks it)
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    _original_init = Qwen2Config.__init__
    def _patched_init(self, *args, **kwargs):
        _original_init(self, *args, **kwargs)
        if not hasattr(self, 'rope_theta'):
            self.rope_theta = kwargs.get('rope_theta', 1000000.0)
    Qwen2Config.__init__ = _patched_init


# Auto-apply
apply_patches()
