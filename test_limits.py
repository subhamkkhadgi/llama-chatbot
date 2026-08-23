import sys
sys.path.insert(0, 'llama-chatbot')
from src.config import get_settings
import os

# Test setting via environment before get_settings
os.environ['RERANKER_FINAL_LIMIT'] = '3'
if hasattr(get_settings, 'cache_clear'):
    get_settings.cache_clear()
s = get_settings()
print('reranker_final_limit with env=3:', s.reranker_final_limit)

os.environ['RERANKER_FINAL_LIMIT'] = '5'
if hasattr(get_settings, 'cache_clear'):
    get_settings.cache_clear()
s = get_settings()
print('reranker_final_limit with env=5:', s.reranker_final_limit)

os.environ['RERANKER_FINAL_LIMIT'] = '7'
if hasattr(get_settings, 'cache_clear'):
    get_settings.cache_clear()
s = get_settings()
print('reranker_final_limit with env=7:', s.reranker_final_limit)

os.environ['RERANKER_FINAL_LIMIT'] = '10'
if hasattr(get_settings, 'cache_clear'):
    get_settings.cache_clear()
s = get_settings()
print('reranker_final_limit with env=10:', s.reranker_final_limit)