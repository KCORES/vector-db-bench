import json

# Check leaderboard.json
with open('results/leaderboard.json', encoding='utf-8') as f:
    data = json.load(f)

qwen_entries = [e for e in data if 'qwen3.5-plus' in e['model_name']]
print(f'Found {len(qwen_entries)} qwen3.5-plus entries in leaderboard.json:')
for e in qwen_entries:
    print(f"  {e['entry_dir']}: QPS={e['qps']:.2f}, recall={e['recall']:.4f}, source={e['result_source']}")
