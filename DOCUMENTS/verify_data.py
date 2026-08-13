"""Verify model-generation-data.json consistency."""
import json
import sys

data = json.load(open('model-generation-data.json', encoding='utf-8'))

print('=== Generation Distribution ===')
gen_counts = {}
for m in data['models']:
    g = m['generation']
    gen_counts[g] = gen_counts.get(g, 0) + 1
for g in sorted(gen_counts.keys()):
    print(f'  {g}: {gen_counts[g]} models')
print(f'  TOTAL: {sum(gen_counts.values())}')

print()
print('=== Top 5 by QPS ===')
sorted_models = sorted(data['models'], key=lambda m: -m['metrics']['best_qps'])
for m in sorted_models[:5]:
    print(f"  {m['display_name']}: {m['metrics']['best_qps']:.0f} QPS [{m['generation']}]")

print()
print('=== Bottom 5 by QPS ===')
for m in sorted_models[-5:]:
    print(f"  {m['display_name']}: {m['metrics']['best_qps']:.2f} QPS [{m['generation']}]")

print()
print('=== Tag Reference Validation ===')
all_pos_tags = set(data['tags']['positive'].keys())
all_neg_tags = set(data['tags']['negative'].keys())
errors = []
for m in data['models']:
    for tag in m.get('tags_positive', []):
        if tag not in all_pos_tags:
            errors.append(f'{m["id"]}: undefined positive tag {tag}')
    for tag in m.get('tags_negative', []):
        if tag not in all_neg_tags:
            errors.append(f'{m["id"]}: undefined negative tag {tag}')
if errors:
    for e in errors:
        print(f'  ERROR: {e}')
    sys.exit(1)
else:
    print('  All tag references are valid')

print()
print('=== First-turn Best Analysis ===')
g2_plus = [m for m in data['models'] if m['generation'] != 'G1']
first_turn_best = 0
for m in g2_plus:
    bt = m.get('best_turn')
    if bt == 1 or bt == '1':
        first_turn_best += 1
print(f'  G2+ total: {len(g2_plus)}')
print(f'  Best in turn-1: {first_turn_best}')
print(f'  Need turn-2 or later: {len(g2_plus) - first_turn_best}')

print()
print('=== Vendor Coverage ===')
vendor_counts = {}
for m in data['models']:
    v = m['vendor']
    vendor_counts[v] = vendor_counts.get(v, 0) + 1
for v in sorted(vendor_counts.keys()):
    print(f'  {v}: {vendor_counts[v]}')
print(f'  TOTAL: {sum(vendor_counts.values())}')

print()
print('=== ALL CHECKS PASSED ===')
