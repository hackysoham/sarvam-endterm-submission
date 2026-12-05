import json, sys, random
sys.stdout.reconfigure(encoding='utf-8')
lines = open('data/sentences.jsonl','r',encoding='utf-8').readlines()
print(f'Total records: {len(lines)}')

texts = set()
for l in lines:
    d = json.loads(l)
    texts.add(d['text'])
print(f'Unique texts: {len(texts)} ({len(texts)/len(lines)*100:.1f}%)')

for i in random.sample(range(len(lines)), 5):
    d = json.loads(lines[i])
    print(f'\n--- [{d["category"][:25]}] [{d["edge_case"][:25]}] ---')
    print(d['text'])
