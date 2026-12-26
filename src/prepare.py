import json, hashlib, os, shutil
from pathlib import Path
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import FRONTEND_SHA256
src = Path(os.environ["SRC"]).resolve()
sizes = Path(__file__).with_name('shards.json')
parts = json.loads(sizes.read_text())
index = src / 'model.safetensors.index.json'
checks = {**FRONTEND_SHA256,
    "config.json":"889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
    index.name:"b8cc5076ea7410ff77feaebc25c459b6db972c152eef00e040db0cd684bc99fa",
    "generation_config.json":"e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "video_preprocessor_config.json":"7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "vocab.json":"ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt":"a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"}
assert src != Path('ckpt').resolve()
for name, digest in checks.items():
    assert hashlib.sha256((src/name).read_bytes()).hexdigest() == digest, name
wm = json.loads(index.read_text())['weight_map']
assert len(wm)==1658 and set(wm.values())==set(parts)
assert len(parts)==163 and sum(parts.values())==360000187216
for name, size in parts.items():
    assert (src/name).stat().st_size == size, name
for name in checks:
    shutil.copyfile(src/name, 'src-index.json' if name==index.name else Path('ckpt')/name)
shutil.copyfile(sizes, 'shards.json')
c=json.load(open('ckpt/config.json'))
c['text_config']['ple_embedding_dtype']='fp8'
q={f'{base}.mlp.experts':dict(quant_algo="MXFP4",group_size=32) for base in [f'model.language_model.layers.{i}' for i in range(48)]+['mtp.layers.0']}
q['model.language_model.layers.1.ple.ple_embedding.ngram_embedding']=dict(quant_algo='FP8')
c['quantization_config']=dict(quant_algo='MIXED_PRECISION',quant_method='modelopt',quantized_layers=q)
json.dump(c,open('ckpt/config.json','w'),indent=2)
from hyperflare_recipes.recipes.qwen38.checkpoint import _validate_config_and_quantization
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import expected_tensors
g,q=_validate_config_and_quantization(c)
e={k:(d,l) for k,d,l in expected_tensors(q,g)}
w=json.load(open('src-index.json'))['weight_map']
print(len(e),len(q),list(k for k in w if k not in e and '.experts.' not in k)[:12],list(k for k in e if k not in w and '.experts.' not in k)[:12])
print([x for x in e.items() if '.experts.' in x[0]][:6])
json.dump(e,open('schema.json','w'))
