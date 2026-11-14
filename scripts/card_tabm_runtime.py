"""Fixed TabM inference. No labels, optimizer, training, or threshold selection."""
from pathlib import Path
import hashlib, importlib.metadata as md, json, os, platform, time
import numpy as np

read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def fingerprint(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class FixedRunner:
    def __init__(self,root,device='cpu',threads=4):
        import torch
        from card_tabm_model import FraudTabM
        from tabular_preprocessing import TabularPreprocessor
        self.root=Path(root);self.artifact=read(self.root/'model-artifact.json')
        a=self.artifact
        for name,version in a['library_versions'].items():
            if md.version(name).split('+')[0]!=version:raise ValueError('Pinned library differs: '+name)
        for name,value in a['files'].items():
            if sha(self.root/name)!=value:raise ValueError('Model artifact changed: '+name)
        if device not in ('cpu','cuda') or not 1<=threads<=16:raise ValueError('Unsupported execution profile')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        if device=='cuda' and (not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='Tesla T4'):
            raise ValueError('Only the existing free T4 profile is permitted')
        self.device=device;self.threads=threads
        self.pre=TabularPreprocessor.load(self.root/'preprocessing.json')
        spec=read(self.root/'model_spec.json');self.model=FraudTabM(spec)
        selected=torch.load(self.root/'model-epoch9.pt',map_location='cpu',weights_only=True)
        self.model.load_state_dict(selected,strict=True);self.model.to(device);self.model.eval()
        self.initial_fingerprint=fingerprint(self.model)
        if self.initial_fingerprint!=a['model_weights_sha256']:raise ValueError('Frozen weights differ')
        if any(p.grad is not None for p in self.model.parameters()):raise ValueError('Unexpected model gradients')
        self.environment={'python':platform.python_version(),'device':device,'threads':threads,
                          **{name:md.version(name) for name in a['library_versions']}}

    def predict_encoded(self,numerical,categorical):
        import torch
        n,c=self.pre.transform_encoded(numerical,categorical)
        if n.shape[1]!=268 or c.shape[1]!=15:raise ValueError('Input dimensions changed')
        with torch.inference_mode():
            x=torch.from_numpy(np.ascontiguousarray(n)).to(self.device)
            k=torch.from_numpy(np.ascontiguousarray(c)).to(self.device)
            p=self.model(x,k).float().softmax(-1).mean(1)[:,1].cpu().numpy().copy()
        if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):raise ValueError('Invalid model output')
        return p

    def assert_unchanged(self):
        if fingerprint(self.model)!=self.initial_fingerprint or any(p.grad is not None for p in self.model.parameters()):
            raise ValueError('Inference changed the model')

def verify_model_root(root,expected_manifest_sha256):
    root=Path(root)
    if sha(root/'model-manifest.json')!=expected_manifest_sha256:raise ValueError('Model manifest changed')
    m=read(root/'model-manifest.json')
    if m['version']!='card-calendar-candidate-model-only-v1' or m['contains_optimizer'] or m['contains_transaction_arrays']:
        raise ValueError('Model-only candidate assets required')
    required={'model-epoch9.pt','model_spec.json','preprocessing.json','model-artifact.json'}
    if set(m['files'])!=required:raise ValueError('Unexpected model asset kind')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual!=required|{'model-manifest.json'}:raise ValueError('Unexpected model assets')
    for name,item in m['files'].items():
        if name.startswith('/') or any(x in name for x in ('\\',':','\x00')) or any(x in ('','.','..') for x in name.split('/')):
            raise ValueError('Unsafe manifest path')
        p=root/name
        if p.is_symlink() or p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:
            raise ValueError('Package file changed: '+name)
    return m
