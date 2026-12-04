"""Edit notebook source only. Never execute cells or import analysis helpers."""
from pathlib import Path
import ast
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
NOTE=("\n\n## Normalization update (21 October 2026; not executed)\n\n"
      "The connectivity normalization target is now spectral radius **1.0**. "
      "No cells were executed for this edit. Saved outputs and numerical result discussions "
      "are historical and have not been recomputed for these settings. "
      "A unit spectral radius is a discrete-time stability boundary, not a guarantee of a "
      "finite driven steady state. If the operator has an eigenvalue +1, `(I - W)` is singular; "
      "with `J = W - I`, the corresponding Jacobian mode is marginal. "
      "Steady-state inverses, infinite-horizon formulas, and strict-stability assertions "
      "must be interpreted in that context. Leak, response damping, perturbation gains, "
      "feature scaling, and alternate normalization demonstrations are separate parameters.\n")
SOURCE_RE=re.compile(r'("source"\s*:\s*)(\[(?:\s*"(?:\\.|[^"\\])*"\s*,?)*\s*\]|"(?:\\.|[^"\\])*")')
STR_RE=re.compile(r'"(?:\\.|[^"\\])*"')

def digest_outputs(n):
    return hashlib.sha256(json.dumps([(c.get('outputs'),c.get('execution_count')) for c in n['cells']],sort_keys=True).encode()).hexdigest()

def transform(p,n):
    text='\n'.join(''.join(c.get('source',[])) for c in n['cells'] if c['cell_type']=='code')
    regular=bool(re.search(r'\b(?:TARGET_SPECTRAL_RADIUS|TARGET_RHO|TARGET_RADIUS|SPECTRAL_RADIUS_TARGET)\s*=',text))
    jacobian='jc.normalize_weights' in text
    compare=bool(re.search(r'target_spectral_radius\s*=\s*0\.',text) or ('run_side_by_side_analysis' in text and re.search(r'target\s*=\s*0\.',text)))
    quantile='normalize_and_split(W_state_raw' in text or 'SCALE = np.quantile(abs_nonzero, 0.95)' in text
    robust='robust_scale = float(np.quantile(nonzero_abs_weights, 0.95))' in text
    ablation='ta.structural_ablation' in text
    gsn='gc.NeuralMassModel' in text and bool(re.search(r'^ALPHA\s*=\s*0\.90',text,re.M))
    if not any([regular,jacobian,compare,quantile,robust,ablation,gsn]):return None
    changes=[]
    for i,c in enumerate(n['cells']):
        s=''.join(c.get('source',[]));new=s
        if c['cell_type']=='code':
            new=re.sub(r'(\b(?:TARGET_SPECTRAL_RADIUS|TARGET_RHO|TARGET_RADIUS|SPECTRAL_RADIUS_TARGET)\s*=\s*)\d+(?:\.\d+)?',r'\g<1>1.0',new)
            new=re.sub(r'(\btarget_spectral_radius\s*=\s*)0\.\d+',r'\g<1>1.0',new)
            if 'run_side_by_side_analysis' in new and re.search(r'normalization\s*=\s*[\'\"]spectral_radius',new):
                new=re.sub(r'(\btarget\s*=\s*)0\.\d+',r'\g<1>1.0',new)
            if regular:
                new=re.sub(r'(\bNORMALIZATION\s*=\s*)([\'\"])none\2',r'\g<1>"spectral_radius"',new)
            if jacobian:
                new=re.sub(r'(^GAIN\s*=\s*)0\.95',r'\g<1>1.0',new,flags=re.M)
                new=new.replace('# J = -I + W are those of W shifted left by one. 0.95 matches the normalization\n# used in schur_decomp and the rest of the connectome pipeline.', '# J = -I + W are those of W shifted left by one. At unit radius,\n# the dominant +1 connectivity mode becomes a marginal zero Jacobian mode.')
                new=re.sub(r'(# J = -I \+ W are those of W shifted left by one\.) 0\.95 matches the normalization[^\n]*',r'\1 Unit radius allows a marginal zero mode.',new)
                new=new.replace('assert stability["spectral_abscissa"] < 0, "J should be stable at gain < 1"', 'assert stability["spectral_abscissa"] <= 1e-9, "J should have no growing mode at gain <= 1 (allow roundoff)"')
            if quantile:
                block=('TARGET_SPECTRAL_RADIUS = 1.0\n'
                       'raw_spectral_radius = float(np.max(np.abs(np.linalg.eigvals(W_state_raw))))\n'
                       'if raw_spectral_radius <= 0 or not np.isfinite(raw_spectral_radius):\n'
                       '    raise ValueError("Spectral-radius normalization requires a finite positive radius.")\n'
                       'SCALE = raw_spectral_radius / TARGET_SPECTRAL_RADIUS\n'
                       'W = W_state_raw / SCALE\n'
                       'W_E = np.maximum(W, 0.0)\n'
                       'W_I = np.maximum(-W, 0.0)  # inhibitory magnitudes\n')
                new=new.replace('SCALE, W, W_E, W_I = normalize_and_split(W_state_raw, quantile=0.95)',block.rstrip())
                new=new.replace('abs_nonzero = np.abs(W_state_raw[W_state_raw != 0])\nSCALE = np.quantile(abs_nonzero, 0.95)\nW = W_state_raw / SCALE\n\nW_E = np.maximum(W, 0.0)\nW_I = np.maximum(-W, 0.0)  # inhibitory magnitudes, always nonnegative',block.rstrip())
            if robust and 'robust_scale = float(np.quantile' in new:
                new=new.replace('robust_scale = float(np.quantile(nonzero_abs_weights, 0.95)) if len(nonzero_abs_weights) else 1.0\nif robust_scale == 0:\n    robust_scale = 1.0',
                    'TARGET_SPECTRAL_RADIUS = 1.0\nraw_spectral_radius = float(np.max(np.abs(np.linalg.eigvals(W.to_numpy(dtype=float)))))\nif raw_spectral_radius <= 0 or not np.isfinite(raw_spectral_radius):\n    raise ValueError("Spectral-radius normalization requires a finite positive radius.")\nrobust_scale = raw_spectral_radius / TARGET_SPECTRAL_RADIUS')
                new=new.replace('"nonzero_abs_q95": robust_scale,','"raw_spectral_radius": raw_spectral_radius,\n        "target_spectral_radius": TARGET_SPECTRAL_RADIUS,\n        "normalization_scale": robust_scale,')
            if ablation:
                new=new.replace('import triad_ablation as ta','import triad_ablation as ta\n\nNORMALIZATION_TARGET = 1.0\nta.ALPHA = NORMALIZATION_TARGET  # fixed and renormalized structural operators')
                new=new.replace('ta.type_level_design(ctype, XC, target="steady_state")','ta.type_level_design(ctype, XC, target="steady_state", alpha=NORMALIZATION_TARGET)')
            if gsn:new=re.sub(r'(^ALPHA\s*=\s*)0\.90',r'\g<1>1.0',new,flags=re.M)
            new=new.replace('TARGET_RADIUS = 1.0   # stable but near critical','TARGET_RADIUS = 1.0   # unit spectral-radius boundary')
        elif c['cell_type']=='markdown':
            # Update method descriptions, leaving historical result numbers as evidence.
            if quantile and '95th percentile of nonzero' in new:
                new=re.sub(r'where .*?95th percentile of nonzero.*?(?:\n\n|$)', 'where the scale is the raw spectral radius divided by the unit target. This sets the connectivity spectral radius to 1.0.\n\n',new,flags=re.S)
            if robust and '95th' in new and ('Normalize' in new or 'Normalization' in new or 'normaliz' in new.lower()):
                new=new.replace('95th percentile','spectral radius (target 1.0)')
        if new!=s:c['source']=new.splitlines(keepends=True);changes.append(i+1)
    first=next(c for c in n['cells'] if c['cell_type']=='markdown')
    if '## Normalization update (21 October 2026; not executed)' not in ''.join(first['source']):
        first['source']=(''.join(first['source'])+NOTE).splitlines(keepends=True)
    return changes

def write_sources_only(original,n):
    cells=iter(n['cells'])
    def replace(match):
        c=next(cells);old=json.loads(match.group(2));new=c['source']
        oldtext=old if isinstance(old,str) else ''.join(old)
        newtext=new if isinstance(new,str) else ''.join(new)
        if oldtext==newtext:return match.group(0)
        if isinstance(old,str):value=json.dumps(newtext,ensure_ascii=False)
        else:
            indent=re.search(r'\n([ \t]*)"',match.group(2))
            pad=indent.group(1) if indent else '    '
            value='[\n'+',\n'.join(pad+json.dumps(x,ensure_ascii=False) for x in new)+'\n'+pad[:-1]+']'
        return match.group(1)+value
    return SOURCE_RE.sub(replace,original)

def edit(p):
    original=p.read_bytes();s=original.decode('utf-8-sig');before=json.loads(s)
    n=json.loads(s);changes=transform(p,n)
    if changes is None:return None
    new=write_sources_only(s,n);check=json.loads(new)
    assert check==n,p
    assert digest_outputs(before)==digest_outputs(check),p
    assert len(check['cells'])==len(before['cells'])
    # Parse edited Python cells without running them. Original notebook magics remain allowed.
    for i in changes:
        code=''.join(check['cells'][i-1]['source'])
        try:ast.parse(code)
        except SyntaxError:
            old=''.join(before['cells'][i-1]['source'])
            try:ast.parse(old)
            except SyntaxError:continue
            raise
    encoded=new.encode('utf8');p.write_bytes(encoded)
    return dict(path=str(p),changed_source_cells=changes,changed_code_cells=[i for i in changes if n['cells'][i-1]['cell_type']=='code'],outputs_preserved=True,execution_counts_preserved=True,before_sha256=hashlib.sha256(original).hexdigest(),after_sha256=hashlib.sha256(encoded).hexdigest())

if __name__=='__main__':
    import sys
    if '--external' in sys.argv:
        paths=[Path('C:/Users/ranic/Documents/GitHub/graph_subnetworks')/x for x in ['GSN_connectome_workflow.ipynb','triad_ablation_stability.ipynb']]
        name='normalization_external_changes.json'
    else:
        paths=sorted(ROOT.rglob('*.ipynb'));name='normalization_changes.json'
    results=[]
    for p in paths:
        r=edit(p)
        if r:results.append(r);print(p)
    (OUT/name).write_text(json.dumps(dict(notebooks_scanned=len(paths),notebooks_updated=len(results),executed=False,changes=results),indent=2),encoding='utf8')
    print(f'Scanned {len(paths)}; updated {len(results)}; no notebook cells executed.')
