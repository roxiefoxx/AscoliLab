"""Independent read-only calculations for the October 2026 deck. Run from repo root."""
import json
from pathlib import Path
from itertools import combinations, permutations
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
df = pd.read_csv('schur_decomp/matrices/mij_matrix.csv', index_col=0)
M = df.to_numpy(); n = len(M)
E = (M > 0).sum(1) > (M < 0).sum(1); I = ~E
A0 = M.copy(); np.fill_diagonal(A0, 0)
rho = lambda x: float(np.max(np.abs(np.linalg.eigvals(x))))
r = dict(shape=list(M.shape), E=int(E.sum()), I=int(I.sum()), offdiagonal_edges=int(np.count_nonzero(A0)), density=float(np.count_nonzero(A0)/(n*(n-1))), diagonal=int(np.count_nonzero(np.diag(M))), raw_rho=rho(M), finite=bool(np.isfinite(M).all()), unique_labels=bool(df.index.is_unique), aligned_labels=bool(df.index.equals(df.columns)))
for variant, raw in [('with_self', M), ('no_self', A0)]:
    A = raw.T * (.95/rho(raw)); w, V = np.linalg.eig(A)
    q = V[:, np.argmax(abs(w))]
    dep = np.sqrt(np.linalg.norm(A,'fro')**2-sum(abs(w)**2))
    d = dict(raw_rho=rho(raw), norm2=float(np.linalg.svd(A,compute_uv=False)[0]), henrici=float(dep), henrici_fraction=float(dep/np.linalg.norm(A,'fro')), eigvec_condition=float(np.linalg.cond(V)), boundary_z1=float(np.linalg.svd(np.eye(n)-A,compute_uv=False)[-1]), EI_IE_norm_ratio=float(np.linalg.norm(A[np.ix_(I,E)],'fro')/np.linalg.norm(A[np.ix_(E,I)],'fro')), block_removal={})
    for target in [.85,.95,1.0]:
        B=A*target/.95; rem={}
        for name,rows,cols in [('EE',E,E),('EI',I,E),('IE',E,I),('II',I,I)]:
            C=B.copy();C[np.ix_(rows,cols)]=0
            rem[name]=dict(max_real=float(max(np.linalg.eigvals(C).real)),rho=rho(C))
        ee=B[np.ix_(E,E)];ei=B[np.ix_(E,I)];ie=B[np.ix_(I,E)];ii=B[np.ix_(I,I)]
        rem['effective_at_z1_rho']=rho(ee+ei@np.linalg.solve(np.eye(I.sum())-ii,ie))
        rem['effective_at_zrho_rho']=rho(ee+ei@np.linalg.solve(target*np.eye(I.sum())-ii,ie))
        d['block_removal'][str(target)]=rem
    d['dominant_right_top']={df.index[j]:float(abs(q[j])) for j in np.argsort(abs(q))[-7:][::-1]}
    r[variant]=d
    if variant=='with_self': q1=q
    else:r['dominant_overlap']=float(abs(np.vdot(q1,q)))
for variant,raw in [('with_self',M),('no_self',A0)]:
    shares=raw[np.ix_(E,I)].sum(1)/raw[E,:].sum(1)
    dg=df.index.get_loc('DG Granule')
    r[variant]['median_I_output_share']=float(np.median(shares))
    r[variant]['DG_I_output_share']=float(raw[dg,I].sum()/raw[dg,:].sum())
r['DG_AIPRIM_CA3_ratio']=float(df.loc['DG Granule','DG AIPRIM']/df.loc['DG Granule','CA3 Pyramidal'])
r['AIPRIM_most_negative_target']=df.columns[np.argmin(M[df.index.get_loc('DG AIPRIM')])]
# Independent connected-triple and within-type multiset census; connectivity is weak.
B=A0!=0
def connected(ids):
    b=B[np.ix_(ids,ids)] | B[np.ix_(ids,ids)].T
    return bool((b.sum(0)>0).all())
r['connected_cross_type_triads']=sum(connected(x) for x in combinations(range(n),3))
within=0
for a in np.flatnonzero(np.diag(M)):
    for b in range(n):
        if a!=b and (B[a,b] or B[b,a]):within+=1
r['within_type_multisets']=within
# Match the documented sum-of-absolute-edge-weights definition for simple chains.
weights={}
for a,b,c in permutations(range(n),3):
    if B[a,b] and B[b,c]:
        sig=''.join('E' if E[x] else 'I' for x in [a,b,c])
        weights[sig]=weights.get(sig,0.)+abs(M[a,b])+abs(M[b,c])
r['chain_sum_weights']=weights
r['EII_weighted_share']=weights['EII']/sum(weights.values())
# Directly test strength degeneracy by enumerating every unordered triple.
W=abs(A0);S=W+W.T;strength=S.sum(1);brute=np.zeros(n)
for a,b,c in combinations(range(n),3):
    val=S[a,b]+S[a,c]+S[b,c]
    brute[[a,b,c]]+=val
closed=(n-3)*strength+S.sum()/2
r['strength_degeneracy_relative_error']=float(max(abs(brute-closed))/max(brute))
net=pd.read_csv('schur_decomp/matrices/mij_netlist.csv')
r['netlist_rows']=len(net)
r['netlist_duplicate_pairs']=int(net.duplicated(['pre_neuron','post_neuron']).sum())
r['netlist_max_matrix_error']=float(max(abs(df.loc[x.pre_neuron,x.post_neuron]-x.m_ij) for x in net.itertuples()))
A=M.T*(.95/rho(M)); kreiss=[]
for z in np.linspace(1.00001,2,300):
    kreiss.append((z-1)/np.linalg.svd(z*np.eye(n)-A,compute_uv=False)[-1])
r['discrete_kreiss_real_axis_lower_bound']=float(max(kreiss))
_,VL=np.linalg.eig(A.T); ev=np.linalg.eigvals(A.T);left=VL[:,np.argmax(abs(ev))];left*=np.sign(left[np.argmax(abs(left))].real)
r['dominant_left_top']={df.index[j]:float(left[j].real) for j in np.argsort(abs(left))[-7:][::-1]}
# Node-orbit signatures without notebook helpers or graph libraries.
pairs=[(0,1),(1,0),(0,2),(2,0),(1,2),(2,1)]
perms=list(permutations(range(3)))
lookup={}; keys=set()
for code in range(64):
    edges={pairs[k] for k in range(6) if code & (1<<k)}
    if any(not any(i in edge for edge in edges) for i in range(3)):continue
    candidates=[]
    for perm in perms:
        moved={(perm[a],perm[b]) for a,b in edges}
        c=sum(1<<k for k,pair in enumerate(pairs) if pair in moved)
        candidates.append((c,perm))
    canon=min(x[0] for x in candidates)
    nodekeys=[]
    for node in range(3):
        orbit=min(perm[node] for c,perm in candidates if c==canon)
        key=(canon,orbit);keys.add(key);nodekeys.append(key)
    lookup[code]=nodekeys
keys=sorted(keys);col={k:i for i,k in enumerate(keys)}
def orbit_signatures(B,labels):
    X=np.zeros((len(B),len(keys)),dtype=np.int64)
    for ids in combinations(range(len(B)),3):
        code=sum(1<<k for k,(a,b) in enumerate(pairs) if B[ids[a],ids[b]])
        if code not in lookup:continue
        for a,key in enumerate(lookup[code]):X[ids[a],col[key]]+=1
    groups={}
    for name,row in zip(labels,X):groups.setdefault(tuple(row),set()).add(name)
    return dict(distinct_signatures=len(groups),orbit_columns=len(keys),tied_groups=[sorted(g) for g in groups.values() if len(g)>1])
r['collapsed_orbit_signatures']=orbit_signatures(B,list(df.index))
types=[]
for j in range(n):types.extend([j,j] if M[j,j]!=0 else [j])
U=(M[np.ix_(types,types)]!=0);np.fill_diagonal(U,False)
r['unrolled_orbit_signatures']=orbit_signatures(U,[df.index[j] for j in types])
# The Jacobian notebook's real-part surrogate drops the oscillatory spectrum.
jvals=np.linalg.eigvals(A-np.eye(n))
r['jacobian_nonreal_eigenvalues']=int(np.count_nonzero(abs(jvals.imag)>1e-8))
r['jacobian_surrogate_discards_max_imaginary_part']=float(max(abs(jvals.imag)))
# Check saved graph paths by independently summing raw adjacent transitions.
path_checks=[]
for folder in ['ee_backbone_comparison_outputs','ee_backbone_min_weight_comparison_outputs','full_matrix_signed_comparison_outputs']:
    p=Path('EE_backbone')/folder/'method_comparison_long.csv'
    if not p.exists():continue
    t=pd.read_csv(p);t=t[t.seed.eq('EC LI II Pyramidal Fan')]
    for _,row in t.iterrows():
        if not isinstance(row.get('path'),str):continue
        nodes=row['path'].split(' -> ')
        if any(x not in df.index for x in nodes):continue
        vals=[df.loc[a,b] for a,b in zip(nodes,nodes[1:])]
        path_checks.append(dict(folder=folder,method=row['method'],nodes=len(nodes),unique=len(set(nodes)),all_edges_exist=all(x!=0 for x in vals),recomputed_sum=float(sum(vals)),saved_sum=float(row['summed_weight']),solver_status=str(row.get('hamiltonian_status','')),proven_optimal=str(row.get('hamiltonian_proven_optimal',''))))
r['seed_path_checks']=path_checks
(OUT/'independent_checks.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r,indent=2))
